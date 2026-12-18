#include "io/source.hpp"

#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <charconv>
#include <condition_variable>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <list>
#include <map>
#include <mutex>
#include <optional>
#include <set>
#include <span>
#include <thread>

#include "io/paths.hpp"
#include "io/projection_cache.hpp"
#include "io/text_file.hpp"
#include "vc_reader/http.hpp"
#include "vc_reader/s3_listing.hpp"
#include "vc_reader/sftp.hpp"
#include "vc_reader/source_reader.hpp"
#include "vc_reader/zarr.hpp"
#include "vc_tomography/common.hpp"
#include "vc_tomography/remote.hpp"

namespace vc_tomography {
namespace io::source {
namespace {

namespace fs = std::filesystem;

// Requests in flight at once, of every caller together; the requests one call makes at once; and the size of the
// pieces a whole file is fetched in (each one request).
constexpr int kConnections = 64;
constexpr int kPerCall = 64;
constexpr std::int64_t kPiece = std::int64_t{16} << 20;
// HTTP/S3 range coalescing: merge sorted ranges of the same URL separated by <= kCoalesceGap up to kCoalesceMax.
constexpr std::int64_t kCoalesceGap = std::int64_t{64} << 10;
constexpr std::size_t kCoalesceMax = std::size_t{8} << 20;

std::shared_ptr<ProjectionCache> configured_cache() {
    const char* dir = std::getenv("VC_TOMOGRAPHY_PROJECTION_CACHE");
    const auto option = [](const char* name, std::uint64_t fallback) {
        const char* env = std::getenv(name);
        if (!env || !*env) return fallback;
        const char* end = env + std::strlen(env);
        std::uint64_t value = 0;
        const auto parsed = std::from_chars(env, end, value);
        if (parsed.ec != std::errc() || parsed.ptr != end) throw Error(std::string("invalid unsigned value for ") + name);
        return value;
    };
    const auto offline = option("VC_TOMOGRAPHY_CACHE_OFFLINE", 0);
    if (offline > 1 || (offline && (!dir || !*dir)))
        throw Error("VC_TOMOGRAPHY_CACHE_OFFLINE expects 0 or 1 and requires VC_TOMOGRAPHY_PROJECTION_CACHE when enabled");
    if (!dir || !*dir) return {};
    return std::make_shared<ProjectionCache>(dir, offline != 0,
        option("VC_TOMOGRAPHY_CACHE_MAX_BYTES", std::uint64_t{32} << 30),
        option("VC_TOMOGRAPHY_CACHE_MIN_FREE_BYTES", std::uint64_t{16} << 30));
}

struct Shared {
    std::shared_ptr<ProjectionCache> cache = configured_cache();
    std::mutex mutex;
    std::condition_variable changed;
    std::map<std::string, std::shared_ptr<const Folder>> folders;
    std::map<std::string, std::shared_ptr<const std::string>> whole;  // files read into memory
    std::string stream_directory;
    // whole files in the stream directory: 0 while being fetched, else their bytes
    std::map<std::string, std::int64_t> files;
    std::set<std::string> fetching;
    std::set<std::string> hidden;  // hide_remote_files
    int in_flight = 0;  // requests
    RemoteCounts counts;
};
Shared& shared() {
    static Shared s;
    return s;
}

vcr::http::Session& session() {
    static vcr::http::Session s([] {
        vcr::http::Options o;
        o.connections = kConnections;
        return o;
    }());
    return s;
}

// one request at a time per slot of kConnections
struct Slot {
    Slot() {
        Shared& s = shared();
        std::unique_lock<std::mutex> lock(s.mutex);
        s.changed.wait(lock, [&] { return s.in_flight < kConnections; });
        ++s.in_flight;
    }
    ~Slot() {
        Shared& s = shared();
        {
            std::lock_guard<std::mutex> lock(s.mutex);
            --s.in_flight;
        }
        s.changed.notify_all();
    }
};

// ---------------------------------------------------------------- SFTP (sftp://[user@]host[:port]/absolute/path)
// vc_reader's SFTP client (one `ssh -s HOST sftp` process per session) with a pool of sessions per host. A request
// costs a round trip to the server whatever its size, so what sets the speed is how many sessions answer at once
// and how few requests are made: the ranges of one file are read through one open handle.
bool sftp_location(const std::string& location) { return location.rfind("sftp://", 0) == 0; }

constexpr std::size_t kDefaultSftpSessions = 48;  // (what the ESRF transfer host takes from one client)
std::size_t sftp_sessions() {
    static const std::size_t n = [] {
        if (const char* env = std::getenv("VC_TOMOGRAPHY_SFTP_SESSIONS"); env && *env) {
            char* end = nullptr;
            const unsigned long long v = std::strtoull(env, &end, 10);
            if (end != env && v >= 1) return static_cast<std::size_t>(std::min<unsigned long long>(v, 128));
        }
        return kDefaultSftpSessions;
    }();
    return n;
}
constexpr std::size_t kSftpBatch = 4096;
constexpr std::size_t kSftpMinBatchBytes = std::size_t{1} << 20;
constexpr std::size_t kSftpMaxBatchBytes = std::size_t{8} << 20;
constexpr std::size_t kSftpPiece = std::size_t{4} << 20;

// ssh's questions: a password (or passphrase) is answered from VC_TOMOGRAPHY_SFTP_PASSWORD, else asked on the
// terminal when there is one; a host that is not among the known hosts is refused.
void sftp_authenticate() {
    static std::once_flag once;
    std::call_once(once, [] {
        vcr::sftp::setAuthenticator([terminal = vcr::sftp::terminalAuthenticator()](const vcr::sftp::Prompt& prompt) -> std::optional<std::string> {
            if (prompt.confirmation) return std::nullopt;
            if (const char* given = std::getenv("VC_TOMOGRAPHY_SFTP_PASSWORD"); given && *given) return std::string(given);
            return terminal ? terminal(prompt) : std::nullopt;
        });
    });
}

// Sessions are opened ahead: the first request for a host starts kSftpLogins threads that log in until the pool is
// full, so that a run has its sessions after some seconds instead of gaining one for every two seconds of work (a
// login takes about two). The ESRF transfer host resets logins when many arrive at the same moment; a few at once
// pass, and one that is refused is tried again.
constexpr std::size_t kSftpLogins = 6;

// Pooled SFTP session plus a small per-session LRU of open read-only handles (eliminates open()+close() RTTs per batch).
struct SftpConn {
    std::unique_ptr<vcr::sftp::Session> session;
    std::list<std::pair<std::string, vcr::sftp::Session::Handle>> handles;  // most recent first
    std::size_t max_handles = 12;

    explicit SftpConn(std::unique_ptr<vcr::sftp::Session> s) : session(std::move(s)) {
        const std::uint64_t lim = session->maxOpenHandles();
        if (lim > 2) max_handles = std::clamp<std::size_t>(static_cast<std::size_t>(lim / 2), 4, 16);
    }
    const vcr::sftp::Session::Handle& open_read(const std::string& path) {
        for (auto it = handles.begin(); it != handles.end(); ++it) {
            if (it->first == path) {
                if (it != handles.begin()) handles.splice(handles.begin(), handles, it);
                return it->second;
            }
        }
        while (handles.size() >= max_handles && !handles.empty()) {
            try {
                session->close(handles.back().second);
            } catch (...) {
            }
            handles.pop_back();
        }
        auto h = session->open(path, vcr::sftp::Read);
        handles.emplace_front(path, std::move(h));
        return handles.front().second;
    }
    void evict_handle(const std::string& path) {
        for (auto it = handles.begin(); it != handles.end(); ++it) {
            if (it->first == path) {
                try {
                    session->close(it->second);
                } catch (...) {
                }
                handles.erase(it);
                return;
            }
        }
    }
};

std::unique_ptr<SftpConn> sftp_login(const vcr::sftp::Url& url, std::string& error) {
    for (int attempt = 0; attempt < 6; ++attempt) {
        if (attempt) std::this_thread::sleep_for(std::chrono::milliseconds(400 * attempt));
        try {
            return std::make_unique<SftpConn>(std::make_unique<vcr::sftp::Session>(url));
        } catch (const std::exception& e) {
            error = e.what();
        }
    }
    return nullptr;
}

struct SftpPool {
    std::mutex mutex;
    std::condition_variable available;
    std::vector<std::unique_ptr<SftpConn>> idle;
    std::size_t open = 0;      // sessions that exist or are being opened
    bool warming = false, stop = false;
    std::vector<std::thread> warmers;
    ~SftpPool() {
        {
            std::lock_guard<std::mutex> lock(mutex);
            stop = true;
        }
        for (std::thread& t : warmers) t.join();
    }
    // (mutex held) the threads that fill the pool
    void warm(const vcr::sftp::Url& url) {
        if (warming) return;
        warming = true;
        const std::size_t limit = sftp_sessions();
        for (std::size_t k = 0; k < kSftpLogins; ++k)
            warmers.emplace_back([this, url, limit] {
                for (;;) {
                    {
                        std::lock_guard<std::mutex> lock(mutex);
                        if (stop || open >= limit) return;
                        ++open;
                    }
                    std::string error;
                    std::unique_ptr<SftpConn> conn = sftp_login(url, error);
                    {
                        std::lock_guard<std::mutex> lock(mutex);
                        if (conn) idle.push_back(std::move(conn));
                        else --open;
                    }
                    available.notify_all();
                    if (!conn) return;  // (the requests' own logins report what is wrong)
                }
            });
    }
};
SftpPool& sftp_pool(const vcr::sftp::Url& url) {
    static std::mutex mutex;
    static std::map<std::string, std::unique_ptr<SftpPool>> pools;
    std::lock_guard<std::mutex> lock(mutex);
    auto& p = pools[url.authority()];
    if (!p) p = std::make_unique<SftpPool>();
    return *p;
}

// a session of the pool for the time of one piece of work: an idle one, else a new one while there are fewer than
// sftp_sessions()
class SftpLease {
  public:
    explicit SftpLease(const vcr::sftp::Url& url) : pool_(sftp_pool(url)) {
        sftp_authenticate();
        const std::size_t limit = sftp_sessions();
        std::unique_lock<std::mutex> lock(pool_.mutex);
        pool_.warm(url);
        pool_.available.wait(lock, [&] { return !pool_.idle.empty() || pool_.open < limit; });
        if (!pool_.idle.empty()) {
            conn_ = std::move(pool_.idle.back());
            pool_.idle.pop_back();
            return;
        }
        ++pool_.open;
        lock.unlock();
        std::string error;
        conn_ = sftp_login(url, error);
        if (!conn_) {
            lock.lock();
            --pool_.open;
            lock.unlock();
            pool_.available.notify_all();
            throw IoError("cannot log in to " + url.authority() + " over SFTP: " + error + " (a password is taken from VC_TOMOGRAPHY_SFTP_PASSWORD)");
        }
    }
    ~SftpLease() {
        {
            std::lock_guard<std::mutex> lock(pool_.mutex);
            if (conn_ && healthy_) pool_.idle.push_back(std::move(conn_));
            else --pool_.open;
        }
        pool_.available.notify_all();
    }
    SftpConn& conn() { return *conn_; }
    vcr::sftp::Session& operator*() { return *conn_->session; }
    void broken() { healthy_ = false; }

  private:
    SftpPool& pool_;
    std::unique_ptr<SftpConn> conn_;
    bool healthy_ = true;
};

// work(conn, path) on a session of the location's host; a session whose transport failed is dropped and the work
// tried again on another (three times), an answer of the server (no such file) is passed on
template <class Work>
auto with_sftp_conn(const std::string& location, Work&& work) {
    const vcr::sftp::Url url = vcr::sftp::parseUrl(location);
    for (int attempt = 0;; ++attempt) {
        SftpLease lease(url);
        try {
            return work(lease.conn(), url.path);
        } catch (const vcr::sftp::StatusError&) {
            throw;
        } catch (const std::exception& e) {
            lease.broken();
            if (attempt >= 3) throw IoError("cannot read " + location + ": " + e.what());
        }
    }
}

template <class Work>
auto with_sftp(const std::string& location, Work&& work) {
    return with_sftp_conn(location, [&](SftpConn& conn, const std::string& path) { return work(*conn.session, path); });
}

struct SftpRange {
    std::int64_t offset = 0;
    std::size_t length = 0;
    char* out = nullptr;
};

// ranges of one file, reusing the session's persistent read-only handle LRU
void sftp_read(const std::string& location, const SftpRange* ranges, std::size_t n) {
    Slot slot;
    std::uint64_t got = 0;
    try {
        with_sftp_conn(location, [&](SftpConn& conn, const std::string& path) {
            got = 0;
            std::vector<vcr::sftp::Session::ReadRange> all(n);
            for (std::size_t i = 0; i < n; ++i) {
                all[i] = {static_cast<std::uint64_t>(ranges[i].offset), std::span<std::byte>(reinterpret_cast<std::byte*>(ranges[i].out), ranges[i].length)};
                got += ranges[i].length;
            }
            const auto& handle = conn.open_read(path);
            try {
                conn.session->read(handle, all);
            } catch (const vcr::sftp::StatusError&) {
                conn.evict_handle(path);
                throw;
            }
            return 0;
        });
    } catch (const vcr::sftp::StatusError& e) {
        throw IoError(e.status == vcr::sftp::NoSuchFile ? "no such remote file: " + location : "cannot read " + location + ": " + e.what());
    }
    Shared& s = shared();
    std::lock_guard<std::mutex> lock(s.mutex);
    s.counts.requests += n;
    s.counts.bytes += got;
}

// what a folder on the host holds
std::shared_ptr<Folder> sftp_folder(const std::string& location) {
    auto out = std::make_shared<Folder>();
    Slot slot;
    try {
        with_sftp(location, [&](vcr::sftp::Session& session, const std::string& path) {
            out->clear();
            for (const vcr::sftp::DirectoryEntry& e : session.list(path)) {
                if (e.name == "." || e.name == "..") continue;
                vcr::sftp::Attributes a = e.attributes;
                if (a.symlink() || !a.permissions) a = session.stat(path + "/" + e.name);
                (*out)[e.name] = {a.directory(), static_cast<std::int64_t>(a.size.value_or(0)), std::to_string(a.modified.value_or(0))};
            }
            return 0;
        });
    } catch (const vcr::sftp::StatusError& e) {
        if (e.status != vcr::sftp::NoSuchFile) throw IoError("cannot list " + location + ": " + e.what());
        out->clear();  // no such folder
    }
    Shared& s = shared();
    std::lock_guard<std::mutex> lock(s.mutex);
    ++s.counts.requests;
    return out;
}

// the origin and the key of a remote location ("https://host/a/b" -> "https://host", "a/b")
std::pair<std::string, std::string> split(const std::string& location) {
    const auto p = vcr::s3::splitPrefixUrl(location);
    if (!p) throw Error("not a remote location: " + location);
    std::string key = p->key;
    while (!key.empty() && key.back() == '/') key.pop_back();
    return {p->origin, key};
}

std::string request_url(const std::string& location) {
    const auto [origin, key] = split(location);
    return vcr::s3::objectUrl(origin, key);
}

vcr::http::Response get(const std::string& url, const vcr::http::Headers& headers = {}) {
    Slot slot;
    vcr::http::Response r;
    try {
        r = session().request("GET", url, {}, headers);
    } catch (const std::exception& e) {
        throw IoError("cannot read " + url + ": " + e.what());
    }
    Shared& s = shared();
    std::lock_guard<std::mutex> lock(s.mutex);
    ++s.counts.requests;
    s.counts.bytes += r.body.size();
    return r;
}

// Stream bytes [offset, offset + length) of a remote HTTP/S3 object directly into `dst` (zero-copy).
void http_get_range_into(const std::string& location, std::int64_t offset, std::size_t length, char* dst) {
    if (length == 0) return;
    Slot slot;
    const std::string range = "bytes=" + std::to_string(offset) + "-" + std::to_string(offset + static_cast<std::int64_t>(length) - 1);
    const std::string url = request_url(location);
    std::size_t written = 0;
    long status = 0;
    try {
        status = session().get_stream(
            url,
            [&] { written = 0; },
            [&](const char* p, std::size_t n) {
                if (n > length - written) throw std::runtime_error("HTTP range response exceeds requested length");
                std::memcpy(dst + written, p, n);
                written += n;
            },
            {{"Range", range}, {"Accept-Encoding", "identity"}},
            206);
    } catch (const std::exception& e) {
        throw IoError("cannot read " + url + ": " + e.what());
    }
    {
        Shared& s = shared();
        std::lock_guard<std::mutex> lock(s.mutex);
        ++s.counts.requests;
        s.counts.bytes += written;
    }
    if (status == 404) throw IoError("no such remote file: " + location);
    if (status != 206 || written != length)
        throw IoError(location + ": the server did not return the bytes asked for (" + range + "; status " + std::to_string(status) + ", " +
                      std::to_string(written) + " bytes)");
}

// bytes [offset, offset + length) of a remote file
std::string get_range(const std::string& location, std::int64_t offset, std::size_t length) {
    if (length == 0) return {};
    std::string body(length, '\0');
    if (sftp_location(location)) {
        if (length > kSftpPiece) {  // (in pieces, over the sessions)
            read({Range{&location, offset, length, body.data()}});
            return body;
        }
        const SftpRange range{offset, length, body.data()};
        sftp_read(location, &range, 1);
        return body;
    }
    http_get_range_into(location, offset, length, body.data());
    return body;
}

// run(i) for i in [0, n) on up to `threads` threads; the first error is thrown when all have ended
template <class Run>
void each(std::size_t n, int threads, Run&& run) {
    std::atomic<std::size_t> next{0};
    std::mutex mutex;
    std::string error;
    const auto work = [&] {
        for (;;) {
            const std::size_t i = next.fetch_add(1);
            if (i >= n) return;
            {
                std::lock_guard<std::mutex> lock(mutex);
                if (!error.empty()) return;
            }
            try {
                run(i);
            } catch (const std::exception& e) {
                std::lock_guard<std::mutex> lock(mutex);
                if (error.empty()) error = e.what();
            }
        }
    };
    const std::size_t extra = std::min<std::size_t>(n, static_cast<std::size_t>(std::max(1, threads))) - (n ? 1 : 0);
    std::vector<std::thread> pool;
    for (std::size_t t = 0; t < extra; ++t) pool.emplace_back(work);
    work();
    for (std::thread& t : pool) t.join();
    if (!error.empty()) throw IoError(error);
}

// what a remote folder holds (every page of its listing), kept for the process
std::shared_ptr<const Folder> folder(const std::string& location) {
    Shared& s = shared();
    std::shared_ptr<ProjectionCache> cache;
    {
        std::lock_guard<std::mutex> lock(s.mutex);
        const auto it = s.folders.find(location);
        if (it != s.folders.end()) return it->second;
        cache = s.cache;
    }
    if (cache) {
        if (auto listed = CacheAccess::listing(*cache, location)) {
            std::lock_guard lock(s.mutex);
            return s.folders.emplace(location, std::move(listed)).first->second;
        }
    }
    if (sftp_location(location)) {
        auto listed = sftp_folder(location);
        std::lock_guard<std::mutex> lock(s.mutex);
        return s.folders.emplace(location, std::move(listed)).first->second;
    }
    const auto [origin, key] = split(location);
    const vcr::s3::Prefix prefix{origin, key.empty() ? std::string() : key + "/"};
    auto out = std::make_shared<Folder>();
    std::string token;
    do {
        const vcr::http::Response r = get(vcr::s3::listUrl(prefix, "/", token));
        vcr::s3::ListPage page;
        try {
            if (r.status != 200) throw std::runtime_error("status " + std::to_string(r.status));
            page = vcr::s3::parseListPage(r.body);
        } catch (const std::exception& e) {
            throw IoError("cannot list " + location + " (" + e.what() + "): a remote location must answer S3 listings");
        }
        for (const vcr::s3::Object& o : page.objects) {
            const std::string name = o.key.substr(std::min(o.key.size(), prefix.key.size()));
            if (name.empty() || name.find('/') != std::string::npos) continue;
            (*out)[name] = {false, static_cast<std::int64_t>(o.size), o.etag.empty() ? o.lastModified : o.etag,
                            !o.etag.empty() && !o.etag.starts_with("W/")};
        }
        for (const std::string& c : page.commonPrefixes) {
            std::string name = c.substr(std::min(c.size(), prefix.key.size()));
            while (!name.empty() && name.back() == '/') name.pop_back();
            if (!name.empty() && name.find('/') == std::string::npos) (*out)[name].dir = true;
        }
        token = page.nextContinuationToken;
    } while (!token.empty());
    if (cache) CacheAccess::remember(*cache, location, *out);
    std::lock_guard<std::mutex> lock(s.mutex);
    return s.folders.emplace(location, std::move(out)).first->second;
}

// the listing's entry of a remote location; nullptr when its folder does not hold it
const Entry* entry(const std::string& location, std::shared_ptr<const Folder>& keep) {
    const std::string parent = dirname(location), name = basename(location);
    if (name.empty() || parent.size() < 8 || parent.find("://") == std::string::npos || parent.back() == '/') return nullptr;  // the host itself
    keep = folder(parent);
    const auto it = keep->find(name);
    return it == keep->end() ? nullptr : &it->second;
}

struct Merged {
    const std::string* location;
    std::int64_t start, end;
    std::vector<const Range*> parts;
    std::vector<char> buffer;

    Range target() {
        if (parts.size() == 1) return *parts.front();
        buffer.resize(static_cast<std::size_t>(end - start));
        return {location, start, buffer.size(), buffer.data()};
    }
    void scatter() const {
        if (parts.size() > 1)
            for (const Range* r : parts) std::memcpy(r->out, buffer.data() + (r->offset - start), r->length);
    }
};

// An object may change between listing, metadata and pixel reads. Have vc_reader
// check each response against the listed ETag before publishing any of the gaps.
void fetch_pinned(const std::string& location, const Entry& e, const Range& r) {
    if (!e.strong_etag) return http_get_range_into(location, r.offset, r.length, static_cast<char*>(r.out));
    static vcr::sources::EncodedFiles files([](const std::string&) {
        vcr::zarr::OpenOptions options;
        options.connections = kConnections;
        return options;
    });
    Slot slot;
    auto result = files.readRanges(request_url(location), {{static_cast<std::uint64_t>(r.offset), r.length}}, e.change);
    if (result.size != static_cast<std::uint64_t>(e.size) || result.parts.at(0).size() != r.length)
        throw IoError("projection cache: inconsistent range or object size for " + location);
    std::memcpy(r.out, result.parts[0].data(), r.length);
    auto& s = shared();
    std::lock_guard lock(s.mutex);
    ++s.counts.requests;
    s.counts.bytes += r.length;
}

void cached_read(ProjectionCache& cache, std::vector<Merged>& merged) {
    std::vector<std::span<Merged>> batches;
    for (std::size_t i = 0; i < merged.size();) {
        const auto first = i++;
        while (i < merged.size() && merged[i].location == merged[first].location) ++i;
        batches.emplace_back(merged.data() + first, i - first);
    }
    const int threads = std::min<std::size_t>(batches.size(), 8);
    each(batches.size(), threads, [&](std::size_t i) {
        const auto batch = batches[i];
        const auto& url = *batch.front().location;
        std::shared_ptr<const Folder> keep;
        const auto* info = entry(url, keep);
        if (!info || info->dir) throw IoError("no such remote file in projection listing: " + url);
        std::vector<Range> ranges;
        ranges.reserve(batch.size());
        for (auto& m : batch) {
            if (m.end > info->size) throw IoError("range past end of file: " + url);
            ranges.push_back(m.target());
        }
        CacheAccess::read(cache, url, *info, ranges, [&](const std::vector<Range>& missing) {
            std::vector<Range> pieces;
            for (const auto& r : missing)
                for (std::size_t at = 0; at < r.length; at += kPiece)
                    pieces.push_back({r.location, r.offset + static_cast<std::int64_t>(at),
                                      std::min<std::size_t>(kPiece, r.length - at), static_cast<char*>(r.out) + at});
            each(pieces.size(), kPerCall / threads, [&](std::size_t j) { fetch_pinned(url, *info, pieces[j]); });
        });
        for (const auto& m : batch) m.scatter();
    });
}

std::string stream_file(const std::string& directory, const std::string& location) {
    // <directory>/<host>/<key>, as the location is laid out
    const std::size_t scheme = location.find("://");
    return directory + "/" + location.substr(scheme + 3);
}

std::string stream_directory_in_use() {
    Shared& s = shared();
    std::lock_guard<std::mutex> lock(s.mutex);
    if (!s.stream_directory.empty()) return s.stream_directory;
    if (const char* env = std::getenv("VC_TOMOGRAPHY_STREAM_DIR"); env && *env) return abspath(env);
    throw Error("a remote frame file is to be held on disk while the run reads it, and no stream directory is set: pass --stream_dir DIR, call "
                "set_stream_directory, or set VC_TOMOGRAPHY_STREAM_DIR (a run through a helix holds hundreds of GB at once)");
}

void pwrite_all(int fd, const char* p, std::size_t n, std::int64_t off, const std::string& path) {
    while (n > 0) {
        const ssize_t w = ::pwrite(fd, p, n, off);
        if (w < 0) {
            if (errno == EINTR) continue;
            throw IoError("cannot write " + path + ": " + std::strerror(errno));
        }
        p += w, n -= static_cast<std::size_t>(w), off += w;
    }
}

// the whole remote file written to `path` (a temporary beside it, then renamed)
void fetch(const std::string& location, const std::string& path, std::int64_t bytes) {
    std::error_code ec;
    fs::create_directories(fs::path(path).parent_path(), ec);
    if (ec) throw IoError("cannot make the directory of " + path + ": " + ec.message());
    const fs::space_info space = fs::space(fs::path(path).parent_path(), ec);
    if (!ec && static_cast<std::int64_t>(space.available) < bytes + (std::int64_t{1} << 30))
        throw IoError("the stream directory's disk has " + std::to_string(space.available >> 30) + " GiB free: not enough to hold " + location +
                      " (" + std::to_string(bytes >> 20) + " MiB) and keep 1 GiB free");
    const std::string tmp = path + ".part";
    const int fd = ::open(tmp.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
    if (fd < 0) throw IoError("cannot write " + tmp + ": " + std::strerror(errno));
    try {
        const std::size_t pieces = static_cast<std::size_t>((bytes + kPiece - 1) / kPiece);
        each(pieces, 8, [&](std::size_t i) {
            const std::int64_t at = static_cast<std::int64_t>(i) * kPiece;
            const std::string body = get_range(location, at, static_cast<std::size_t>(std::min(kPiece, bytes - at)));
            pwrite_all(fd, body.data(), body.size(), at, tmp);
        });
    } catch (...) {
        ::close(fd);
        ::unlink(tmp.c_str());
        throw;
    }
    if (::close(fd) != 0 || std::rename(tmp.c_str(), path.c_str()) != 0) {
        ::unlink(tmp.c_str());
        throw IoError("cannot write " + path + ": " + std::strerror(errno));
    }
}

}  // namespace

bool remote(const std::string& location) {
    return location.rfind("https://", 0) == 0 || location.rfind("http://", 0) == 0 || location.rfind("s3://", 0) == 0 || location.rfind("s3+", 0) == 0 ||
           sftp_location(location);
}

bool uses_range_cache(const std::string& location) {
    return remote(location) && !sftp_location(location) && projection_cache() != nullptr;
}

std::string projection_location(const std::string& location) {
    if (remote(location)) return absolute(location);
    if (auto cache = projection_cache()) {
        auto url = CacheAccess::mirror_url(*cache, location);
        if (!url.empty()) return url;
    }
    return location;
}

std::string absolute(const std::string& given) {
    if (!remote(given)) return abspath(given);
    if (sftp_location(given)) {
        std::string url = normal(given);
        while (url.size() > 8 && url.back() == '/') url.pop_back();
        return url;
    }
    std::string url = vcr::zarr::httpUrl(given);  // s3://bucket/key -> https://bucket.s3.amazonaws.com/key
    // the address a bucket's browser page shows: .../index.html#key/
    if (const std::size_t at = url.find("/index.html#"); at != std::string::npos) url = url.substr(0, at) + "/" + url.substr(at + 12);
    if (const std::size_t at = url.find_first_of("?#"); at != std::string::npos) url.erase(at);
    return normal(url);
}

std::string normal(const std::string& location) {
    if (!remote(location)) return normpath(location);
    const std::size_t scheme = location.find("://") + 3;
    return location.substr(0, scheme) + normpath(location.substr(scheme));
}

bool is_file(const std::string& location) {
    if (!remote(location)) return io::is_file(location);
    {
        Shared& s = shared();
        std::lock_guard<std::mutex> lock(s.mutex);
        if (s.hidden.count(location)) return false;
    }
    std::shared_ptr<const Folder> keep;
    const Entry* e = entry(location, keep);
    return e && !e->dir;
}

bool is_dir(const std::string& location) {
    if (!remote(location)) return io::is_dir(location);
    std::shared_ptr<const Folder> keep;
    const Entry* e = entry(location, keep);
    if (e) return e->dir;
    return !folder(location)->empty();  // a location its parent cannot be asked about (a bucket's root)
}

std::vector<std::string> list(const std::string& directory) {
    std::vector<std::string> out;
    if (!remote(directory)) {
        std::error_code ec;
        for (fs::directory_iterator it(directory, ec), end; !ec && it != end; it.increment(ec)) out.push_back(it->path().filename().string());
        if (ec) return {};
        std::sort(out.begin(), out.end());
        return out;
    }
    for (const auto& [name, e] : *folder(directory)) out.push_back(name);
    return out;
}

std::int64_t size(const std::string& location) {
    if (!remote(location)) {
        struct stat st;
        if (::stat(location.c_str(), &st) != 0) throw IoError("no such file: " + location);
        return static_cast<std::int64_t>(st.st_size);
    }
    std::shared_ptr<const Folder> keep;
    const Entry* e = entry(location, keep);
    if (!e || e->dir) throw IoError("no such remote file: " + location);
    return e->size;
}

std::string state(const std::string& location) {
    if (!remote(location)) {
        struct stat st;
        if (::stat(location.c_str(), &st) != 0) throw Error("no such file: " + location);
#ifdef __APPLE__
        const long long ns = static_cast<long long>(st.st_mtimespec.tv_sec) * 1000000000LL + st.st_mtimespec.tv_nsec;
#else
        const long long ns = static_cast<long long>(st.st_mtim.tv_sec) * 1000000000LL + st.st_mtim.tv_nsec;
#endif
        return fs::absolute(location).lexically_normal().string() + "|" + std::to_string(static_cast<long long>(st.st_size)) + "|" + std::to_string(ns);
    }
    std::shared_ptr<const Folder> keep;
    const Entry* e = entry(location, keep);
    if (!e || e->dir) throw Error("no such remote file: " + location);
    return location + "|" + std::to_string(e->size) + "|" + e->change;
}

std::shared_ptr<const std::string> bytes(const std::string& location, std::int64_t most) {
    Shared& s = shared();
    {
        std::lock_guard<std::mutex> lock(s.mutex);
        const auto it = s.whole.find(location);
        if (it != s.whole.end()) return it->second;
    }
    if (size(location) > most) throw IoError(location + " is " + std::to_string(size(location) >> 20) + " MiB: too large to read into memory as a master file");
    auto out = std::make_shared<std::string>(whole(location));
    std::lock_guard<std::mutex> lock(s.mutex);
    return s.whole.emplace(location, std::move(out)).first->second;
}

std::string whole(const std::string& location) {
    const std::int64_t n = size(location);
    std::string out(static_cast<std::size_t>(n), '\0');
    const std::size_t pieces = static_cast<std::size_t>((n + kPiece - 1) / kPiece);
    if (sftp_location(location) || projection_cache()) {
        if (n) read({Range{&location, 0, static_cast<std::size_t>(n), out.data()}});
        return out;
    }
    each(pieces, 16, [&](std::size_t i) {
        const std::int64_t at = static_cast<std::int64_t>(i) * kPiece;
        http_get_range_into(location, at, static_cast<std::size_t>(std::min(kPiece, n - at)), out.data() + at);
    });
    return out;
}

void read(const std::vector<Range>& ranges) {
    if (ranges.empty()) return;
    const auto cache = projection_cache();
    // SFTP: adaptive batch sizing across all active sessions, reusing persistent per-session read handles.
    if (sftp_location(*ranges.front().location)) {
        if (cache && cache->offline()) throw IoError("SFTP reads are unavailable in projection cache offline mode");
        std::size_t total_bytes = 0;
        for (const Range& r : ranges) total_bytes += r.length;
        const std::size_t active = sftp_sessions();
        const std::size_t batch_bytes = std::clamp<std::size_t>(total_bytes / std::max<std::size_t>(1, active), kSftpMinBatchBytes, kSftpMaxBatchBytes);
        const std::size_t piece_bytes = std::min(kSftpPiece, batch_bytes);
        std::map<std::string, std::vector<SftpRange>> files;
        for (const Range& r : ranges)
            for (std::size_t at = 0; at < r.length; at += piece_bytes)
                files[*r.location].push_back({r.offset + static_cast<std::int64_t>(at), std::min(piece_bytes, r.length - at), static_cast<char*>(r.out) + at});
        struct Batch {
            const std::string* location;
            const SftpRange* first;
            std::size_t count;
        };
        std::vector<Batch> batches;
        for (const auto& [location, list] : files)
            for (std::size_t i = 0; i < list.size();) {
                std::size_t n = 0, bytes = 0;
                while (i + n < list.size() && n < kSftpBatch && (n == 0 || bytes + list[i + n].length <= batch_bytes)) bytes += list[i + n].length, ++n;
                batches.push_back({&location, list.data() + i, n});
                i += n;
            }
        each(batches.size(), static_cast<int>(active), [&](std::size_t i) { sftp_read(*batches[i].location, batches[i].first, batches[i].count); });
        return;
    }
    // HTTP/S3: group by URL, sort by offset, coalesce nearby ranges (gap <= 64 KiB, merged span <= 8 MiB),
    // and stream single-range groups zero-copy directly into Range::out.
    std::map<std::string, std::vector<const Range*>> by_url;
    for (const Range& r : ranges) {
        if (!r.length) continue;
        if (r.offset < 0 || r.length > static_cast<std::uint64_t>(INT64_MAX - r.offset)) throw IoError("invalid remote byte range");
        by_url[*r.location].push_back(&r);
    }
    std::vector<Merged> merged;
    for (auto& [loc, list] : by_url) {
        std::sort(list.begin(), list.end(), [](const Range* a, const Range* b) {
            return a->offset < b->offset || (a->offset == b->offset && a->length > b->length);
        });
        for (const Range* r : list) {
            const std::int64_t r_end = r->offset + static_cast<std::int64_t>(r->length);
            if (!merged.empty() && merged.back().location == &loc) {
                const std::int64_t new_end = std::max(merged.back().end, r_end);
                const std::size_t new_span = static_cast<std::size_t>(new_end - merged.back().start);
                // A gap in a sparse mirror need not exist. Never widen a cache read across one.
                if (r->offset - merged.back().end <= (cache ? 0 : kCoalesceGap) &&
                    (new_span <= kCoalesceMax || (cache && r->offset < merged.back().end))) {
                    merged.back().end = new_end;
                    merged.back().parts.push_back(r);
                    continue;
                }
            }
            merged.push_back({&loc, r->offset, r_end, {r}, {}});
        }
    }
    if (cache) {
        cached_read(*cache, merged);
        return;
    }
    each(merged.size(), kPerCall, [&](std::size_t i) {
        auto& m = merged[i];
        const Range r = m.target();
        http_get_range_into(*m.location, r.offset, r.length, static_cast<char*>(r.out));
        m.scatter();
    });
}

int hold(const std::string& location) {
    if (const auto cache = projection_cache(); cache && (cache->offline() || !sftp_location(location)))
        throw IoError("projection cache requires range reads for " + location);
    const std::string path = stream_file(stream_directory_in_use(), location);
    Shared& s = shared();
    for (;;) {
        {
            std::unique_lock<std::mutex> lock(s.mutex);
            s.changed.wait(lock, [&] { return !s.fetching.count(location); });
            if (s.files.count(location)) {
                const int fd = ::open(path.c_str(), O_RDONLY);
                if (fd >= 0) return fd;
                s.counts.held_bytes -= static_cast<std::uint64_t>(s.files[location]);  // removed behind our back: fetch it again
                s.files.erase(location);
            }
            s.fetching.insert(location);
        }
        std::int64_t n = 0;
        std::string error;
        try {
            n = size(location);
            fetch(location, path, n);
        } catch (const std::exception& e) {
            error = e.what();
        }
        {
            std::lock_guard<std::mutex> lock(s.mutex);
            s.fetching.erase(location);
            if (error.empty()) {
                s.files[location] = n;
                ++s.counts.files;
                s.counts.file_bytes += static_cast<std::uint64_t>(n);
                s.counts.held_bytes += static_cast<std::uint64_t>(n);
                s.counts.held_peak = std::max(s.counts.held_peak, s.counts.held_bytes);
            }
        }
        s.changed.notify_all();
        if (!error.empty()) throw IoError(error);
    }
}

bool held(const std::string& location) {
    Shared& s = shared();
    std::lock_guard<std::mutex> lock(s.mutex);
    return s.files.count(location) > 0;
}

void let_go(const std::string& location) {
    Shared& s = shared();
    std::string directory;
    {
        std::unique_lock<std::mutex> lock(s.mutex);
        s.changed.wait(lock, [&] { return !s.fetching.count(location); });
        const auto it = s.files.find(location);
        if (it == s.files.end()) return;
        s.counts.held_bytes -= static_cast<std::uint64_t>(it->second);
        s.files.erase(it);
        directory = s.stream_directory;
    }
    if (directory.empty())
        if (const char* env = std::getenv("VC_TOMOGRAPHY_STREAM_DIR"); env && *env) directory = abspath(env);
    if (directory.empty()) return;
    // the file, then the folders it leaves empty below the stream directory (which stays: it may be the caller's)
    fs::path p = stream_file(directory, location);
    std::error_code ec;
    fs::remove(p, ec);
    for (p = p.parent_path(); !ec && p.string().size() > directory.size() && p.string().compare(0, directory.size(), directory) == 0; p = p.parent_path())
        if (!fs::remove(p, ec)) break;  // not empty (or gone)
}

}  // namespace io::source

bool is_remote(const std::string& location) { return io::source::remote(location); }

void set_projection_cache(std::shared_ptr<ProjectionCache> cache) {
    auto& s = io::source::shared();
    std::lock_guard lock(s.mutex);
    if (!s.files.empty() || !s.fetching.empty() || s.in_flight)
        throw Error("set the projection cache before opening readers");
    s.whole.clear();
    s.folders.clear();
    s.cache = std::move(cache);
}

std::shared_ptr<ProjectionCache> projection_cache() {
    auto& s = io::source::shared();
    std::lock_guard lock(s.mutex);
    return s.cache;
}

void hide_remote_files(const std::vector<std::string>& locations) {
    auto& s = io::source::shared();
    std::lock_guard<std::mutex> lock(s.mutex);
    s.hidden.clear();
    for (const std::string& l : locations) s.hidden.insert(io::source::absolute(l));
}

void set_stream_directory(const std::string& directory) {
    auto& s = io::source::shared();
    std::lock_guard<std::mutex> lock(s.mutex);
    if (!s.files.empty() || !s.fetching.empty()) throw Error("the stream directory cannot change while it holds files of a run");
    s.stream_directory = directory.empty() ? std::string() : io::abspath(directory);
}

std::string stream_directory() {
    auto& s = io::source::shared();
    std::lock_guard<std::mutex> lock(s.mutex);
    return s.stream_directory;
}

RemoteCounts remote_counts() {
    auto& s = io::source::shared();
    std::lock_guard<std::mutex> lock(s.mutex);
    return s.counts;
}

}  // namespace vc_tomography
