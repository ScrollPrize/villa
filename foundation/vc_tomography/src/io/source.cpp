#include "io/source.hpp"

#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <condition_variable>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <map>
#include <mutex>
#include <optional>
#include <set>
#include <span>
#include <thread>

#include "io/paths.hpp"
#include "io/text_file.hpp"
#include "vc_reader/http.hpp"
#include "vc_reader/s3_listing.hpp"
#include "vc_reader/sftp.hpp"
#include "vc_reader/zarr.hpp"
#include "vc_tomography/common.hpp"
#include "vc_tomography/remote.hpp"

namespace vc_tomography {
namespace io::source {
namespace {

namespace fs = std::filesystem;

// Requests in flight at once, of every caller together; the requests one call makes at once; and the size of the
// pieces a whole file is fetched in (each one request).
constexpr int kConnections = 48;
constexpr int kPerCall = 32;
constexpr std::int64_t kPiece = std::int64_t{16} << 20;

struct Entry {
    bool dir = false;
    std::int64_t size = 0;
    std::string change;  // the object's ETag, else its time of change
};
using Folder = std::map<std::string, Entry>;

struct Shared {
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

constexpr std::size_t kSftpSessions = 48;  // (what the ESRF transfer host takes from one client)
// A session that keeps sending moves about 15 MB/s from ESRF (a stream there needs a second or two to get up to
// speed, and falls back when it pauses), so a file's ranges go down one session together, pipelined, and only what
// is long enough to be worth a second stream is split: batches of about kSftpBatchBytes, long ranges in pieces.
constexpr std::size_t kSftpBatch = 4096;
constexpr std::size_t kSftpBatchBytes = std::size_t{8} << 20;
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

std::unique_ptr<vcr::sftp::Session> sftp_login(const vcr::sftp::Url& url, std::string& error) {
    for (int attempt = 0; attempt < 6; ++attempt) {
        if (attempt) std::this_thread::sleep_for(std::chrono::milliseconds(400 * attempt));
        try {
            return std::make_unique<vcr::sftp::Session>(url);
        } catch (const std::exception& e) {
            error = e.what();
        }
    }
    return nullptr;
}

struct SftpPool {
    std::mutex mutex;
    std::condition_variable available;
    std::vector<std::unique_ptr<vcr::sftp::Session>> idle;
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
        for (std::size_t k = 0; k < kSftpLogins; ++k)
            warmers.emplace_back([this, url] {
                for (;;) {
                    {
                        std::lock_guard<std::mutex> lock(mutex);
                        if (stop || open >= kSftpSessions) return;
                        ++open;
                    }
                    std::string error;
                    std::unique_ptr<vcr::sftp::Session> session = sftp_login(url, error);
                    {
                        std::lock_guard<std::mutex> lock(mutex);
                        if (session) idle.push_back(std::move(session));
                        else --open;
                    }
                    available.notify_all();
                    if (!session) return;  // (the requests' own logins report what is wrong)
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
// kSftpSessions
class SftpLease {
  public:
    explicit SftpLease(const vcr::sftp::Url& url) : pool_(sftp_pool(url)) {
        sftp_authenticate();
        std::unique_lock<std::mutex> lock(pool_.mutex);
        pool_.warm(url);
        pool_.available.wait(lock, [&] { return !pool_.idle.empty() || pool_.open < kSftpSessions; });
        if (!pool_.idle.empty()) {
            session_ = std::move(pool_.idle.back());
            pool_.idle.pop_back();
            return;
        }
        ++pool_.open;
        lock.unlock();
        std::string error;
        session_ = sftp_login(url, error);
        if (!session_) {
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
            if (session_ && healthy_) pool_.idle.push_back(std::move(session_));
            else --pool_.open;
        }
        pool_.available.notify_all();
    }
    vcr::sftp::Session& operator*() { return *session_; }
    void broken() { healthy_ = false; }

  private:
    SftpPool& pool_;
    std::unique_ptr<vcr::sftp::Session> session_;
    bool healthy_ = true;
};

// work(session) on a session of the location's host; a session whose transport failed is dropped and the work
// tried again on another (three times), an answer of the server (no such file) is passed on
template <class Work>
auto with_sftp(const std::string& location, Work&& work) {
    const vcr::sftp::Url url = vcr::sftp::parseUrl(location);
    for (int attempt = 0;; ++attempt) {
        SftpLease lease(url);
        try {
            return work(*lease, url.path);
        } catch (const vcr::sftp::StatusError&) {
            throw;
        } catch (const std::exception& e) {
            lease.broken();
            if (attempt >= 3) throw IoError("cannot read " + location + ": " + e.what());
        }
    }
}

struct SftpRange {
    std::int64_t offset = 0;
    std::size_t length = 0;
    char* out = nullptr;
};

// ranges of one file, through one open handle
void sftp_read(const std::string& location, const SftpRange* ranges, std::size_t n) {
    Slot slot;
    std::uint64_t got = 0;
    try {
        with_sftp(location, [&](vcr::sftp::Session& session, const std::string& path) {
            got = 0;
            const auto handle = session.open(path, vcr::sftp::Read);
            try {
                // every range's requests in flight together: the ranges cost a transfer of their total size,
                // not a round trip each
                std::vector<vcr::sftp::Session::ReadRange> all(n);
                for (std::size_t i = 0; i < n; ++i) {
                    all[i] = {static_cast<std::uint64_t>(ranges[i].offset), std::span<std::byte>(reinterpret_cast<std::byte*>(ranges[i].out), ranges[i].length)};
                    got += ranges[i].length;
                }
                session.read(handle, all);
            } catch (...) {
                try {
                    session.close(handle);
                } catch (...) {
                }
                throw;
            }
            session.close(handle);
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

// bytes [offset, offset + length) of a remote file
std::string get_range(const std::string& location, std::int64_t offset, std::size_t length) {
    if (length == 0) return {};
    if (sftp_location(location)) {
        std::string body(length, '\0');
        if (length > kSftpPiece) {  // (in pieces, over the sessions)
            read({Range{&location, offset, length, body.data()}});
            return body;
        }
        const SftpRange range{offset, length, body.data()};
        sftp_read(location, &range, 1);
        return body;
    }
    const std::string range = "bytes=" + std::to_string(offset) + "-" + std::to_string(offset + static_cast<std::int64_t>(length) - 1);
    vcr::http::Response r = get(request_url(location), {{"Range", range}, {"Accept-Encoding", "identity"}});
    if (r.status == 404) throw IoError("no such remote file: " + location);
    if (r.status != 206 || r.body.size() != length)
        throw IoError(location + ": the server did not return the bytes asked for (" + range + "; status " + std::to_string(r.status) + ", " +
                      std::to_string(r.body.size()) + " bytes)");
    return std::move(r.body);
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
    {
        std::lock_guard<std::mutex> lock(s.mutex);
        const auto it = s.folders.find(location);
        if (it != s.folders.end()) return it->second;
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
            (*out)[name] = {false, static_cast<std::int64_t>(o.size), o.etag.empty() ? o.lastModified : o.etag};
        }
        for (const std::string& c : page.commonPrefixes) {
            std::string name = c.substr(std::min(c.size(), prefix.key.size()));
            while (!name.empty() && name.back() == '/') name.pop_back();
            if (!name.empty() && name.find('/') == std::string::npos) (*out)[name].dir = true;
        }
        token = page.nextContinuationToken;
    } while (!token.empty());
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
    if (sftp_location(location)) {  // (read() splits it over the sessions)
        if (n) read({Range{&location, 0, static_cast<std::size_t>(n), out.data()}});
        return out;
    }
    each(pieces, 16, [&](std::size_t i) {
        const std::int64_t at = static_cast<std::int64_t>(i) * kPiece;
        const std::string body = get_range(location, at, static_cast<std::size_t>(std::min(kPiece, n - at)));
        std::memcpy(out.data() + at, body.data(), body.size());
    });
    return out;
}

void read(const std::vector<Range>& ranges) {
    // SFTP: the ranges of a file in batches, each through one open handle of one session
    if (!ranges.empty() && sftp_location(*ranges.front().location)) {
        std::map<std::string, std::vector<SftpRange>> files;
        for (const Range& r : ranges)
            for (std::size_t at = 0; at < r.length; at += kSftpPiece)
                files[*r.location].push_back({r.offset + static_cast<std::int64_t>(at), std::min(kSftpPiece, r.length - at), static_cast<char*>(r.out) + at});
        struct Batch {
            const std::string* location;
            const SftpRange* first;
            std::size_t count;
        };
        std::vector<Batch> batches;
        for (const auto& [location, list] : files)
            for (std::size_t i = 0; i < list.size();) {
                std::size_t n = 0, bytes = 0;
                while (i + n < list.size() && n < kSftpBatch && (n == 0 || bytes + list[i + n].length <= kSftpBatchBytes)) bytes += list[i + n].length, ++n;
                batches.push_back({&location, list.data() + i, n});
                i += n;
            }
        each(batches.size(), static_cast<int>(kSftpSessions), [&](std::size_t i) { sftp_read(*batches[i].location, batches[i].first, batches[i].count); });
        return;
    }
    each(ranges.size(), kPerCall, [&](std::size_t i) {
        const Range& r = ranges[i];
        const std::string body = get_range(*r.location, r.offset, r.length);
        std::memcpy(r.out, body.data(), body.size());
    });
}

int hold(const std::string& location) {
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
