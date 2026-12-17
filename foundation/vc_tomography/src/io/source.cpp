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
#include <list>
#include <map>
#include <mutex>
#include <optional>
#include <set>
#include <span>
#include <thread>
#include <ctime>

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
constexpr int kConnections = 64;
constexpr int kPerCall = 64;
constexpr std::int64_t kPiece = std::int64_t{16} << 20;
// HTTP/S3 range coalescing: merge sorted ranges of the same URL separated by <= kCoalesceGap up to kCoalesceMax.
constexpr std::int64_t kCoalesceGap = std::int64_t{64} << 10;
constexpr std::size_t kCoalesceMax = std::size_t{8} << 20;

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

// ---------------------------------------------------------------- S3 and HTTP
// An s3:// location (s3://bucket/key, or s3+REGION://bucket/key) is requested from its bucket's endpoint, signed
// (AWS Signature Version 4) when the process has AWS credentials: keys in the environment, a profile, or the
// temporary keys of a Kubernetes service account's role (vc_reader's awsCredentials, which refreshes them). Without
// credentials, or for an http(s):// location, requests go unsigned, as to a public bucket.
constexpr std::int64_t kKeysChecked = 300;  // ask for the credentials again after this many seconds

struct Bucket {
    std::string origin;  // the URL objects' keys are appended to (no trailing '/')
    std::mutex mutex;
    vcr::zarr::Access access;  // guarded by mutex
    std::int64_t checked = 0;  // guarded by mutex
    std::unique_ptr<vcr::http::Session> session;  // signing; null: requests are unsigned
};

std::string env_text(const char* name, std::string otherwise = {}) {
    const char* v = std::getenv(name);
    std::string text = v && *v ? std::string(v) : std::move(otherwise);
    while (!text.empty() && text.back() == '/') text.pop_back();
    return text;
}

std::int64_t now_s() { return static_cast<std::int64_t>(std::time(nullptr)); }

void sign_with(Bucket& b) {  // (b.mutex held)
    b.session->sign({b.access.auth.user, b.access.auth.secret, b.access.auth.token, b.access.auth.region});
    b.checked = now_s();
}

// the bucket's keys asked for again when it is time (or `now`, after a refusal); false when there are none
bool refresh(Bucket& b, bool now) {
    if (!b.session) return false;
    std::lock_guard<std::mutex> lock(b.mutex);
    const std::int64_t t = now_s();
    const bool expiring = b.access.auth.expires && b.access.auth.expires - 600 <= t;
    if (!now && !expiring && t - b.checked < kKeysChecked) return true;
    try {
        vcr::zarr::reloadEnvironmentKeys(b.access);
    } catch (const std::exception& e) {
        throw IoError(std::string("cannot renew the AWS credentials: ") + e.what());
    }
    sign_with(b);
    return true;
}

std::pair<std::string, std::string> s3_parts(const std::string& location) {  // s3[+region]://bucket/key -> bucket, key
    const std::size_t scheme = location.find("://") + 3;
    const std::size_t slash = location.find('/', scheme);
    std::string bucket = location.substr(scheme, slash == std::string::npos ? std::string::npos : slash - scheme);
    std::string key = slash == std::string::npos ? std::string() : location.substr(slash + 1);
    while (!key.empty() && key.back() == '/') key.pop_back();
    if (bucket.empty()) throw Error("no bucket in " + location);
    return {bucket, key};
}

Bucket& bucket(const std::string& location) {
    static std::mutex mutex;
    static std::map<std::string, std::unique_ptr<Bucket>> buckets;
    const std::size_t scheme = location.find("://");
    const auto [name, key] = s3_parts(location);
    const std::string id = location.substr(0, scheme) + "://" + name;
    std::lock_guard<std::mutex> lock(mutex);
    auto& b = buckets[id];
    if (b) return *b;
    b = std::make_unique<Bucket>();
    vcr::zarr::Access access;
    try {
        access = vcr::zarr::resolveAccess("s3://" + name, vcr::zarr::AuthMode::Auto);  // (the bucket's own region)
    } catch (const std::exception& e) {
        throw IoError("cannot get AWS credentials for " + id + ": " + e.what());
    }
    if (access.kind == vcr::zarr::Access::Kind::S3) {
        b->origin = access.url("s3://" + name + "/");
        b->access = std::move(access);
        b->session = std::make_unique<vcr::http::Session>([] {
            vcr::http::Options o;
            o.connections = kConnections;
            return o;
        }());
        std::lock_guard<std::mutex> keys(b->mutex);
        sign_with(*b);
    } else if (const std::string endpoint = env_text("AWS_ENDPOINT_URL_S3", env_text("AWS_ENDPOINT_URL")); !endpoint.empty()) {
        b->origin = endpoint + "/" + name;  // unsigned, path-style at the endpoint given
    } else {  // unsigned: the bucket's own regional endpoint
        std::string regional = location.substr(0, scheme) + "://" + name;
        if (regional.rfind("s3://", 0) == 0)
            if (const auto region = vcr::zarr::bucketRegion(name)) regional = "s3+" + *region + "://" + name;
        b->origin = vcr::zarr::httpUrl(regional);
    }
    while (!b->origin.empty() && b->origin.back() == '/') b->origin.pop_back();
    return *b;
}

// where a remote location is requested: the origin and key ("https://host/a/b" -> "https://host", "a/b") and,
// for an s3:// location, its bucket
struct Where {
    std::string origin, key;
    Bucket* bucket = nullptr;
};
Where where(const std::string& location) {
    if (location.rfind("s3://", 0) == 0 || location.rfind("s3+", 0) == 0) {
        Bucket& b = bucket(location);
        return {b.origin, s3_parts(location).second, &b};
    }
    const auto p = vcr::s3::splitPrefixUrl(location);
    if (!p) throw Error("not a remote location: " + location);
    std::string key = p->key;
    while (!key.empty() && key.back() == '/') key.pop_back();
    return {p->origin, key, nullptr};
}

vcr::http::Response get(const Where& w, const std::string& url, const vcr::http::Headers& headers = {}) {
    Slot slot;
    vcr::http::Response r;
    const bool signing = w.bucket && refresh(*w.bucket, false);
    vcr::http::Session& through = signing ? *w.bucket->session : session();
    try {
        r = through.request("GET", url, {}, headers);
        // refused or expired keys: renewed once (a role's keys can run out between two checks)
        if (signing && (r.status == 403 || (r.status == 400 && r.body.find("ExpiredToken") != std::string::npos))) {
            refresh(*w.bucket, true);
            r = through.request("GET", url, {}, headers);
        }
    } catch (const IoError&) {
        throw;
    } catch (const std::exception& e) {
        throw IoError("cannot read " + url + ": " + e.what());
    }
    if (r.status == 401 || r.status == 403)
        throw IoError("access to " + url + " denied (HTTP " + std::to_string(r.status) + ", " +
                      (signing ? "signed with the AWS credentials found)" : "unsigned: give an s3:// location and AWS credentials for a private bucket)"));
    Shared& s = shared();
    std::lock_guard<std::mutex> lock(s.mutex);
    ++s.counts.requests;
    s.counts.bytes += r.body.size();
    return r;
}

// Stream bytes [offset, offset + length) of a remote HTTP/S3 object directly into `dst` (zero-copy). Signed as get()
// signs: through the bucket's session, and a refusal or an expired token renews the keys and retries once.
void http_get_range_into(const std::string& location, std::int64_t offset, std::size_t length, char* dst) {
    if (length == 0) return;
    Slot slot;
    const std::string range = "bytes=" + std::to_string(offset) + "-" + std::to_string(offset + static_cast<std::int64_t>(length) - 1);
    const Where w = where(location);
    const std::string url = vcr::s3::objectUrl(w.origin, w.key);
    const bool signing = w.bucket && refresh(*w.bucket, false);
    vcr::http::Session& through = signing ? *w.bucket->session : session();
    std::size_t written = 0;
    long status = 0;
    const auto attempt = [&] {
        return through.get_stream(
            url,
            [&] { written = 0; },
            [&](const char* p, std::size_t n) {
                if (n > length - written) throw std::runtime_error("HTTP range response exceeds requested length");
                std::memcpy(dst + written, p, n);
                written += n;
            },
            {{"Range", range}, {"Accept-Encoding", "identity"}},
            206);
    };
    // (get_stream throws for a refusal: "GET url: HTTP 403: ...", an expired token's 400 naming ExpiredToken)
    const auto denied = [](const std::string& what) { return what.find("HTTP 401") != std::string::npos || what.find("HTTP 403") != std::string::npos; };
    const auto expired = [](const std::string& what) { return what.find("HTTP 400") != std::string::npos && what.find("ExpiredToken") != std::string::npos; };
    try {
        try {
            status = attempt();
        } catch (const std::exception& e) {
            if (!signing || !(denied(e.what()) || expired(e.what()))) throw;
            refresh(*w.bucket, true);
            status = attempt();
        }
    } catch (const IoError&) {
        throw;
    } catch (const std::exception& e) {
        if (denied(e.what()))
            throw IoError("access to " + url + " denied (" + (signing ? "signed with the AWS credentials found)" : "unsigned: give an s3:// location and AWS credentials for a private bucket)") + ": " + e.what());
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
    const Where w = where(location);
    const vcr::s3::Prefix prefix{w.origin, w.key.empty() ? std::string() : w.key + "/"};
    auto out = std::make_shared<Folder>();
    std::string token;
    do {
        const vcr::http::Response r = get(w, vcr::s3::listUrl(prefix, "/", token));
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
    // a public bucket's objects as https://bucket.s3.amazonaws.com/key (requested unsigned, as before); any other
    // bucket's, however given, as s3://bucket/key: requested signed when there are AWS credentials
    std::string url = given;
    if (vcr::zarr::isPublicLocation(url)) url = vcr::zarr::httpUrl(url);
    // the address a bucket's browser page shows: .../index.html#key/
    if (const std::size_t at = url.find("/index.html#"); at != std::string::npos) url = url.substr(0, at) + "/" + url.substr(at + 12);
    if (const std::size_t at = url.find_first_of("?#"); at != std::string::npos) url.erase(at);
    if (url.rfind("http", 0) == 0 && !vcr::zarr::isPublicLocation(url))
        if (const auto s3 = vcr::zarr::s3Location(url)) url = *s3;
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
        http_get_range_into(location, at, static_cast<std::size_t>(std::min(kPiece, n - at)), out.data() + at);
    });
    return out;
}

void read(const std::vector<Range>& ranges) {
    if (ranges.empty()) return;
    // SFTP: adaptive batch sizing across all active sessions, reusing persistent per-session read handles.
    if (sftp_location(*ranges.front().location)) {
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
    for (const Range& r : ranges)
        if (r.length > 0) by_url[*r.location].push_back(&r);
    struct Merged {
        const std::string* location = nullptr;
        std::int64_t start = 0, end = 0;
        std::vector<const Range*> parts;
    };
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
                if (r->offset <= merged.back().end + kCoalesceGap && new_span <= kCoalesceMax) {
                    merged.back().end = new_end;
                    merged.back().parts.push_back(r);
                    continue;
                }
            }
            merged.push_back({&loc, r->offset, r_end, {r}});
        }
    }
    each(merged.size(), kPerCall, [&](std::size_t i) {
        const Merged& m = merged[i];
        if (m.parts.size() == 1) {
            const Range* r = m.parts[0];
            http_get_range_into(*m.location, r->offset, r->length, static_cast<char*>(r->out));
            return;
        }
        const std::size_t span = static_cast<std::size_t>(m.end - m.start);
        std::vector<char> buf(span);
        http_get_range_into(*m.location, m.start, span, buf.data());
        for (const Range* r : m.parts)
            std::memcpy(r->out, buf.data() + static_cast<std::size_t>(r->offset - m.start), r->length);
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
    s.counts.held_peak = s.counts.held_bytes;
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
