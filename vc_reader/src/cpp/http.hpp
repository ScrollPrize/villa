// HTTP(S) requests over libcurl handles shared by the whole process: anonymous,
// HTTP basic auth, or signed for S3 (AWS Signature Version 4). sftp:// and ssh://
// URLs are read through pooled OpenSSH sessions and answered with the same responses.
#pragma once

#include "reader_types.hpp"
#include "sigv4.hpp"
#include "vc_reader/sftp.hpp"

#if defined(_WIN32) && !defined(NOMINMAX)
#define NOMINMAX  // curl.h includes <windows.h>
#endif
#include <curl/curl.h>

#ifdef _WIN32
#include <process.h>
#else
#include <csignal>
#include <sys/resource.h>
#include <unistd.h>
#endif

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <ctime>
#include <functional>
#include <exception>
#include <filesystem>
#include <cctype>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace vcr {

// Process-wide libcurl setup. Every handle sets CURLOPT_NOSIGNAL, so libcurl
// does not guard its socket writes: a write on a connection the server closed
// would raise SIGPIPE and kill the process. Ignore it; the write fails instead.
inline void initCurl()
{
    static std::once_flag init;
    std::call_once(init, [] {
        curl_global_init(CURL_GLOBAL_DEFAULT);
#ifndef _WIN32
        std::signal(SIGPIPE, SIG_IGN);
#endif
    });
}

struct HttpOptions {
    // Concurrent requests of one client; also how many idle connections to an
    // origin the process keeps for the client's returning handles (CurlHandles).
    int connections = 16;
    long connect_timeout_ms = 10000;
    long stall_timeout_s = 10;     // abort an attempt after this long without receiving data
    int retries = 5;
    Auth auth;
    long request_timeout_ms = 0;
    bool path_as_is = false;
    bool bypass_proxy = false;
};

struct HttpResponse {
    long status = 0;
    std::string etag, modified, content_range;
    // Whether etag names these exact bytes. A weak HTTP tag (W/...) does not,
    // nor does the SFTP adapter's, made from the file's size and modification
    // time: a file rewritten with both unchanged keeps its tag.
    bool etag_names_bytes = true;
    std::size_t bytes = 0;
    std::optional<std::size_t> content_length;
    std::string content_encoding, content_type;
};

// The CA bundle to use instead of libcurl's built-in one: empty when that one exists (or
// libcurl has none), else the first of this machine's bundles (same list as Go's crypto/x509).
inline std::string select_ca_bundle(const std::string& builtin)
{
    std::error_code error;
    if (builtin.empty() || std::filesystem::exists(builtin, error))
        return {};
    for (const char* candidate : {"/etc/ssl/certs/ca-certificates.crt",                // Debian, Ubuntu, Arch
                                  "/etc/pki/tls/certs/ca-bundle.crt",                  // Fedora, RHEL
                                  "/etc/ssl/ca-bundle.pem",                            // openSUSE
                                  "/etc/pki/tls/cacert.pem",                           // OpenELEC
                                  "/etc/pki/ca-trust/extracted/pem/tls-ca-bundle.pem", // CentOS, RHEL 7
                                  "/etc/ssl/cert.pem"})                                // Alpine
        if (std::filesystem::is_regular_file(candidate, error))
            return candidate;
    return {};
}

struct CaPaths {
    std::string bundle;
    std::string directory;
};

template<class GetEnv>
inline CaPaths ca_paths_from_env(GetEnv getenv)
{
    CaPaths paths;
    for (const char* name : {"CURL_CA_BUNDLE", "SSL_CERT_FILE", "AWS_CA_BUNDLE"}) {
        if (const char* value = getenv(name); value && *value) {
            paths.bundle = value;
            break;
        }
    }
    if (const char* value = getenv("SSL_CERT_DIR"); value && *value)
        paths.directory = value;
    return paths;
}

inline void configure_ca_trust(CURL* h)
{
    const auto paths = ca_paths_from_env(std::getenv);
#if defined(_WIN32)
    // MSYS2's OpenSSL-backed libcurl defaults to a CA bundle under /ucrt64
    // that end-user machines lack; verify against the Windows store instead.
    if (paths.bundle.empty()) {
        curl_easy_setopt(h, CURLOPT_SSL_OPTIONS, static_cast<long>(CURLSSLOPT_NATIVE_CA));
        // An HTTPS proxy is verified with its own options.
        curl_easy_setopt(h, CURLOPT_PROXY_SSL_OPTIONS, static_cast<long>(CURLSSLOPT_NATIVE_CA));
    }
#elif defined(__linux__) && LIBCURL_VERSION_NUM >= 0x075400
    // A portable libcurl (the AppImage's Debian one) looks for its CA bundle at the
    // path it was built with, which Fedora, RHEL and openSUSE do not have. When that
    // bundle is missing, use the one this machine has.
    static const std::string host_ca_bundle = [h] {
        char* builtin = nullptr;
        curl_easy_getinfo(h, CURLINFO_CAINFO, &builtin);
        return select_ca_bundle(builtin ? builtin : "");
    }();
    if (!host_ca_bundle.empty()) {
        curl_easy_setopt(h, CURLOPT_CAINFO, host_ca_bundle.c_str());
        curl_easy_setopt(h, CURLOPT_PROXY_CAINFO, host_ca_bundle.c_str());
    }
#endif

    if (paths.bundle.empty() && paths.directory.empty())
        return;
    const auto* version = curl_version_info(CURLVERSION_NOW);
    const bool https_proxy = version && (version->features & CURL_VERSION_HTTPS_PROXY);
    const auto set_path = [h](CURLoption option, const std::string& path) {
        const auto rc = curl_easy_setopt(h, option, path.c_str());
        // Without directory support, TLS falls back to the other roots; plain HTTP needs none.
        const bool directory = option == CURLOPT_CAPATH || option == CURLOPT_PROXY_CAPATH;
        if (rc != CURLE_OK && !(directory && rc == CURLE_NOT_BUILT_IN))
            throw std::runtime_error(std::string("cannot configure TLS trust: ") + curl_easy_strerror(rc));
    };
    if (!paths.bundle.empty()) {
        set_path(CURLOPT_CAINFO, paths.bundle);
        if (https_proxy) set_path(CURLOPT_PROXY_CAINFO, paths.bundle);
    }
    if (!paths.directory.empty()) {
        set_path(CURLOPT_CAPATH, paths.directory);
        if (https_proxy) set_path(CURLOPT_PROXY_CAPATH, paths.directory);
    }
}

inline long processId()
{
#ifdef _WIN32
    return static_cast<long>(::_getpid());
#else
    return static_cast<long>(::getpid());
#endif
}

// One T for this process, made on first use. A forked child gets a new one:
// the parent's may hold state of threads the child does not have (connections
// in use, a lock held across fork), so the inherited one is left alone
// (leaked, never touched). Never destroyed: requests may still end during
// static destruction.
template <class T>
T& perProcess()
{
    struct Slot {
        long owner;
        T value;
    };
    static std::atomic<Slot*> current{new Slot{processId(), {}}};
    Slot* slot = current.load(std::memory_order_acquire);
    if (slot->owner == processId())
        return slot->value;
    auto* fresh = new Slot{processId(), {}};
    if (current.compare_exchange_strong(slot, fresh, std::memory_order_acq_rel))
        return fresh->value;
    delete fresh;  // another thread of this process replaced it first
    return slot->value;
}

// The origin a request to `url` connects to, as a key for reusing its
// connection: "scheme://host:port" with scheme and host lowercased and the
// scheme's default port made explicit, plus "%zone" for a scoped IPv6 address.
// Credentials, path, query and fragment are not part of it. Empty when libcurl
// cannot parse the URL; a request with no origin never leaves its handle idle.
inline std::string requestOrigin(const std::string& url)
{
    struct Parsed {
        CURLU* url = curl_url();
        ~Parsed() { curl_url_cleanup(url); }
    } parsed;
    if (!parsed.url || curl_url_set(parsed.url, CURLUPART_URL, url.c_str(), CURLU_NON_SUPPORT_SCHEME) != CURLUE_OK)
        return {};
    const auto part = [&](CURLUPart which, unsigned int flags, std::string& out) {
        char* text = nullptr;
        const CURLUcode rc = curl_url_get(parsed.url, which, &text, flags);
        if (rc == CURLUE_OK && text) out = text;
        curl_free(text);
        return rc;
    };
    std::string scheme, host, port, zone;
    if (part(CURLUPART_SCHEME, 0, scheme) != CURLUE_OK || part(CURLUPART_HOST, 0, host) != CURLUE_OK ||
        part(CURLUPART_PORT, CURLU_DEFAULT_PORT, port) != CURLUE_OK || scheme.empty() || host.empty() || port.empty())
        return {};
    const CURLUcode zoned = part(CURLUPART_ZONEID, 0, zone);
#if LIBCURL_VERSION_NUM >= 0x075100  // 7.81.0 reports a missing zone id as CURLUE_NO_ZONEID
    if (zoned != CURLUE_OK && zoned != CURLUE_NO_ZONEID)
        return {};
#else
    (void)zoned;  // older releases: any answer but a zone id means none
#endif
    for (auto* text : {&scheme, &host})
        for (auto& c : *text) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    std::string origin = scheme + "://" + host;
    if (!zone.empty()) origin += "%" + zone;
    return origin + ":" + port;
}

// The libcurl easy handles of every HttpClient in the process. A handle keeps
// its open connection between requests, and since libcurl 8 also a wakeup
// descriptor of its own (an eventfd on Linux, a socket pair elsewhere), so a
// client with its own handles holds file descriptors for as long as it lives. A process opening many remote arrays (each with a client) used to
// keep hundreds of idle handles and run out of descriptors. Handles are now made
// when a request needs one, shared by all clients (a connection to a host serves
// any client asking that host), and at most kMaxIdle wait idle; the rest are
// closed when their request ends. curl_easy_reset before every request clears
// the previous request's options, credentials included.
//
// A handle keeps at most one connection (CURLOPT_MAXCONNECTS 1) and serves one
// origin (requestOrigin): an idle handle is reused only for its own origin, and
// a request to another origin gets a new handle. A handle that served another
// host meanwhile would otherwise keep its connection to the first, and the
// first's next request would open another: one process kept 64 idle
// connections to a hosted store whose clients have 4 request slots, the
// server's limit. A returning handle stays idle only while its origin has fewer
// idle handles than the returning client's `connections`, so an origin's idle
// connections never exceed the largest `connections` of the clients that
// returned handles for it (and shrink as clients with smaller limits use and
// return them). When the pool is full, the handle idle longest, of any origin,
// makes room. A handle whose request failed at the transport level, was
// aborted or followed a redirect is closed instead: which connection it still
// holds is not known.
class CurlHandles {
public:
    static constexpr std::size_t kMaxIdle = 128;

    // This process's pool (perProcess: a forked child gets a new, empty one).
    static CurlHandles& instance() { return perProcess<CurlHandles>(); }

    CurlHandles()
    {
        idle_.reserve(idleLimit_);
        share_ = curl_share_init();
        if (share_) {
            curl_share_setopt(share_, CURLSHOPT_LOCKFUNC, &CurlHandles::lock_share);
            curl_share_setopt(share_, CURLSHOPT_UNLOCKFUNC, &CurlHandles::unlock_share);
            curl_share_setopt(share_, CURLSHOPT_USERDATA, this);
            curl_share_setopt(share_, CURLSHOPT_SHARE, CURL_LOCK_DATA_DNS);
            curl_share_setopt(share_, CURLSHOPT_SHARE, CURL_LOCK_DATA_SSL_SESSION);
        }
    }

    // The handle of `origin` idle for the shortest time, or a new one.
    CURL* acquire(const std::string& origin)
    {
        CURL* closing = nullptr;
        {
            std::lock_guard lock(mutex_);
            for (auto it = idle_.rbegin(); it != idle_.rend(); ++it)
                if (it->origin == origin) {
                    CURL* h = it->handle;
                    idle_.erase(std::next(it).base());
                    return h;
                }
            // Free descriptors before opening a connection to a new origin.
            closing = evictIfFull();
        }
        if (closing)
            curl_easy_cleanup(closing);
        CURL* h = curl_easy_init();
        if (!h)
            throw std::runtime_error("curl_easy_init failed");
        return h;
    }

    // Return `h`, whose requests went to `origin` (empty: not to be kept), for
    // a client with `keep` request slots.
    void release(CURL* h, std::string&& origin, std::size_t keep) noexcept
    {
        CURL* closing = h;
        if (!origin.empty()) {
            std::lock_guard lock(mutex_);
            if (idleLimit_ && count(origin) < keep) {
                closing = evictIfFull();  // other requests may have filled the pool
                idle_.push_back({h, std::move(origin)});  // never allocates: capacity reserved up front
            }
        }
        if (closing)
            curl_easy_cleanup(closing);
    }

    std::size_t idle() const
    {
        std::lock_guard lock(mutex_);
        return idle_.size();
    }

    // Idle handles of `origin` (a requestOrigin value).
    std::size_t idle(const std::string& origin) const
    {
        std::lock_guard lock(mutex_);
        return count(origin);
    }

    // DNS answers and TLS sessions shared by every handle in the process: many
    // requests in parallel to one host (range reads) otherwise each look the
    // host up and negotiate TLS from scratch whenever a handle is new. (Open
    // connections are not shared: libcurl does not support sharing them between
    // handles running at once on different threads.)
    CURLSH* share() const noexcept { return share_; }

private:
    static void lock_share(CURL*, curl_lock_data data, curl_lock_access, void* self) noexcept
    {
        static_cast<CurlHandles*>(self)->share_locks_[static_cast<std::size_t>(data) % kShareLocks].lock();
    }
    static void unlock_share(CURL*, curl_lock_data data, void* self) noexcept
    {
        static_cast<CurlHandles*>(self)->share_locks_[static_cast<std::size_t>(data) % kShareLocks].unlock();
    }
    static constexpr std::size_t kShareLocks = 16;
    CURLSH* share_ = nullptr;
    std::mutex share_locks_[kShareLocks];

    static std::size_t idleLimit() noexcept
    {
#ifndef _WIN32
        // Budget one connection and a wakeup socket pair per idle handle.
        // Leave at least half the soft limit for active requests and other files.
        struct rlimit limit{};
        if (::getrlimit(RLIMIT_NOFILE, &limit) == 0 && limit.rlim_cur != RLIM_INFINITY)
            return std::min<rlim_t>(kMaxIdle, limit.rlim_cur / 6);
#endif
        return kMaxIdle;
    }

    // Caller holds mutex_ and closes the evicted handle after unlocking.
    CURL* evictIfFull() noexcept
    {
        if (idle_.empty() || idle_.size() < idleLimit_)
            return nullptr;
        CURL* oldest = idle_.front().handle;
        idle_.erase(idle_.begin());
        return oldest;
    }

    const std::size_t idleLimit_ = idleLimit();
    struct Idle {
        CURL* handle;
        std::string origin;
    };
    // Idle handles of `origin`; mutex_ held.
    std::size_t count(const std::string& origin) const noexcept
    {
        return static_cast<std::size_t>(std::count_if(idle_.begin(), idle_.end(),
                                                      [&](const Idle& entry) { return entry.origin == origin; }));
    }
    mutable std::mutex mutex_;
    std::vector<Idle> idle_;  // oldest release first
};

class HttpClient {
public:
    explicit HttpClient(HttpOptions options) : options_(options)
    {
        initCurl();
        if (options_.connections < 1)
            options_.connections = 1;
        auth_ = std::make_shared<const Auth>(options_.auth);
        if (!auth_->kind.empty() && auth_->kind != "basic" && auth_->kind != "s3")
            throw std::invalid_argument("unknown auth kind '" + auth_->kind + "'");
    }

    // other keys for the requests from now on (http::Session::sign: a role's keys renewed before they expire)
    void set_auth(Auth auth)
    {
        auto next = std::make_shared<const Auth>(std::move(auth));
        std::lock_guard lock(mutex_);
        auth_ = std::move(next);
    }

    ~HttpClient() = default;

    HttpClient(const HttpClient&) = delete;
    HttpClient& operator=(const HttpClient&) = delete;

    // GET `url` into `body`. Returns false for 404 (not stored). Retries
    // connection errors, stalls, 429 and 5xx with exponential backoff; 401/403
    // throw HttpDenied and any other status throws.
    bool get(const std::string& url, std::vector<std::uint8_t>& body, std::size_t size_hint = 0)
    {
        return get_stream(url, [&] {
            body.clear();
            if (size_hint) body.reserve(size_hint);
        }, [&](const char* data, std::size_t n) {
            body.insert(body.end(), data, data + n);
        }).status == 200;
    }

    HttpResponse get_range(const std::string& url, std::vector<std::uint8_t>& body,
                           const std::string& range, std::size_t length, const std::string& etag = "")
    {
        std::vector<std::pair<std::string, std::string>> headers{{"Range", "bytes=" + range},
                                                               {"Accept-Encoding", "identity"}};
        if (!etag.empty() && etag.rfind("W/", 0) != 0) headers.emplace_back("If-Match", etag);
        auto response = get_stream(url, [&] { body.clear(); }, [&](const char* p, std::size_t n) {
            if (n > length - body.size()) throw std::runtime_error("HTTP range exceeds requested length");
            body.insert(body.end(), p, p+n);
        }, headers, 206);
        if (response.status != 404 && (response.status != 206 || body.size() != length))
            throw std::runtime_error("server did not return the requested HTTP byte range: " + url);
        return response;
    }

    // The same transport/auth/retry machinery as chunk reads, with a bounded
    // caller-owned sink. Exceptions from callbacks never cross the C ABI.
    HttpResponse get_stream(const std::string& url, std::function<void()> reset,
                            std::function<void(const char*, std::size_t)> write,
                            const std::vector<std::pair<std::string, std::string>>& extra = {}, long body_status = 200,
                            std::function<void(const HttpResponse&)> begin_body = {})
    {
        if (sftp::isSftpUrl(url))
            return get_sftp(url, reset, write, extra, body_status, begin_body);
        return perform("GET", url, reset, std::move(write), extra, body_status, std::move(begin_body), nullptr, 0);
    }

    // PUT `size` bytes to `url`, with the retries of a read: replacing an object is
    // idempotent. Throws unless the server accepted it.
    void put(const std::string& url, const void* data, std::size_t size)
    {
        const auto response = perform("PUT", url, [] {}, [](const char*, std::size_t) {}, {}, 200, {}, data, size);
        if (response.status / 100 != 2)
            throw std::runtime_error("PUT " + url + ": HTTP " + std::to_string(response.status));
    }

    // PUT one part of a multipart upload: its ETag, for completing the upload.
    std::string put_part(const std::string& url, const void* data, std::size_t size)
    {
        const auto response = perform("PUT", url, [] {}, [](const char*, std::size_t) {}, {}, 200, {}, data, size);
        if (response.status / 100 != 2 || response.etag.empty())
            throw std::runtime_error("PUT " + url + ": HTTP " + std::to_string(response.status));
        return response.etag;
    }

    // POST `size` bytes to `url`: the answer's body. Retried like a read, so only for requests safe to repeat.
    std::string post(const std::string& url, const void* data, std::size_t size)
    {
        std::string answer;
        const auto response = perform("POST", url, [&] { answer.clear(); }, [&](const char* p, std::size_t n) { answer.append(p, n); }, {}, 200, {}, data, size);
        if (response.status / 100 != 2)
            throw std::runtime_error("POST " + url + ": HTTP " + std::to_string(response.status));
        return answer;
    }

    // A request whose answer the caller interprets: the status and whole body of
    // any final response. Connection errors, stalls, 429 and 5xx are retried
    // like a read, so only for requests safe to repeat (idempotent, or carrying a
    // durable request id the server deduplicates).
    HttpResponse exchange(const char* method, const std::string& url, const void* data, std::size_t size,
                          const std::vector<std::pair<std::string, std::string>>& headers, std::string& answer)
    {
        return perform(method, url, [&] { answer.clear(); }, [&](const char* p, std::size_t n) { answer.append(p, n); },
                       headers, 200, {}, data, size, true);
    }

    // Whether `url` exists (HEAD): false for 404.
    bool head(const std::string& url)
    {
        return perform("HEAD", url, [] {}, [](const char*, std::size_t) {}, {}, 200, {}, nullptr, 0).status / 100 == 2;
    }

    // DELETE `url`. S3 answers the same whether or not the object was there.
    void remove(const std::string& url)
    {
        perform("DELETE", url, [] {}, [](const char*, std::size_t) {}, {}, 204, {}, nullptr, 0);
    }

private:
    HttpResponse perform(const char* method, const std::string& url, const std::function<void()>& reset,
                         std::function<void(const char*, std::size_t)> write,
                         const std::vector<std::pair<std::string, std::string>>& extra, long body_status,
                         std::function<void(const HttpResponse&)> begin_body, const void* upload, std::size_t upload_size,
                         bool any_status = false)
    {
        Lease lease(*this, requestOrigin(url));
        CURL* h = lease.handle;
        std::shared_ptr<const Auth> auth;
        { std::lock_guard lock(mutex_); auth = auth_; }
        float delay = 0.25f;
        std::string last_error;
        const bool get = std::strcmp(method, "GET") == 0, post = std::strcmp(method, "POST") == 0, put = std::strcmp(method, "PUT") == 0 || post;
        const bool upload_body = put || (any_status && upload_size > 0);
        const std::string payload = put && auth->kind == "s3" ? payload_hash(upload, upload_size) : sigv4_empty_payload();
        for (int attempt = 0; attempt <= options_.retries; ++attempt) {
            reset();
            Transfer transfer{write, body_status, begin_body};
            transfer.any_status = any_status;
            curl_easy_reset(h);
            if (CURLSH* shared = lease.pool.share()) curl_easy_setopt(h, CURLOPT_SHARE, shared);
            curl_easy_setopt(h, CURLOPT_URL, url.c_str());
            if (options_.bypass_proxy) curl_easy_setopt(h, CURLOPT_PROXY, "");
            curl_easy_setopt(h, CURLOPT_PATH_AS_IS, options_.path_as_is ? 1L : 0L);
            curl_easy_setopt(h, CURLOPT_NOSIGNAL, 1L);
            curl_easy_setopt(h, CURLOPT_FOLLOWLOCATION, get ? 1L : 0L);  // a redirected write is an error
            curl_easy_setopt(h, CURLOPT_USERAGENT, "vc_reader");
            curl_easy_setopt(h, CURLOPT_ACCEPT_ENCODING, "");
            curl_easy_setopt(h, CURLOPT_CONNECTTIMEOUT_MS, options_.connect_timeout_ms);
            curl_easy_setopt(h, CURLOPT_TIMEOUT_MS, options_.request_timeout_ms);
            curl_easy_setopt(h, CURLOPT_LOW_SPEED_LIMIT, 1L);
            curl_easy_setopt(h, CURLOPT_LOW_SPEED_TIME, options_.stall_timeout_s);
            curl_easy_setopt(h, CURLOPT_TCP_KEEPALIVE, 1L);
            curl_easy_setopt(h, CURLOPT_MAXCONNECTS, 1L);  // one connection per handle (see CurlHandles)
            configure_ca_trust(h);
            curl_easy_setopt(h, CURLOPT_WRITEFUNCTION, &HttpClient::receive);
            curl_easy_setopt(h, CURLOPT_WRITEDATA, &transfer);
            curl_easy_setopt(h, CURLOPT_HEADERFUNCTION, &HttpClient::header);
            curl_easy_setopt(h, CURLOPT_HEADERDATA, &transfer);
            Upload body{static_cast<const char*>(upload), upload_size};
            HeaderList headers;
            if (upload_body) {
                curl_easy_setopt(h, CURLOPT_UPLOAD, 1L);
                if (std::strcmp(method, "PUT") != 0) curl_easy_setopt(h, CURLOPT_CUSTOMREQUEST, method);
                curl_easy_setopt(h, CURLOPT_READFUNCTION, &HttpClient::send);
                curl_easy_setopt(h, CURLOPT_READDATA, &body);
                curl_easy_setopt(h, CURLOPT_INFILESIZE_LARGE, static_cast<curl_off_t>(upload_size));
                headers.append("Expect:");  // no extra round trip per chunk
            } else if (std::strcmp(method, "HEAD") == 0) {
                curl_easy_setopt(h, CURLOPT_NOBODY, 1L);
            } else if (!get) {
                curl_easy_setopt(h, CURLOPT_CUSTOMREQUEST, method);
            }
            if (auth->kind == "basic") {
                curl_easy_setopt(h, CURLOPT_HTTPAUTH, CURLAUTH_BASIC);
                curl_easy_setopt(h, CURLOPT_USERNAME, auth->user.c_str());
                curl_easy_setopt(h, CURLOPT_PASSWORD, auth->secret.c_str());
            }
            if (auth->kind == "s3") {
                const S3Key key{auth->user, auth->secret, auth->token, auth->region};
                for (const auto& [name, value] : sigv4_headers(method, url, key, amz_date(std::time(nullptr)), extra, payload))
                    headers.append(name + ": " + value);
            } else {
                for (const auto& [name, value] : extra) headers.append(name + ": " + value);
            }
            curl_easy_setopt(h, CURLOPT_HTTPHEADER, headers.list);
            const CURLcode rc = curl_easy_perform(h);
            // Before anything returns or throws: after a failed or aborted
            // attempt, or a redirect, the handle may hold a connection to
            // another origin, or none, so it is not kept for this one.
            long redirects = 0;
            if (rc != CURLE_OK || transfer.error || curl_easy_getinfo(h, CURLINFO_REDIRECT_COUNT, &redirects) != CURLE_OK ||
                redirects != 0)
                lease.origin.clear();
            if (transfer.error) std::rethrow_exception(transfer.error);
            if (rc == CURLE_OK) {
                long status = 0;
                curl_easy_getinfo(h, CURLINFO_RESPONSE_CODE, &status);
                transfer.response.status = status;
                if (any_status && status != 429 && status < 500)
                    return transfer.response;
                if (status == body_status || status == 304 || status == 404 || (!get && status / 100 == 2))
                    return transfer.response;
                if (status != 429 && status < 500) {
                    const std::string what = std::string(method) + " " + url + ": HTTP " + std::to_string(status) + ": " + transfer.snippet;
                    if (status == 401 || status == 403) throw HttpDenied(what);
                    throw std::runtime_error(what);
                }
                last_error = "HTTP " + std::to_string(status);
            } else last_error = curl_easy_strerror(rc);
            if (attempt < options_.retries) {
                std::this_thread::sleep_for(std::chrono::duration<float>(delay));
                delay = std::min(delay * 2, 8.0f);
            }
        }
        throw std::runtime_error(std::string(method) + " " + url + " failed after " + std::to_string(options_.retries + 1) +
                                 " attempts: " + last_error);
    }

    static std::string payload_hash(const void* data, std::size_t size)
    {
        Sha256 hash;
        hash.update(data, size);
        return to_hex(hash.finish());
    }

    // sftp:// and ssh:// objects through pooled OpenSSH sessions, answered like HTTP:
    // 200/206 with the body, 404 when absent, HttpDenied when not permitted. Range
    // and If-Match headers are honoured; the etag is the file's mtime and size.
    HttpResponse get_sftp(const std::string& url, const std::function<void()>& reset,
                          const std::function<void(const char*, std::size_t)>& write,
                          const std::vector<std::pair<std::string, std::string>>& extra, long body_status,
                          const std::function<void(const HttpResponse&)>& begin_body)
    {
        sftp::ByteRange range;
        bool ranged = false;
        std::string if_match;
        for (const auto& [name, value] : extra) {
            std::string lower = name;
            for (auto& c : lower) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
            if (lower == "range") {
                ranged = true;
                range = parse_byte_range(value);
            } else if (lower == "if-match") {
                if_match = value;
            }
        }
        sftp::Fetcher* fetcher;
        {
            std::lock_guard lock(mutex_);
            if (!sftp_) {
                sftp::FetchOptions options;
                options.session.connectTimeout =
                    std::chrono::seconds(std::max<long>(1, (options_.connect_timeout_ms + 999) / 1000));
                options.session.idleTimeout = std::chrono::milliseconds(std::max<long>(100, options_.stall_timeout_s * 1000));
                options.sessionsPerHost = static_cast<std::size_t>(std::clamp(options_.connections, 1, 8));
                options.retries = options_.retries;
                sftp_ = std::make_unique<sftp::Fetcher>(std::move(options));
            }
            fetcher = sftp_.get();
        }
        HttpResponse response;
        std::optional<sftp::Attributes> found;
        try {
            found = fetcher->read(url, range, [&] { reset(); response = {}; }, [&](const sftp::Attributes& a, uint64_t first, uint64_t count) {
                if (ranged && !range.suffix && count == 0 && range.length.value_or(1) != 0)
                    throw std::runtime_error("sftp range starts past the end of " + url);
                response.status = ranged ? 206 : 200;
                response.etag = "\"" + std::to_string(a.modified.value_or(0)) + "-" + std::to_string(*a.size) + "\"";
                response.etag_names_bytes = false;
                if (!if_match.empty() && if_match != response.etag)
                    throw std::runtime_error("sftp object changed between reads: " + url);
                if (ranged)
                    response.content_range = "bytes " + std::to_string(first) + "-" +
                                             std::to_string(first + count - 1) + "/" + std::to_string(*a.size);
                response.content_length = count;
                if (response.status != body_status)
                    throw std::runtime_error("unexpected sftp response for " + url);
                if (begin_body) begin_body(response);
            }, [&](std::span<const std::byte> data) {
                write(reinterpret_cast<const char*>(data.data()), data.size());
                response.bytes += data.size();
            });
        } catch (const sftp::StatusError& e) {
            if (e.status == sftp::PermissionDenied) throw HttpDenied("GET " + url + ": " + e.what());
            throw std::runtime_error("GET " + url + ": " + e.what());
        }
        if (!found) {
            response = {};
            response.status = 404;
        }
        return response;
    }

    static sftp::ByteRange parse_byte_range(const std::string& value)
    {
        unsigned long long first = 0, last = 0;
        sftp::ByteRange range;
        if (std::sscanf(value.c_str(), "bytes=-%llu", &last) == 1) {
            range.suffix = true;
            range.length = last;
        } else if (std::sscanf(value.c_str(), "bytes=%llu-%llu", &first, &last) == 2 && last >= first) {
            range.offset = first;
            range.length = last - first + 1;
        } else {
            throw std::invalid_argument("unsupported byte range for sftp: " + value);
        }
        return range;
    }

    struct HeaderList {
        curl_slist* list = nullptr;
        void append(const std::string& line)
        {
            curl_slist* next = curl_slist_append(list, line.c_str());
            if (!next)
                throw std::runtime_error("curl_slist_append failed");
            list = next;
        }
        ~HeaderList() { curl_slist_free_all(list); }
    };

    // One of this client's `connections` request slots, and a handle of
    // `origin` from the process-wide pool for its duration. A cleared `origin`
    // closes the handle at the end instead of keeping it; once cleared it stays
    // so for the lease's later attempts.
    struct Lease {
        HttpClient& client;
        CurlHandles& pool = CurlHandles::instance();
        CURL* handle = nullptr;
        std::string origin;
        Lease(HttpClient& c, std::string requested) : client(c), origin(std::move(requested))
        {
            {
                std::unique_lock lock(client.mutex_);
                client.cv_.wait(lock, [&] { return client.active_ < client.options_.connections; });
                ++client.active_;
            }
            try {
                handle = pool.acquire(origin);
            } catch (...) {
                free_slot();
                throw;
            }
        }
        ~Lease()
        {
            pool.release(handle, std::move(origin), static_cast<std::size_t>(client.options_.connections));
            free_slot();
        }
        Lease(const Lease&) = delete;
        Lease& operator=(const Lease&) = delete;

    private:
        void free_slot() noexcept
        {
            {
                std::lock_guard lock(client.mutex_);
                --client.active_;
            }
            client.cv_.notify_one();
        }
    };

    struct Transfer {
        std::function<void(const char*, std::size_t)>& sink;
        long body_status;
        std::function<void(const HttpResponse&)>& begin_body;
        HttpResponse response;
        std::string snippet;
        std::exception_ptr error;
        bool any_status = false;  // deliver every status's body to the sink
    };

    struct Upload {
        const char* data;
        std::size_t left;
    };

    static std::size_t send(char* out, std::size_t size, std::size_t count, void* user) noexcept
    {
        auto& upload = *static_cast<Upload*>(user);
        const auto n = std::min(size * count, upload.left);
        std::memcpy(out, upload.data, n);
        upload.data += n;
        upload.left -= n;
        return n;
    }

    static std::size_t receive(char* data, std::size_t size, std::size_t count, void* user) noexcept
    {
        auto& t = *static_cast<Transfer*>(user);
        const auto n = size * count;
        try {
            if (t.body_status == 206 && t.response.status == 200)
                throw std::runtime_error("server ignored HTTP Range; refusing a whole-shard download");
            if (t.response.status == t.body_status || (t.any_status && t.response.status != 429 && t.response.status < 500)) {
                if (!t.response.bytes && t.begin_body) t.begin_body(t.response);
                t.sink(data, n);
                t.response.bytes += n;
            } else if (t.snippet.size() < 300) t.snippet.append(data, std::min(n, 300-t.snippet.size()));
            return n;
        } catch (...) { t.error = std::current_exception(); return 0; }
    }

    static std::size_t header(char* data, std::size_t size, std::size_t count, void* user) noexcept
    {
        auto& t = *static_cast<Transfer*>(user);
        const auto n = size * count;
        try {
            std::string line(data, n);
            if (line.rfind("HTTP/", 0) == 0) {
                t.response = {};
                t.snippet.clear();
                std::sscanf(line.c_str(), "%*s %ld", &t.response.status);
            } else if (auto colon = line.find(':'); colon != std::string::npos) {
                std::string name = line.substr(0, colon), value = line.substr(colon+1);
                for (auto& c : name) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
                auto begin = value.find_first_not_of(" \t\r\n"), end = value.find_last_not_of(" \t\r\n");
                value = begin == std::string::npos ? "" : value.substr(begin, end-begin+1);
                if (name == "etag") t.response.etag = value;
                if (name == "last-modified") t.response.modified = value;
                if (name == "content-range") t.response.content_range = value;
                if (name == "content-length") t.response.content_length = std::stoull(value);
                if (name == "content-encoding") t.response.content_encoding = value;
                if (name == "content-type") t.response.content_type = value;
            }
            return n;
        } catch (...) { t.error = std::current_exception(); return 0; }
    }

    HttpOptions options_;
    int active_ = 0;  // requests in flight; guarded by mutex_
    std::shared_ptr<const Auth> auth_;  // guarded by mutex_
    std::unique_ptr<sftp::Fetcher> sftp_;  // created on the first sftp:// request; guarded by mutex_
    std::mutex mutex_;
    std::condition_variable cv_;
};

// The client of this process for requests with these options. Every request
// goes through one of these: readers with the same credentials and limits
// share one client, and with it its `connections` request slots. (Open
// connections, TLS sessions and DNS answers are process-wide below that.)
// A forked child gets clients of its own (perProcess): an inherited client's
// request slots may be held by requests only the parent's threads finish.
inline std::shared_ptr<HttpClient> httpClient(const HttpOptions& options = {})
{
    struct Clients {
        std::mutex mutex;
        std::map<std::string, std::shared_ptr<HttpClient>> byOptions;
    };
    auto& clients = perProcess<Clients>();
    const auto& a = options.auth;
    std::string key;
    for (const auto* text : {&a.kind, &a.user, &a.secret, &a.token, &a.region})
        key += *text + '\0';
    for (const long number : {long(options.connections), options.connect_timeout_ms, options.stall_timeout_s,
                              long(options.retries), options.request_timeout_ms, long(options.path_as_is),
                              long(options.bypass_proxy)})
        key += std::to_string(number) + '\0';
    std::lock_guard lock(clients.mutex);
    auto& client = clients.byOptions[key];
    if (!client)
        client = std::make_shared<HttpClient>(options);
    return client;
}

}  // namespace vcr
