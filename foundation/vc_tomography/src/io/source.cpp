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
#include <thread>

#include "io/paths.hpp"
#include "io/text_file.hpp"
#include "vc_reader/http.hpp"
#include "vc_reader/s3_listing.hpp"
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
    return location.rfind("https://", 0) == 0 || location.rfind("http://", 0) == 0 || location.rfind("s3://", 0) == 0 || location.rfind("s3+", 0) == 0;
}

std::string absolute(const std::string& given) {
    if (!remote(given)) return abspath(given);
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
    each(pieces, 16, [&](std::size_t i) {
        const std::int64_t at = static_cast<std::int64_t>(i) * kPiece;
        const std::string body = get_range(location, at, static_cast<std::size_t>(std::min(kPiece, n - at)));
        std::memcpy(out.data() + at, body.data(), body.size());
    });
    return out;
}

void read(const std::vector<Range>& ranges) {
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
