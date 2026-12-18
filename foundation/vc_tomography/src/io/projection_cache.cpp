#include "io/projection_cache.hpp"

#include <fcntl.h>
#include <sqlite3.h>
#include <sys/file.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <bit>
#include <charconv>
#include <filesystem>
#include <fstream>
#include <limits>
#include <mutex>
#include <set>
#include <string_view>

#include "io/paths.hpp"
#include "io/range_file.hpp"
#include "vc_reader/s3_listing.hpp"
#include "vc_tomography/common.hpp"

namespace vc_tomography {
namespace {
namespace fs = std::filesystem;
using Int = std::int64_t;
using Bytes = std::span<const char>;
using Frames = std::span<const Int>;
using Rows = std::span<const std::int32_t>;
constexpr Int kBlock = Int{8} << 20;

void check(sqlite3* db, int status) {
    if (status != SQLITE_OK) throw IoError("projection cache: " + std::string(sqlite3_errmsg(db)));
}

void sql(sqlite3* db, const char* text) { check(db, sqlite3_exec(db, text, nullptr, nullptr, nullptr)); }

struct Statement {
    sqlite3* db;
    sqlite3_stmt* s = nullptr;
    Statement(sqlite3* db, const char* query) : db(db) { check(db, sqlite3_prepare_v2(db, query, -1, &s, nullptr)); }
    Statement(const Statement&) = delete;
    ~Statement() { sqlite3_finalize(s); }
    void set(int i, Int value) { check(db, sqlite3_bind_int64(s, i, value)); }
    void set(int i, const std::string& value) {
        check(db, sqlite3_bind_text64(s, i, value.data(), value.size(), SQLITE_TRANSIENT, SQLITE_UTF8));
    }
    void set(int i, Bytes data) { check(db, sqlite3_bind_blob64(s, i, data.data(), data.size(), SQLITE_STATIC)); }
    template<class... Args> void bind(const Args&... args) {
        check(db, sqlite3_reset(s));
        int i = 0;
        (set(++i, args), ...);
    }
    bool next() {
        const int status = sqlite3_step(s);
        if (status == SQLITE_ROW) return true;
        if (status != SQLITE_DONE) check(db, status);
        return false;
    }
    template<class... Args> void run(const Args&... args) { bind(args...); next(); }
    Int number(int i = 0) const { return sqlite3_column_int64(s, i); }
    std::string text(int i) const {
        const auto* p = reinterpret_cast<const char*>(sqlite3_column_text(s, i));
        return p ? std::string(p, sqlite3_column_bytes(s, i)) : std::string();
    }
};

struct Transaction {
    sqlite3* db;
    explicit Transaction(sqlite3* db, bool read_only = false) : db(db) { sql(db, read_only ? "BEGIN" : "BEGIN IMMEDIATE"); }
    Transaction(const Transaction&) = delete;
    ~Transaction() { if (db) sqlite3_exec(db, "ROLLBACK", nullptr, nullptr, nullptr); }
    void commit() { sql(db, "COMMIT"); db = nullptr; }
};

struct File {
    int fd;
    explicit File(int fd) : fd(fd) {}
    File(const File&) = delete;
    ~File() { if (fd >= 0) ::close(fd); }
};

// Hold a striped, process-shared lock during a cold fetch, never a database
// transaction. Unrelated readers can proceed while a network request waits.
struct FillLock : File {
    FillLock(const std::string& root, Int object)
        : File(::open(io::join(root, "fill-" + std::to_string(object % 256) + ".lock").c_str(),
                      O_RDWR | O_CREAT | O_CLOEXEC | O_NOFOLLOW, 0600)) {
        if (fd < 0) throw IoError("projection cache: cannot open fill lock");
        while (::flock(fd, LOCK_EX) != 0)
            if (errno != EINTR) throw IoError("projection cache: cannot lock a fill");
    }
};

Int modified(const struct stat& st) {
#ifdef __APPLE__
    const auto& t = st.st_mtimespec;
#else
    const auto& t = st.st_mtim;
#endif
    return static_cast<Int>(t.tv_sec) * 1000000000 + t.tv_nsec;
}

std::string stamp(const struct stat& st) {
    return std::to_string(st.st_dev) + ":" + std::to_string(st.st_ino) + ":" +
           std::to_string(st.st_size) + ":" + std::to_string(modified(st));
}

struct External : File {
    std::string path;
    struct stat st {};
    explicit External(const std::string& p) : File(::open(p.c_str(), O_RDONLY | O_CLOEXEC | O_NOFOLLOW)), path(p) {
        if (fd < 0 || ::fstat(fd, &st) != 0 || !S_ISREG(st.st_mode))
            throw IoError("projection cache: missing or invalid backing file " + path);
    }
    void verify(const std::string& expected) const {
        struct stat now {};
        if (::fstat(fd, &now) != 0 || stamp(now) != expected)
            throw IoError("projection cache: backing file changed, re-index the source: " + path);
    }
};

struct Span {
    Int lo, hi, file, pos, id;
};

struct Interval {
    Int lo, hi;
};

// Disjoint intervals sorted by start. Read just the predecessor and following
// starts before the end, even for a terabyte mirror with hundreds of thousands of spans.
struct Lookup : Statement {
    explicit Lookup(sqlite3* db) : Statement(db,
        "SELECT lo,hi,file,pos,id FROM spans WHERE object=?1 AND frame=?2 AND lo>=COALESCE("
        " (SELECT max(lo) FROM spans WHERE object=?1 AND frame=?2 AND lo<=?3),?3) AND lo<?4 AND hi>?3 ORDER BY lo") {}
    template<class Hit, class Miss>
    void visit(Int object, Int frame, Int lo, Int hi, Hit&& hit, Miss&& miss) {
        bind(object, frame, lo, hi);
        Int at = lo;
        while (next()) {
            Span span{number(0), number(1), number(2), number(3), number(4)};
            const Int a = std::max(lo, span.lo), b = std::min(hi, span.hi);
            if (b <= a || a < at) throw IoError("projection cache: invalid interval index");
            if (a > at) miss(at, a);
            hit(a, b, span);
            at = b;
        }
        if (at < hi) miss(at, hi);
    }
};

Int named_id(sqlite3* db, const std::string& name, bool create) {
    Statement lookup(db, "SELECT id FROM objects WHERE name=?");
    lookup.bind(name);
    if (lookup.next()) return lookup.number();
    if (!create) return 0;
    Statement(db, "INSERT OR IGNORE INTO objects(name) VALUES(?)").run(name);
    lookup.bind(name);
    if (!lookup.next()) throw IoError("projection cache: cannot resolve object");
    return lookup.number();
}

Int file_id(sqlite3* db, const External& f) {
    Statement(db, "INSERT OR IGNORE INTO files(path,stamp) VALUES(?,?)").run(f.path, stamp(f.st));
    Statement q(db, "SELECT id FROM files WHERE path=? AND stamp=?");
    q.bind(f.path, stamp(f.st));
    if (!q.next()) throw IoError("projection cache: cannot index " + f.path);
    return q.number();
}

// All references are to immutable files. Pin each open inode for one batch,
// validate it before reading and check again before returning to the caller.
struct Inputs {
    struct Source { std::unique_ptr<External> file; std::string version; };
    std::map<Int, Source> sources;
    External& get(sqlite3* db, Int file) {
        auto& src = sources[file];
        if (!src.file) {
            Statement q(db, "SELECT path,stamp FROM files WHERE id=?");
            q.bind(file);
            if (!q.next()) throw IoError("projection cache: unknown backing file");
            src.file = std::make_unique<External>(q.text(0));
            src.version = q.text(1);
            src.file->verify(src.version);
        }
        return *src.file;
    }
    void verify() const {
        for (const auto& [_, src] : sources) src.file->verify(src.version);
    }
    void read(sqlite3* db, const Span& s, Int start, Int n, char* out) {
        if (s.file) {
            const auto& f = get(db, s.file);
            io::pread_all(f.fd, out, n, s.pos + (start - s.lo), f.path);
        } else {
            sqlite3_blob* blob = nullptr;
            check(db, sqlite3_blob_open(db, "main", "spans", "data", s.id, 0, &blob));
            const auto status = sqlite3_blob_read(blob, out, static_cast<int>(n), static_cast<int>(start - s.lo));
            sqlite3_blob_close(blob);
            check(db, status);
        }
    }
};

Int occupied(sqlite3* db) {
    Statement q(db, "SELECT bytes FROM usage");
    if (!q.next()) throw IoError("projection cache: missing size counter");
    return q.number();
}

constexpr const char* kRows = std::endian::native == std::endian::little ? "f32le:" : "f32be:";

std::string row_name(const std::string& key, int columns) {
    if (key.empty()) throw Error("projection cache: a detector and processing key is required");
    return kRows + std::to_string(columns) + ":" + key;
}

Int row_bytes(Frames frames, Rows rows, int height, int columns) {
    if (frames.size() != rows.size() || height <= 0 || columns <= 0)
        throw Error("projection cache: invalid row dimensions or frame count");
    constexpr Int limit = std::numeric_limits<Int>::max();
    const Int stride = Int{4} * columns;
    if (height > limit / stride || frames.size() > static_cast<std::size_t>(limit / stride / height))
        throw Error("projection cache: row batch too large");
    for (std::size_t i = 0; i < frames.size(); ++i)
        if (frames[i] < 0 || rows[i] < 0 || rows[i] > limit / stride - height)
            throw Error("projection cache: invalid frame or starting detector row");
    return stride * height;
}
}  // namespace

struct ProjectionCache::Impl {
    std::string root;
    bool offline, read_only = false;
    std::uint64_t limit, floor;
    std::unique_ptr<sqlite3, decltype(&sqlite3_close)> db{nullptr, sqlite3_close};
    std::mutex mutex;
    std::unique_ptr<Lookup> coverage;
    std::atomic<std::uint64_t> hits{0}, fetched{0}, written{0}, bypassed{0};

    Impl(const std::string& directory, bool offline, std::uint64_t limit, std::uint64_t floor)
        : root(io::abspath(directory)), offline(offline), limit(limit), floor(floor) {
        if (directory.empty()) throw Error("projection cache: directory is required");
        if (fs::create_directories(root)) fs::permissions(root, fs::perms::owner_all);
        const auto path = io::join(root, "projections-v1.sqlite3");
        read_only = offline && fs::exists(path) && (::access(root.c_str(), W_OK) || ::access(path.c_str(), W_OK));
        const int flags = read_only ? SQLITE_OPEN_READONLY : SQLITE_OPEN_READWRITE | SQLITE_OPEN_CREATE;
        sqlite3* handle = nullptr;
        const int status = sqlite3_open_v2(path.c_str(), &handle, flags, nullptr);
        db.reset(handle);
        check(handle, status);
        check(handle, sqlite3_busy_timeout(handle, 60000));
        if (!read_only) initialize(handle);
        coverage = std::make_unique<Lookup>(handle);
    }

    void initialize(sqlite3* handle) {
        // Serialize the initial switch to WAL when multiple workers start together.
        FillLock setup(root, -1);
        sql(handle, "PRAGMA journal_mode=WAL; PRAGMA synchronous=NORMAL; PRAGMA journal_size_limit=16777216;");
        // Keep the WAL and shared memory handles available for subsequent read-only
        // processes. They still take normal SQLite locks and see committed updates.
        int persist = 1;
        check(handle, sqlite3_file_control(handle, "main", SQLITE_FCNTL_PERSIST_WAL, &persist));
        Transaction tx(handle);
        sql(handle, R"(
            CREATE TABLE IF NOT EXISTS objects(id INTEGER PRIMARY KEY, name TEXT UNIQUE NOT NULL);
            CREATE TABLE IF NOT EXISTS files(id INTEGER PRIMARY KEY, path TEXT NOT NULL, stamp TEXT NOT NULL, UNIQUE(path,stamp));
            CREATE TABLE IF NOT EXISTS mounts(url TEXT PRIMARY KEY) WITHOUT ROWID;
            CREATE TABLE IF NOT EXISTS entries(parent TEXT, name TEXT, size INTEGER, version TEXT, tag INTEGER,
                mirror INTEGER, PRIMARY KEY(parent,name)) WITHOUT ROWID;
            CREATE INDEX IF NOT EXISTS local_url ON entries(mirror) WHERE mirror>0;
            CREATE TABLE IF NOT EXISTS spans(
                id INTEGER PRIMARY KEY, object INTEGER NOT NULL, frame INTEGER NOT NULL, lo INTEGER NOT NULL,
                hi INTEGER NOT NULL, file INTEGER NOT NULL, pos INTEGER NOT NULL, data BLOB,
                UNIQUE(object,frame,lo), CHECK(hi>lo AND lo>=0 AND pos>=0),
                CHECK((file>0 AND data IS NULL) OR (file=0 AND data IS NOT NULL AND length(data)=hi-lo)));
            CREATE TABLE IF NOT EXISTS usage(id INTEGER PRIMARY KEY CHECK(id=1),bytes INTEGER NOT NULL);
            INSERT OR IGNORE INTO usage VALUES(1,0);
        )");
        tx.commit();
    }

    // Called inside the writer transaction. SQLite serializes this check and
    // publication across processes. External references consume no payload budget.
    std::uint64_t remaining() const {
        const auto used = static_cast<std::uint64_t>(occupied(db.get()));
        if (used >= limit) return 0;
        const auto free = fs::space(root).available;
        // A transaction and its eventual checkpoint can both occupy disk space.
        return free <= floor ? 0 : std::min<std::uint64_t>(limit - used, (free - floor) / 2);
    }
    void account(Int bytes) {
        if (bytes) Statement(db.get(), "UPDATE usage SET bytes=bytes+?").run(bytes);
    }

    bool put(const std::string&, Frames, Rows, int, int, const char*, const External*, Int);
    std::vector<std::uint8_t> get(const std::string&, Frames, Rows, int, int, char*, bool allow_missing = false);
};

ProjectionCache::ProjectionCache(const std::string& dir, bool offline, std::uint64_t limit, std::uint64_t floor)
    : impl_(std::make_unique<Impl>(dir, offline, limit, floor)) {}
ProjectionCache::~ProjectionCache() = default;
const std::string& ProjectionCache::directory() const { return impl_->root; }
bool ProjectionCache::offline() const { return impl_->offline; }
bool ProjectionCache::read_only() const { return impl_->read_only; }

ProjectionCacheStats ProjectionCache::stats() const {
    auto& c = *impl_;
    std::lock_guard lock(c.mutex);
    // An extended mirror gets a new immutable file identity. Count its coverage
    // only while a mounted URL references that revision. URL aliases count once.
    Statement q(c.db.get(), "SELECT count(DISTINCT file),sum(hi-lo) FROM spans WHERE file>0 AND "
                            "(object>0 OR file IN (SELECT mirror FROM entries WHERE mirror>0))");
    q.next();
    return {static_cast<std::uint64_t>(occupied(c.db.get())), static_cast<std::uint64_t>(q.number(1)),
            static_cast<std::uint64_t>(q.number()), c.hits, c.fetched, c.written, c.bypassed};
}

std::vector<std::pair<std::string, int>> ProjectionCache::row_keys() const {
    auto& c = *impl_;
    std::lock_guard lock(c.mutex);
    Statement q(c.db.get(), "SELECT name FROM objects WHERE name GLOB ? ORDER BY name");
    q.bind(std::string(kRows) + "*");
    std::vector<std::pair<std::string, int>> keys;
    while (q.next()) {
        const auto name = q.text(0);
        int cols = 0;
        const auto end = name.data() + name.size();
        const auto parsed = std::from_chars(name.data() + std::char_traits<char>::length(kRows), end, cols);
        if (parsed.ec != std::errc() || parsed.ptr == end || *parsed.ptr != ':' || cols <= 0)
            throw IoError("projection cache: invalid stored row key");
        keys.emplace_back(std::string(parsed.ptr + 1, end), cols);
    }
    return keys;
}

namespace {
// Bound each blob for large batches. A span can split inside a row, since
// interval coordinates are byte offsets and all public reads require complete rows.
struct Writer {
    Statement store, reference;
    explicit Writer(sqlite3* db)
        : store(db, "INSERT INTO spans(object,frame,lo,hi,file,pos,data) VALUES(?,?,?,?,0,0,?)"),
          reference(db, "INSERT INTO spans(object,frame,lo,hi,file,pos) VALUES(?,?,?,?,?,?)") {}
    void append(Int object, Int frame, Int lo, Int hi, const char* in) {
        while (lo < hi) {
            const Int n = std::min(hi - lo, kBlock);
            store.run(object, frame, lo, lo + n, Bytes(in, n));
            in += n;
            lo += n;
        }
    }
};
}  // namespace

bool ProjectionCache::Impl::put(const std::string& key, Frames frames, Rows rows, int height, int cols,
                                const char* data, const External* file, Int offset) {
    const Int bytes = row_bytes(frames, rows, height, cols);
    if (file && (offset < 0 || offset > file->st.st_size ||
                 file->st.st_size - offset != bytes * static_cast<Int>(frames.size())))
        throw Error("projection cache: backing file does not match the row array");
    std::lock_guard lock(mutex);
    sqlite3* conn = db.get();
    Transaction tx(conn, read_only);
    const Int object = named_id(conn, row_name(key, cols), !read_only);
    const Int id = file ? file_id(conn, *file) : 0;
    Lookup lookup(conn);
    Writer writer(conn);
    Inputs sources;
    std::vector<char> old, incoming;
    std::vector<Interval> gaps;
    Int added = 0;
    const auto available = file || read_only ? 0 : remaining();
    for (std::size_t i = 0; i < frames.size(); ++i) {
        const Int base = static_cast<Int>(i) * bytes, lo = Int{4} * cols * rows[i];
        gaps.clear();
        lookup.visit(object, frames[i], lo, lo + bytes, [&](Int a, Int b, const Span& span) {
            if (file && id == span.file && offset + base + (a - lo) == span.pos + (a - span.lo)) return;
            while (a < b) {
                const auto n = static_cast<std::size_t>(std::min(b - a, kBlock));
                old.resize(n);
                sources.read(conn, span, a, n, old.data());
                const Int first = base + (a - lo);
                if (file) {
                    incoming.resize(n);
                    io::pread_all(file->fd, incoming.data(), n, offset + first, file->path);
                }
                if (std::memcmp(file ? incoming.data() : data + first, old.data(), n) != 0)
                    throw Error("projection cache: conflicting values for " + key + ", frame " + std::to_string(frames[i]) +
                                ", starting at row " + std::to_string(a / (4LL * cols)) + ". Check the processing key.");
                a += static_cast<Int>(n);
            }
        }, [&](Int a, Int b) { gaps.push_back({a, b}); });
        for (const auto& gap : gaps) {
            const Int first = base + (gap.lo - lo);
            if (file) {
                writer.reference.run(object, frames[i], gap.lo, gap.hi, id, offset + first);
            } else {
                added += gap.hi - gap.lo;
                if (static_cast<std::uint64_t>(added) <= available)
                    writer.append(object, frames[i], gap.lo, gap.hi, data + first);
            }
        }
    }
    sources.verify();
    if (file) file->verify(stamp(file->st));
    if (static_cast<std::uint64_t>(added) > available) {
        bypassed += added;
        return false;
    }
    account(added);
    tx.commit();
    written += added;
    return true;
}

std::vector<std::uint8_t> ProjectionCache::Impl::get(const std::string& key, Frames frames, Rows rows,
                                                    int height, int cols, char* out, bool allow_missing) {
    const Int bytes = row_bytes(frames, rows, height, cols);
    std::lock_guard lock(mutex);
    sqlite3* conn = db.get();
    const auto object = named_id(conn, row_name(key, cols), false);
    Lookup lookup(conn);
    Inputs sources;
    std::vector<std::uint8_t> result(frames.size(), 1);
    for (std::size_t i = 0; i < frames.size(); ++i) {
        const Int lo = Int{4} * cols * rows[i];
        lookup.visit(object, frames[i], lo, lo + bytes, [&](Int a, Int b, const Span& span) {
            if (out) sources.read(conn, span, a, b - a, out + i * bytes + (a - lo));
            else if (span.file) sources.get(conn, span.file);
        }, [&](Int a, Int) {
            result[i] = 0;
            if (out && !allow_missing)
                throw IoError("projection cache miss for " + key + ", frame " + std::to_string(frames[i]) +
                              ", row " + std::to_string(a / (4LL * cols)));
        });
    }
    sources.verify();
    if (out) hits += std::count(result.begin(), result.end(), 1) * bytes;
    return result;
}

void ProjectionCache::index_rows(const std::string& key, Frames frames, Rows rows, int height, int cols,
                                 const std::string& file, Int offset) {
    if (read_only()) throw IoError("projection cache: read-only index");
    External input(fs::canonical(file).string());
    impl_->put(key, frames, rows, height, cols, nullptr, &input, offset);
}

bool ProjectionCache::store_rows(const std::string& key, Frames frames, Rows rows, int height, int cols,
                                 std::span<const float> values) {
    if (static_cast<std::size_t>(row_bytes(frames, rows, height, cols)) * frames.size() != values.size_bytes())
        throw Error("projection cache: input does not match row dimensions");
    return impl_->put(key, frames, rows, height, cols, reinterpret_cast<const char*>(values.data()), nullptr, 0);
}

std::vector<std::uint8_t> ProjectionCache::contains_rows(const std::string& key, Frames frames, Rows rows, int height, int cols) const {
    return impl_->get(key, frames, rows, height, cols, nullptr);
}

void ProjectionCache::read_rows(const std::string& key, Frames frames, Rows rows, int height, int cols, std::span<float> out) const {
    if (static_cast<std::size_t>(row_bytes(frames, rows, height, cols)) * frames.size() != out.size_bytes())
        throw Error("projection cache: output does not match row dimensions");
    impl_->get(key, frames, rows, height, cols, reinterpret_cast<char*>(out.data()));
}

void ProjectionCache::get_or_compute_rows(const std::string& key, Frames frames, Rows rows, int height, int cols,
                                         std::span<float> out, const ComputeRows& compute) {
    const auto stride = static_cast<std::size_t>(row_bytes(frames, rows, height, cols)) / sizeof(float);
    if (out.size() != stride * frames.size()) throw Error("projection cache: output does not match row dimensions");
    const auto ready = impl_->get(key, frames, rows, height, cols, reinterpret_cast<char*>(out.data()), true);
    const auto missing = static_cast<std::size_t>(std::count(ready.begin(), ready.end(), 0));
    if (!missing) return;
    if (!compute) throw Error("projection cache: missing row computation");
    if (missing == frames.size()) {
        compute(frames, rows, out);
        store_rows(key, frames, rows, height, cols, out);
        return;
    }
    std::vector<Int> f;
    std::vector<std::int32_t> r;
    for (std::size_t i = 0; i < frames.size(); ++i)
        if (!ready[i]) f.push_back(frames[i]), r.push_back(rows[i]);
    std::vector<float> values(missing * stride);
    compute(f, r, values);
    store_rows(key, f, r, height, cols, values);
    for (std::size_t i = 0, j = 0; i < frames.size(); ++i)
        if (!ready[i]) std::memcpy(out.data() + i * stride, values.data() + (j++) * stride, stride * sizeof(float));
}

namespace {
Int parse_integer(std::string_view token) {
    Int v = 0;
    const auto parsed = std::from_chars(token.data(), token.data() + token.size(), v);
    if (parsed.ec != std::errc() || parsed.ptr != token.data() + token.size() || v < 0)
        throw Error("projection cache: invalid byte offset in _ranges.log");
    return v;
}

using Mirror = std::map<std::string, std::vector<Interval>>;

Mirror load_ranges(const fs::path& root, const std::string& prefix) {
    std::ifstream log(root / "_ranges.log");
    if (!log) throw IoError("projection cache: cannot open " + (root / "_ranges.log").string());
    Mirror files;
    std::string line;
    while (std::getline(log, line)) {
        if (log.eof()) throw Error("projection cache: incomplete record in _ranges.log");
        const auto i = line.find('\t'), j = line.find('\t', i + 1);
        if (i == std::string::npos || j == std::string::npos || !line.starts_with(prefix) || i <= prefix.size())
            throw Error("projection cache: invalid key or prefix in _ranges.log");
        const std::string_view text(line);
        const Int lo = parse_integer(text.substr(i + 1, j - i - 1)), hi = parse_integer(text.substr(j + 1));
        if (hi <= lo) throw Error("projection cache: invalid range in _ranges.log");
        files[line.substr(prefix.size(), i - prefix.size())].push_back({lo, hi});
    }
    if (!log.eof() || files.empty()) throw Error("projection cache: incomplete or empty _ranges.log");
    for (auto& [name, spans] : files) {
        if (name.starts_with('/') || name == "." || name == ".." || name.starts_with("../") ||
            name.find_first_of("?#\\") != std::string::npos || name.find('\0') != std::string::npos || io::normpath(name) != name)
            throw Error("projection cache: invalid relative mirror path");
        std::sort(spans.begin(), spans.end(), [](auto x, auto y) { return x.lo < y.lo; });
        std::size_t n = 0;
        for (auto span : spans) {
            if (n && spans[n - 1].hi >= span.lo) spans[n - 1].hi = std::max(span.hi, spans[n - 1].hi);
            else spans[n++] = span;
        }
        spans.resize(n);
    }
    return files;
}

constexpr auto kSetEntry = "INSERT OR REPLACE INTO entries(parent,name,size,version,tag,mirror) VALUES(?,?,?,?,?,?)";
}  // namespace

std::size_t ProjectionCache::index_mirror(const std::string& url_prefix, const std::string& directory) {
    if (read_only()) throw IoError("projection cache: read-only index");
    const auto url = io::source::absolute(url_prefix);
    const auto parts = vcr::s3::splitPrefixUrl(url);
    if (!parts || !url.starts_with("http")) throw Error("projection cache: expected an HTTP or S3 mirror prefix");
    const auto root = fs::canonical(directory);
    const auto index = load_ranges(root, parts->key);
    auto& c = *impl_;
    std::lock_guard lock(c.mutex);
    auto* db = c.db.get();
    Transaction tx(db);
    Statement(db, "INSERT OR IGNORE INTO mounts(url) VALUES(?)").run(url);
    Writer insert(db);
    Statement entry(db, kSetEntry);
    Statement known(db, "SELECT mirror FROM entries WHERE parent=? AND name=?");
    Statement seen(db, "SELECT lo,hi FROM spans WHERE object=? AND frame=0 ORDER BY lo");
    std::set<std::string> dirs;
    for (const auto& [relative, spans] : index) {
        const auto path = root / relative;
        if (fs::canonical(path) != path) throw Error("projection cache: symbolic link inside mirror: " + path.string());
        External file(path.string());
        if (spans.back().hi > file.st.st_size) throw Error("projection cache: range past end of " + file.path);
        const auto full = io::join(url, relative);
        const auto parent = io::dirname(full), name = io::basename(full);
        const auto id = file_id(db, file);
        known.bind(parent, name);
        if (known.next() && known.number() > 0 && known.number() != id) {
            // Two partial downloads can include the same complete master. Never splice
            // different files under the same name without an authoritative version.
            const Int old_id = known.number();
            Statement existing(db, "SELECT path FROM files WHERE id=?");
            existing.bind(old_id);
            if (!existing.next()) throw IoError("projection cache: invalid mirror reference");
            if (existing.text(0) != file.path) {
                bool same = false;
                seen.bind(-old_id);
                if (spans.size() == 1 && !spans[0].lo && spans[0].hi == file.st.st_size && file.st.st_size <= (Int{128} << 20)
                    && seen.next() && !seen.number(0) && seen.number(1) == file.st.st_size) {
                    Inputs sources;
                    const auto& old = sources.get(db, old_id);
                    std::vector<char> a(file.st.st_size), b(file.st.st_size);
                    io::pread_all(old.fd, a.data(), a.size(), 0, old.path);
                    io::pread_all(file.fd, b.data(), b.size(), 0, file.path);
                    sources.verify();
                    same = a == b;
                }
                if (!same) throw Error("projection cache: conflicting mirror files for " + full);
                continue;
            }
        }
        // Multiple URL aliases for a local file share the same interval index.
        seen.bind(-id);
        if (!seen.next()) {
            for (const auto& s : spans) insert.reference.run(-id, 0, s.lo, s.hi, id, s.lo);
        } else {
            std::size_t k = 0;
            do {
                if (k >= spans.size() || seen.number(0) != spans[k].lo || seen.number(1) != spans[k].hi)
                    throw Error("projection cache: coverage log changed for unmodified " + file.path);
                ++k;
            } while (seen.next());
            if (k != spans.size()) throw Error("projection cache: coverage log changed for unmodified " + file.path);
        }
        file.verify(stamp(file.st));
        // Preserve the proxy's quoted mtime marker for reduced dark/flat fingerprints.
        // This is a local marker, never evidence of a strong remote ETag.
        entry.run(parent, name, file.st.st_size, "\"" + std::to_string(modified(file.st)) + "\"", 0, id);
        for (auto dir = parent; dir.size() > parts->origin.size() && dirs.insert(dir).second; dir = io::dirname(dir))
            entry.run(io::dirname(dir), io::basename(dir), -1, std::string(), 0, -1);
    }
    tx.commit();
    return index.size();
}

namespace io::source {

std::shared_ptr<Folder> CacheAccess::listing(ProjectionCache& cache, const std::string& location) {
    auto& c = *cache.impl_;
    std::lock_guard lock(c.mutex);
    // An explicitly mounted prefix is a frozen snapshot, including its holes.
    // Never splice in entries left from an earlier online listing of that prefix.
    Statement mounted(c.db.get(), "SELECT 1 FROM mounts WHERE ?1=url OR instr(?1,url||'/')=1 LIMIT 1");
    mounted.bind(location);
    const bool snapshot = mounted.next();
    if (!c.offline && !snapshot) return {};
    auto out = std::make_shared<Folder>();
    Statement q(c.db.get(), "SELECT name,size,version,tag,mirror,path,stamp FROM entries "
                            "LEFT JOIN files ON mirror=files.id WHERE parent=? AND (?=0 OR mirror!=0)");
    q.bind(location, snapshot);
    while (q.next()) {
        const auto size = q.number(1);
        out->emplace(q.text(0), Entry{size < 0, std::max(Int{0}, size), q.text(2), q.number(3) != 0,
                                      std::max(Int{0}, q.number(4)), q.text(5), q.text(6)});
    }
    return out;
}

void CacheAccess::remember(ProjectionCache& cache, const std::string& location, const Folder& items) {
    auto& c = *cache.impl_;
    std::lock_guard lock(c.mutex);
    sqlite3* db = c.db.get();
    Transaction tx(db);
    Statement(db, "DELETE FROM entries WHERE parent=? AND mirror=0").run(location);
    Statement entry(db, "INSERT OR IGNORE INTO entries(parent,name,size,version,tag,mirror) VALUES(?,?,?,?,?,0)");
    for (const auto& [name, item] : items)
        entry.run(location, name, item.dir ? -1 : item.size, item.change, item.strong_etag);
    tx.commit();
}

std::string CacheAccess::mirror_url(ProjectionCache& cache, const std::string& path) {
    std::error_code ec;
    const auto real = fs::canonical(path, ec);
    if (ec) return {};
    auto& c = *cache.impl_;
    std::lock_guard lock(c.mutex);
    Statement q(c.db.get(), "SELECT parent,name FROM files JOIN entries ON mirror=files.id "
                            "WHERE path=? AND mirror>0 ORDER BY files.id DESC,parent LIMIT 1");
    q.bind(real.string());
    return q.next() ? io::join(q.text(0), q.text(1)) : std::string();
}

void CacheAccess::read(ProjectionCache& cache, const std::string& location, const Entry& entry, const std::vector<Range>& ranges,
                       const std::function<void(const std::vector<Range>&)>& fetch) {
    auto& c = *cache.impl_;
    auto* db = c.db.get();
    const auto miss = [&](Int lo, Int hi) {
        throw IoError("projection cache miss: " + location + ", missing bytes [" +
                      std::to_string(lo) + "," + std::to_string(hi) + ")");
    };
    if (entry.mirror) {
        // Coverage is indexed by the immutable backing file, with the original byte
        // offsets. Hold the database mutex only while checking the intervals. The
        // large reads of independent detector files can then proceed in parallel.
        {
            std::lock_guard lock(c.mutex);
            for (const auto& r : ranges) {
                Interval hole{};
                c.coverage->visit(-entry.mirror, 0, r.offset, r.offset + static_cast<Int>(r.length),
                    [](Int, Int, const Span&) {}, [&](Int a, Int b) { if (!hole.hi) hole = {a, b}; });
                if (hole.hi) miss(hole.lo, hole.hi);
            }
        }
        External file(entry.path);
        if (stamp(file.st) != entry.stamp) throw IoError("projection cache: backing file changed, re-index the source: " + entry.path);
        std::uint64_t bytes = 0;
        for (const auto& r : ranges) {
            io::pread_all(file.fd, r.out, r.length, r.offset, entry.path);
            bytes += r.length;
        }
        file.verify(entry.stamp);
        c.hits += bytes;
        return;
    }
    if (!entry.strong_etag) {
        if (c.offline) throw IoError("projection cache miss: no pinned version for " + location);
        fetch(ranges);
        return;
    }
    std::vector<Range> missing;
    Int object = 0;
    const auto probe = [&](const std::vector<Range>& wanted) {
        std::lock_guard lock(c.mutex);
        if (!object)
            object = named_id(db, "raw:" + std::to_string(entry.size) + ":" + std::to_string(entry.change.size()) + ":" +
                                    entry.change + location, !c.offline);
        Lookup lookup(db);
        Inputs inputs;
        for (const auto& r : wanted) {
            auto* out = static_cast<char*>(r.out);
            lookup.visit(object, 0, r.offset, r.offset + static_cast<Int>(r.length),
                         [&](Int a, Int b, const Span& s) {
                             inputs.read(db, s, a, b - a, out + (a - r.offset));
                             c.hits += b - a;
                         }, [&](Int a, Int b) {
                             missing.push_back({r.location, a, static_cast<std::size_t>(b - a), out + (a - r.offset)});
                         });
        }
        inputs.verify();
    };
    probe(ranges);
    if (missing.empty()) return;
    if (c.offline) {
        const auto& m = missing.front();
        miss(m.offset, m.offset + static_cast<Int>(m.length));
    }
    FillLock fill(c.root, object);
    std::vector<Range> retry;
    retry.swap(missing);
    probe(retry);
    if (missing.empty()) return;
    fetch(missing);
    Int count = 0;
    for (const auto& m : missing) count += static_cast<Int>(m.length);
    c.fetched += count;
    std::lock_guard lock(c.mutex);
    Transaction tx(db);
    if (static_cast<std::uint64_t>(count) > c.remaining()) {
        c.bypassed += count;
        return;
    }
    Writer writer(db);
    for (const auto& m : missing)
        writer.append(object, 0, m.offset, m.offset + static_cast<Int>(m.length), static_cast<const char*>(m.out));
    c.account(count);
    tx.commit();
    c.written += count;
}

}  // namespace io::source
}  // namespace vc_tomography
