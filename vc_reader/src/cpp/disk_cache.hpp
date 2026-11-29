// Cross-process FIFO budget for decoded chunk caches. SQLite serializes the
// rename, accounting and eviction together (payloads are written before that);
// reads never wait on this index.
#pragma once

#include "vc_reader/file_ownership.hpp"
#include "chunk_io.hpp"
#include "http.hpp"
#include "vc_reader/zarr.hpp"

#include <functional>
#include <optional>
#include <atomic>
#include <iostream>
#include <sqlite3.h>
#ifndef _WIN32
#include <sys/stat.h>
#endif
#include <algorithm>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <tuple>

namespace vcr {

class DiskCache {
public:
    // max_bytes -1 keeps the limit stored in the root, unlimited for a new root;
    // anything else replaces it. Only a limit ever evicts.
    DiskCache(const std::string& root, std::int64_t max_bytes)
        : root_(std::filesystem::weakly_canonical(utf8Path(root)))
    {
        if (max_bytes < -1)
            throw std::invalid_argument("invalid cache_max_bytes");
        std::filesystem::create_directories(root_);
        const auto path = utf8String(root_ / ".vc_reader_cache.sqlite3");  // SQLite takes UTF-8
        if (sqlite3_open_v2(path.c_str(), &db_, SQLITE_OPEN_READWRITE | SQLITE_OPEN_CREATE |
                            SQLITE_OPEN_FULLMUTEX, nullptr) != SQLITE_OK) {
            const std::string error = db_ ? sqlite3_errmsg(db_) : "cannot open disk cache index";
            sqlite3_close(db_);
            db_ = nullptr;
            throw std::runtime_error(error);
        }
        sqlite3_busy_timeout(db_, 60000);
        try {
            exec("PRAGMA journal_mode=WAL; PRAGMA synchronous=NORMAL;"
                 "CREATE TABLE IF NOT EXISTS budget(id INTEGER PRIMARY KEY, max_bytes INTEGER,"
                 " total INTEGER NOT NULL DEFAULT 0, clock INTEGER NOT NULL DEFAULT 0);"
                 "INSERT OR IGNORE INTO budget(id,max_bytes) VALUES(1,9223372036854775807);"
                 "CREATE TABLE IF NOT EXISTS chunks(path TEXT PRIMARY KEY, size INTEGER, age INTEGER);"
                 "CREATE INDEX IF NOT EXISTS oldest_chunk ON chunks(age,path);"
                 "CREATE TRIGGER IF NOT EXISTS add_chunk AFTER INSERT ON chunks BEGIN "
                 "UPDATE budget SET total=total+new.size WHERE id=1; END;"
                 "CREATE TRIGGER IF NOT EXISTS remove_chunk AFTER DELETE ON chunks BEGIN "
                 "UPDATE budget SET total=total-old.size WHERE id=1; END;"
                 "CREATE TRIGGER IF NOT EXISTS resize_chunk AFTER UPDATE OF size ON chunks BEGIN "
                 "UPDATE budget SET total=total+new.size-old.size WHERE id=1; END;");
            // Remote files this budget downloaded (open_file); files found in place are not owned.
            exec("DROP TABLE IF EXISTS file_headers;"
                 "CREATE TABLE IF NOT EXISTS files(path TEXT PRIMARY KEY);");
            exec("CREATE TABLE IF NOT EXISTS adopted_namespaces(path TEXT PRIMARY KEY);");
            exec("CREATE TABLE IF NOT EXISTS downloads(path TEXT PRIMARY KEY, size INTEGER NOT NULL);");
            // A file growing in place (with_file): its growth is reserved as the
            // download `temp`, and `base` is what the file was charged before it.
            exec("CREATE TABLE IF NOT EXISTS appends(temp TEXT PRIMARY KEY, path TEXT NOT NULL, base INTEGER NOT NULL);");
            transaction([&] {
                clean_downloads();
                // Budgets used to be seeded at 1 GiB, which nobody chose and which evicted the
                // cache of whoever opened the root without a limit. Once, per index: lift it.
                if (number("PRAGMA user_version") == 0)
                    exec("UPDATE budget SET max_bytes=9223372036854775807 WHERE id=1 AND max_bytes=1073741824;"
                         "PRAGMA user_version=1");
                if (max_bytes >= 0) set_limit(max_bytes);
                // Without a byte limit nothing reads the index: a walk of a large root on
                // every open would only keep an unused total right.
                if (number("SELECT max_bytes FROM budget WHERE id=1") != std::numeric_limits<std::int64_t>::max())
                    reconcile();
            });
        } catch (...) {
            sqlite3_close(db_);
            db_ = nullptr;
            throw;
        }
    }

    ~DiskCache() { sqlite3_close(db_); }
    DiskCache(const DiskCache&) = delete;
    DiskCache& operator=(const DiskCache&) = delete;

    // Adopt existing array chunks under a cache namespace once, preserving metadata.
    // Persist its namespace so crash reconciliation also counts these chunks.
    void adopt_chunks(const std::string& path)
    {
        const auto canonical=utf8String(std::filesystem::weakly_canonical(utf8Path(path)));
        check_path(canonical);
        std::lock_guard lock(mutex_);
        transaction([&] {
            Statement known(db_, "SELECT 1 FROM adopted_namespaces WHERE path=?");
            known.text(1,canonical);
            if (known.step()) return;
            Statement adopted(db_, "INSERT INTO adopted_namespaces(path) VALUES(?)");
            adopted.text(1,canonical); adopted.step();
            if (!reconciled_) return;  // no limit: the walk waits until one needs the index
            using Entry=std::tuple<std::filesystem::file_time_type,std::string,std::int64_t>;
            std::vector<Entry> files;
            scan(utf8Path(canonical),files);
            std::sort(files.begin(),files.end());
            for (const auto& [time,file,size] : files) record(file,size);
            evict();
        });
    }

    void set_max_bytes(std::int64_t bytes)
    {
        if (bytes < 0)
            throw std::invalid_argument("cache_max_bytes must be nonnegative");
        std::lock_guard lock(mutex_);
        transaction([&] {
            set_limit(bytes);
            if (!reconciled_ && bytes != std::numeric_limits<std::int64_t>::max()) reconcile();
            evict();
        });
    }

    // Keep this much of the disk free: a write that would leave less is skipped
    // (served without caching) and nothing cached is removed. The first skip warns
    // on stderr; low_space() reports the current state.
    void set_min_free_bytes(std::int64_t bytes)
    {
        if (bytes < 0)
            throw std::invalid_argument("cache_min_free_bytes must be nonnegative");
        min_free_bytes_.store(bytes, std::memory_order_relaxed);
    }

    // owned_file also registers non-Zarr payloads for startup reconciliation.
    // They share the same budget and atomic publication as numeric chunks.
    void write(const std::string& path, const std::uint8_t* data, std::size_t size, bool owned_file = false)
    {
        check_path(path);
        if (!leaves_free_space(size))
            return;
        // The payload goes to its per-thread temporary outside the index's lock, so writers
        // only serialize on the rename, accounting and eviction. Unpublished, it is unlinked.
        AtomicFile file(path);
        file.write(data, size);
        std::lock_guard lock(mutex_);
        transaction([&] {
            const auto available = number("SELECT max_bytes FROM budget WHERE id=1") - reserved_bytes();
            if (size > static_cast<std::uint64_t>(available))
                return;  // A chunk larger than the budget is served without caching.
            if (!evict_to(available - static_cast<std::int64_t>(size)))
                return;  // nor one with no room left beside files in use

            file.publish();
            record(path, static_cast<std::int64_t>(size));
            if (owned_file) {
                Statement owned(db_, "INSERT OR IGNORE INTO files(path) VALUES(?)");
                owned.text(1, path); owned.step();
            }
            evict();
        });
    }

    std::int64_t max_bytes()
    {
        std::lock_guard lock(mutex_);
        return number("SELECT max_bytes FROM budget WHERE id=1");
    }

    // A cache's own metadata file (array and group documents, kept state): written atomically
    // when the disk keeps its free-space floor. The byte limit bounds chunk bytes, which these
    // documents never count toward: not accounted and never evicted, as reconcile() treats
    // metadata. Whether it was written.
    bool write_metadata(const std::string& path, const std::uint8_t* data, std::size_t size)
    {
        check_path(path);
        std::lock_guard lock(mutex_);
        if (!leaves_free_space(size))
            return false;
        atomic_write(path, data, size);
        return true;
    }

    // Whether the last write was skipped to keep the disk's free space.
    bool low_space() const noexcept { return low_space_.load(std::memory_order_relaxed); }

    // The bytes this budget accounts for.
    std::int64_t total_bytes()
    {
        std::lock_guard lock(mutex_);
        if (!reconciled_) transaction([&] { reconcile(); });
        return number("SELECT total FROM budget WHERE id=1");
    }

    // A remote file cached at `path` (its URL's decoded-cache path, so mirrors
    // laid out by bucket path are found in place). A cached copy is trusted like
    // a chunk: it is never revalidated. Missing files are downloaded into the
    // budget; files found in place are used, not owned, so never evicted.
    // Returns the open descriptor (-1 if the remote file does not exist) and the
    // bytes received. Eviction unlinks without invalidating the descriptor.
    std::pair<int, std::size_t> open_file(const std::string& path, const std::string& url, const Auth& auth)
    {
        check_path(path);
        if (int fd = platform::open_file(utf8Path(path), O_RDONLY); fd >= 0 || errno != ENOENT) {
            if (fd < 0) throw std::system_error(errno, std::generic_category(), "open " + path);
            platform::FileStat st;
            if (platform::fstat(fd, st) != 0 || !st.regular) {
                ::close(fd);
                throw std::runtime_error("cached file is not a regular file: " + path);
            }
            return {fd, 0};
        }
        // Only callers for the same object wait through its network request.
        // Keep the lock file: unlinking it could split concurrent lock owners.
        const auto locks = root_ / ".vc_reader_locks";
        std::filesystem::create_directories(locks);
        const auto lock_path = locks / (std::to_string(std::hash<std::string>{}(path)) + ".lock");
        File object_lock(platform::open_file(lock_path, O_RDWR | O_CREAT, 0644));
        if (!object_lock) throw std::system_error(errno, std::generic_category(), "open cache file lock");
        lock_file(object_lock.fd());
        if (int fd = platform::open_file(utf8Path(path), O_RDONLY); fd >= 0)
            return {fd, 0};  // another owner published it while we waited
        int fd = -1;
        std::unique_ptr<AtomicFile> output;
        std::string temporary;
        try {
            {
                std::lock_guard lock(mutex_);
                transaction([&] {
                    output = std::make_unique<AtomicFile>(path);
                    temporary = output->temporary_path();
                    lock_file(output->fd());
                    record_download(temporary, 0);
                });
            }
            auto client = http_client(auth);
            std::size_t received = 0, reserved = 0;
            bool grows = false;
            File unsized_turn;
            auto response = client->get_stream(url, [&] {
                std::lock_guard lock(mutex_);
                transaction([&] { output->reset(); record_download(temporary, 0); });
                received = reserved = 0;
            }, [&](const char* data, std::size_t n) {
                if (n > reserved - received) {
                    if (!grows)
                        throw std::runtime_error("encoded file exceeds cache_max_bytes or declared Content-Length");
                    if (!leaves_free_space(n)) refuse_low_space(url);
                    reserved = grow_download(temporary, received + n);
                }
                output->write(reinterpret_cast<const std::uint8_t*>(data), n);
                received += n;
            }, {}, 200, [&](const HttpResponse& header) {
                // Content-Length describes wire bytes. Compressed or unsized responses
                // reserve as their bytes arrive, one at a time on a limited budget: two
                // each holding part of it could otherwise wait for each other forever.
                // Sized downloads never grow, so they always finish and free what they hold.
                const auto size = header.content_encoding.empty() || header.content_encoding == "identity"
                    ? header.content_length : std::nullopt;
                grows = !size;
                if (size && !leaves_free_space(*size)) refuse_low_space(url);
                if (grows && unsized_turn.fd() < 0 && max_bytes() != std::numeric_limits<std::int64_t>::max()) {
                    unsized_turn = File(platform::open_file(locks / "unsized.lock", O_RDWR | O_CREAT, 0644));
                    if (unsized_turn.fd() < 0) throw std::system_error(errno, std::generic_category(), "open cache file lock");
                    lock_file(unsized_turn.fd());
                }
                reserved = size ? reserve_download(temporary, *size) : 0;
            });
            std::lock_guard lock(mutex_);
            transaction([&] {
                if (response.status == 200) {
                    output->publish();
                    forget_download(temporary);
                    record(path, static_cast<std::int64_t>(received));
                    Statement f(db_, "INSERT OR IGNORE INTO files(path) VALUES(?)");
                    f.text(1, path); f.step();
                    fd = platform::open_file(utf8Path(path), O_RDONLY);
                    if (fd < 0) throw std::system_error(errno, std::generic_category(), "open " + path);
                }
                output.reset();
                forget_download(temporary);
            });
            return {fd, response.bytes};
        } catch (...) {
            if (fd >= 0) ::close(fd);
            try {
                std::lock_guard lock(mutex_);
                // Delete/truncate payload before making its reservation reusable.
                transaction([&] { output.reset(); forget_download(temporary); });
            } catch (...) {} // Preserve the original I/O error; startup reclaims abandoned reservations.
            throw;
        }
    }

    // A file its owner writes in place under the root, such as a sparse mirror
    // holding parts of a remote file: charges its `bytes` (what it occupies, not
    // its apparent size) against the budget, newest, evicting older files to make
    // room, and registers it, so it is evicted and found at startup like the
    // files open_file downloads. Called again as the file grows. False, charging
    // nothing new, when it would not fit or would leave the disk under its floor.
    bool account_file(const std::string& path, std::int64_t bytes)
    {
        check_path(path);
        if (bytes < 0) throw std::invalid_argument("negative file size");
        std::lock_guard lock(mutex_);
        if (!reconciled_) transaction([&] { reconcile(); });
        bool charged = false;
        transaction([&] {
            std::int64_t before = 0;
            {
                Statement s(db_, "SELECT size FROM chunks WHERE path=?");
                s.text(1, path);
                if (s.step()) before = sqlite3_column_int64(s.get(), 0);
            }
            if (bytes > before && !leaves_free_space(static_cast<std::size_t>(bytes - before)))
                return;
            const auto available = number("SELECT max_bytes FROM budget WHERE id=1") - reserved_bytes();
            if (bytes > available)
                return;
            record(path, bytes);  // the newest entry, so the last one eviction takes
            Statement f(db_, "INSERT OR IGNORE INTO files(path) VALUES(?)");
            f.text(1, path);
            f.step();
            evict_to(available);
            charged = true;
        });
        return charged;
    }

    // Runs `write` for a file its owner writes in place under the root (as
    // account_file's). `write(fits)` writes only after fits(total) accepts what
    // the file will occupy (the floor, and the budget less reservations; older
    // files are evicted to make room), and returns what the file occupies once
    // done (nullopt: none there), which is then charged as the newest entry.
    // The growth fits() accepts is held as a reservation, as a download's bytes
    // are, until that charge is settled: a reservation is not rebuilt from the
    // disk when another process reconciles the index (a file mid-write is
    // still short there), and its lock file keeps it while the writer lives;
    // when the writer is interrupted, the next cleanup releases it and charges
    // the file as it was left. The owner keeps other writers of the file out
    // until with_file returns (RemoteGridFile holds the pack's lock), so what
    // is settled is what the file holds.
    void with_file(const std::string& path,
                   const std::function<std::optional<std::int64_t>(const std::function<bool(std::int64_t)>&)>& write)
    {
        check_path(path);
        std::lock_guard lock(mutex_);
        if (!reconciled_) transaction([&] { reconcile(); });
        std::unique_ptr<AtomicFile> reservation;  // its temporary: `path`.tmp.*, never published
        const std::function<bool(std::int64_t)> fits = [&](std::int64_t total) {
            if (reservation) return false;  // one write per call
            bool accepted = false;
            transaction([&] {
                std::int64_t before = 0;
                {
                    Statement s(db_, "SELECT size FROM chunks WHERE path=?");
                    s.text(1, path);
                    if (s.step()) before = sqlite3_column_int64(s.get(), 0);
                }
                const auto limit = number("SELECT max_bytes FROM budget WHERE id=1");
                const auto available = limit - reserved_bytes();
                if (total < 0 || total > available) return;
                const auto growth = std::max<std::int64_t>(total - before, 0);
                if (growth > 0 && !leaves_free_space(static_cast<std::size_t>(growth))) return;
                record(path, before);  // the newest: room is made from older files
                Statement f(db_, "INSERT OR IGNORE INTO files(path) VALUES(?)");
                f.text(1, path);
                f.step();
                if (growth > 0) {
                    if (!evict_to(available - growth)) return;  // what is left is owned by live writers
                    reservation = std::make_unique<AtomicFile>(path);
                    lock_file(reservation->fd());
                    record_download(reservation->temporary_path(), static_cast<std::size_t>(growth));
                    Statement a(db_, "INSERT OR REPLACE INTO appends(temp,path,base) VALUES(?,?,?)");
                    a.text(1, reservation->temporary_path());
                    a.text(2, path);
                    a.integer(3, before);
                    a.step();
                }
                accepted = true;
            });
            return accepted;
        };
        std::optional<std::int64_t> after;
        try {
            after = write(fits);
        } catch (...) {
            after.reset();
            std::error_code ec;
            const auto there = utf8Path(path);
            if (std::filesystem::is_regular_file(std::filesystem::symlink_status(there, ec)))
                after = static_cast<std::int64_t>(std::filesystem::file_size(there, ec));
        }
        transaction([&] {
            if (after) {
                record(path, *after);
                Statement f(db_, "INSERT OR IGNORE INTO files(path) VALUES(?)");
                f.text(1, path);
                f.step();
            } else {
                Statement s(db_, "DELETE FROM chunks WHERE path=?");
                s.text(1, path);
                s.step();
                Statement f(db_, "DELETE FROM files WHERE path=?");
                f.text(1, path);
                f.step();
            }
            if (reservation) {
                forget_download(reservation->temporary_path());
                reservation.reset();  // removes its temporary
            }
            evict_to(number("SELECT max_bytes FROM budget WHERE id=1") - reserved_bytes());
        });
    }

    // Writes `size` bytes as `path`, a file its owner rewrites whole under the
    // root, the way open_file publishes a download: the bytes are reserved
    // first (older files evicted to make room; the old file, if any, stays
    // charged while both are on disk) and the free-space floor kept for all
    // of them; `fill(fd)` writes them to a temporary that holds its lifetime
    // lock, so an interrupted write is removed at the next start; `path` is
    // registered before the temporary is renamed over it, so a file published
    // just before an interruption is measured when the index is reconciled.
    // False when it does not fit or `fill` fails (nothing is published).
    bool publish_file(const std::string& path, std::size_t size, const std::function<bool(int fd)>& fill)
    {
        check_path(path);
        std::unique_ptr<AtomicFile> output;
        std::string temporary;
        {
            std::lock_guard lock(mutex_);
            if (!reconciled_) transaction([&] { reconcile(); });
            bool admitted = false;
            transaction([&] {
                const auto limit = number("SELECT max_bytes FROM budget WHERE id=1");
                if (size > static_cast<std::uint64_t>(limit) || !leaves_free_space(size)) return;
                auto reserved = reserved_bytes();
                if (size > static_cast<std::uint64_t>(limit - reserved)) {
                    clean_downloads();
                    reserved = reserved_bytes();
                    if (size > static_cast<std::uint64_t>(limit - reserved)) return;
                }
                if (!evict_to(limit - reserved - static_cast<std::int64_t>(size))) return;
                output = std::make_unique<AtomicFile>(path);
                temporary = output->temporary_path();
                lock_file(output->fd());
                record_download(temporary, size);
                Statement f(db_, "INSERT OR IGNORE INTO files(path) VALUES(?)");
                f.text(1, path);
                f.step();
                admitted = true;
            });
            if (!admitted) return false;
        }
        bool filled = false;
        try {
            filled = fill(output->fd());
        } catch (...) {
            filled = false;
        }
        std::lock_guard lock(mutex_);
        bool published = false;
        try {
            transaction([&] {
                if (filled) {
                    output->publish();
                    // Its length, not its allocation: a file just written may
                    // have none yet (APFS allocates later), and this one is dense.
                    record(path, static_cast<std::int64_t>(std::filesystem::file_size(utf8Path(path))));
                    Statement f(db_, "INSERT OR IGNORE INTO files(path) VALUES(?)");
                    f.text(1, path);
                    f.step();
                    published = true;
                }
                output.reset();
                forget_download(temporary);
                evict_to(number("SELECT max_bytes FROM budget WHERE id=1") - reserved_bytes());
            });
        } catch (...) {
            try {
                transaction([&] { output.reset(); forget_download(temporary); });
            } catch (...) {}  // startup reclaims abandoned reservations
            return false;
        }
        return published;
    }

private:
    class Statement {
    public:
        Statement(sqlite3* db, const char* sql) : db_(db)
        {
            if (sqlite3_prepare_v2(db_, sql, -1, &stmt_, nullptr) != SQLITE_OK)
                throw std::runtime_error(sqlite3_errmsg(db_));
        }
        ~Statement() { sqlite3_finalize(stmt_); }
        void text(int index, const std::string& value)
        {
            if (sqlite3_bind_text(stmt_, index, value.c_str(), -1, SQLITE_TRANSIENT) != SQLITE_OK)
                throw std::runtime_error(sqlite3_errmsg(db_));
        }
        void integer(int index, std::int64_t value) { sqlite3_bind_int64(stmt_, index, value); }
        bool step()
        {
            const int rc = sqlite3_step(stmt_);
            if (rc != SQLITE_ROW && rc != SQLITE_DONE)
                throw std::runtime_error(sqlite3_errmsg(db_));
            return rc == SQLITE_ROW;
        }
        sqlite3_stmt* get() { return stmt_; }
    private:
        sqlite3* db_;
        sqlite3_stmt* stmt_ = nullptr;
    };

    void exec(const char* sql)
    {
        if (sqlite3_exec(db_, sql, nullptr, nullptr, nullptr) != SQLITE_OK)
            throw std::runtime_error(sqlite3_errmsg(db_));
    }

    template<class F> void transaction(F work)
    {
        exec("BEGIN IMMEDIATE");
        try {
            work();
            exec("COMMIT");
        } catch (...) {
            sqlite3_exec(db_, "ROLLBACK", nullptr, nullptr, nullptr);
            throw;
        }
    }

    std::int64_t number(const char* sql)
    {
        Statement s(db_, sql);
        s.step();
        return sqlite3_column_int64(s.get(), 0);
    }

    void set_limit(std::int64_t bytes)
    {
        clean_downloads();
        if (bytes < reserved_bytes())
            throw std::runtime_error("cache_max_bytes is below active download reservations");
        Statement s(db_, "UPDATE budget SET max_bytes=? WHERE id=1");
        s.integer(1, bytes);
        s.step();
    }

    void record(const std::string& path, std::int64_t size)
    {
        exec("UPDATE budget SET clock=clock+1 WHERE id=1");
        Statement s(db_, "INSERT INTO chunks(path,size,age) VALUES(?,?,(SELECT clock FROM budget WHERE id=1)) "
                         "ON CONFLICT(path) DO UPDATE SET size=excluded.size,age=excluded.age");
        s.text(1, path);
        s.integer(2, size);
        s.step();
    }

    void evict() { evict_to(number("SELECT max_bytes FROM budget WHERE id=1") - reserved_bytes()); }

    static void lock_file(int fd)
    {
        while (platform::lock_exclusive(fd, true) != 0)
            if (errno != EINTR) throw std::system_error(errno, std::generic_category(), "lock cache file");
    }

    // Called under the publication transaction, so no live writer can register
    // a new temporary file between opening it and checking its lifetime lock.
    static bool remove_abandoned(const std::string& path)
    {
        auto file = File::open_read(path);
        if (!file) return true;
        if (platform::lock_exclusive(file.fd(), false) != 0) {
            if (errno == EWOULDBLOCK || errno == EAGAIN) return false;
            throw std::system_error(errno, std::generic_category(), "check download lock");
        }
        std::filesystem::remove(utf8Path(path));
        return true;
    }

    void forget_download(const std::string& path)
    {
        Statement s(db_, "DELETE FROM downloads WHERE path=?");
        s.text(1, path); s.step();
        Statement a(db_, "DELETE FROM appends WHERE temp=?");
        a.text(1, path); a.step();
    }

    void record_download(const std::string& path, std::size_t size)
    {
        Statement s(db_, "INSERT INTO downloads(path,size) VALUES(?,?) "
                         "ON CONFLICT(path) DO UPDATE SET size=excluded.size");
        s.text(1, path); s.integer(2, static_cast<std::int64_t>(size)); s.step();
    }

    std::int64_t reserved_bytes() { return number("SELECT COALESCE(SUM(size),0) FROM downloads"); }

    void clean_downloads()
    {
        std::vector<std::string> paths;
        {
            Statement s(db_, "SELECT path FROM downloads");
            while (s.step()) paths.emplace_back(reinterpret_cast<const char*>(sqlite3_column_text(s.get(), 0)));
        }
        for (const auto& path : paths) {
            check_path(path);
            if (!remove_abandoned(path)) continue;
            forget_download(path);
            // Its writer was interrupted: the file it wrote to (a download
            // renamed into place, or a pack it was growing) is charged as it
            // was left.
            const auto tmp = path.rfind(".tmp.");
            if (tmp == std::string::npos) continue;
            const auto published = path.substr(0, tmp);
            std::error_code ec;
            if (std::filesystem::is_regular_file(std::filesystem::symlink_status(utf8Path(published), ec)))
                record(published, static_cast<std::int64_t>(std::filesystem::file_size(utf8Path(published), ec)));
        }
    }

    std::size_t reserve_download(const std::string& path, std::size_t needed)
    {
        for (;;) {
            {
                std::lock_guard lock(mutex_);
                bool admitted = false;
                transaction([&] {
                    const auto limit = number("SELECT max_bytes FROM budget WHERE id=1");
                    if (needed > static_cast<std::uint64_t>(limit))
                        throw std::runtime_error("encoded file exceeds cache_max_bytes; increase the disk limit");
                    auto reserved = reserved_bytes();
                    if (needed > static_cast<std::uint64_t>(limit - reserved)) {
                        clean_downloads();
                        reserved = reserved_bytes();
                    }
                    if (needed <= static_cast<std::uint64_t>(limit - reserved)) {
                        if (!evict_to(limit - reserved - static_cast<std::int64_t>(needed)))
                            throw std::runtime_error("disk cache is full of files in use (range-read packs); "
                                                     "increase cache_max_bytes");
                        record_download(path, needed);
                        admitted = true;
                    }
                });
                if (admitted) return needed;
            }
            // Cross-process capacity wait; neither the mutex nor SQLite writer
            // lock is held while active transfers finish and publish their files.
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
        }
    }

    // Raises a growing download's reservation to at least `needed` bytes, evicting only what
    // that takes. Spare room is reserved too, so a free budget is not asked on every write.
    std::size_t grow_download(const std::string& path, std::size_t needed)
    {
        constexpr std::int64_t step = 16 << 20;
        for (;;) {
            {
                std::lock_guard lock(mutex_);
                std::size_t granted = 0;
                transaction([&] {
                    const auto limit = number("SELECT max_bytes FROM budget WHERE id=1");
                    if (needed > static_cast<std::uint64_t>(limit))
                        throw std::runtime_error("encoded file exceeds cache_max_bytes; increase the disk limit");
                    std::int64_t own = 0;
                    {
                        Statement s(db_, "SELECT COALESCE(SUM(size),0) FROM downloads WHERE path=?");
                        s.text(1, path);
                        s.step();
                        own = sqlite3_column_int64(s.get(), 0);
                    }
                    auto others = reserved_bytes() - own;
                    const auto wanted = static_cast<std::int64_t>(needed);
                    if (wanted > limit - others) {
                        clean_downloads();
                        others = reserved_bytes() - own;
                        if (wanted > limit - others) return;  // sized downloads hold it; they finish
                    }
                    const auto spare = limit - others - number("SELECT total FROM budget WHERE id=1") - wanted;
                    auto target = wanted + std::clamp<std::int64_t>(spare, 0, step);
                    if (!evict_to(limit - others - target)) {
                        target = wanted;  // no spare beside files in use
                        if (!evict_to(limit - others - target))
                            throw std::runtime_error("disk cache is full of files in use (range-read packs); "
                                                     "increase cache_max_bytes");
                    }
                    record_download(path, static_cast<std::size_t>(target));
                    granted = static_cast<std::size_t>(target);
                });
                if (granted) return granted;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
        }
    }

    // A file a live reader owns (vcr::ownFile: a range-read pack while it is
    // used). Eviction leaves it, since its owner may be writing it, and
    // unlinking it would leave the bytes on disk uncounted.
    static bool owned(const std::string& path) { return vcr::fileOwned(path); }

    // Evicts the oldest files not owned by a live process until the files
    // charged come to `limit`; false when the owned ones leave it short.
    bool evict_to(std::int64_t limit)
    {
        std::int64_t skipped = 0;
        while (number("SELECT total FROM budget WHERE id=1") > limit) {
            std::string path;
            {
                Statement s(db_, "SELECT path FROM chunks ORDER BY age,path LIMIT 1 OFFSET ?");
                s.integer(1, skipped);
                if (!s.step()) {
                    if (skipped) return false;
                    throw std::runtime_error("disk cache accounting is inconsistent");
                }
                path = reinterpret_cast<const char*>(sqlite3_column_text(s.get(), 0));
            }
            check_path(path);
            if (owned(path)) {
                ++skipped;
                continue;
            }
            std::filesystem::remove(utf8Path(path));  // unlink, never truncate a mapped file
            Statement s(db_, "DELETE FROM chunks WHERE path=?");
            s.text(1, path);
            s.step();
            Statement f(db_, "DELETE FROM files WHERE path=?");
            f.text(1, path); f.step();
        }
        return true;
    }

    // One pooled client per set of credentials, so files downloaded one after another
    // reuse connections instead of paying a TLS handshake each (a directory of small files).
    std::shared_ptr<HttpClient> http_client(const Auth& auth)
    {
        const auto key = auth.kind + '\0' + auth.user + '\0' + auth.secret + '\0' + auth.token + '\0' + auth.region;
        std::lock_guard lock(mutex_);
        auto& client = clients_[key];
        if (!client) {
            HttpOptions options;
            options.auth = auth;
            client = std::make_shared<HttpClient>(options);
        }
        return client;
    }

    [[noreturn]] void refuse_low_space(const std::string& url) const
    {
        throw zarr::LowDiskSpace(url + ": caching it would leave under " +
                                 std::to_string(min_free_bytes_.load(std::memory_order_relaxed)) +
                                 " bytes free on the disk of " + utf8String(root_) +
                                 "; not cached, and nothing cached was removed");
    }

    bool leaves_free_space(std::size_t size)
    {
        const auto wanted = static_cast<std::uintmax_t>(min_free_bytes_.load(std::memory_order_relaxed));
        if (wanted == 0) {
            low_space_.store(false, std::memory_order_relaxed);  // nothing is skipped without a floor
            return true;
        }
        const bool enough = std::filesystem::space(root_).available >= wanted + size;
        if (!enough && !low_space_warned_.exchange(true, std::memory_order_relaxed))
            std::cerr << "vc_reader: under " << wanted << " bytes free on the disk of " << utf8String(root_)
                      << "; no longer caching chunks there (reads continue from the network)\n";
        low_space_.store(!enough, std::memory_order_relaxed);
        return enough;
    }

    void check_path(const std::string& path)
    {
        const auto rel = utf8Path(path).lexically_relative(root_);
        if (rel.empty() || rel.is_absolute() || *rel.begin() == "..")
            throw std::runtime_error("disk cache entry outside its root: " + path);
    }

    // Rebuild the index from the files, after a crash or writes by an unbounded reader.
    // Only numeric chunk files in the decoded-cache namespaces count, plus explicitly
    // adopted VC3D arrays. Metadata and markers stay.
    void reconcile()
    {
        exec("DELETE FROM chunks; UPDATE budget SET total=0,clock=0 WHERE id=1;");
        using Entry = std::tuple<std::filesystem::file_time_type, std::string, std::int64_t>;
        std::vector<Entry> files;
        for (const auto* scheme : {"http", "https", "s3"}) {
            const auto base = root_ / scheme;
            if (!std::filesystem::is_directory(base) || std::filesystem::is_symlink(base))
                continue;
            scan(base, files);
        }
        {
            Statement adopted(db_, "SELECT path FROM adopted_namespaces");
            while (adopted.step()) {
                const std::string path=reinterpret_cast<const char*>(sqlite3_column_text(adopted.get(),0));
                check_path(path);
                const auto directory = utf8Path(path);
                if (std::filesystem::is_directory(directory) && !std::filesystem::is_symlink(directory))
                    scan(directory,files);
            }
        }
        // A file growing now (with_file) has its growth reserved, part of it
        // written already: charged what it was before, so the bytes written are
        // counted once, in the reservation, which keeps the unwritten rest
        // until the writer settles.
        exec("DELETE FROM appends WHERE temp NOT IN (SELECT path FROM downloads);");
        std::map<std::string, std::int64_t> growing;
        {
            Statement a(db_, "SELECT path, MIN(base) FROM appends GROUP BY path");
            while (a.step())
                growing[reinterpret_cast<const char*>(sqlite3_column_text(a.get(), 0))] = sqlite3_column_int64(a.get(), 1);
        }
        {
            Statement owned(db_, "SELECT path FROM files");
            while (owned.step()) {
                const std::string name = reinterpret_cast<const char*>(sqlite3_column_text(owned.get(), 0));
                const auto path = utf8Path(name);
                check_path(name);
                std::error_code ec;
                if (std::filesystem::is_regular_file(std::filesystem::symlink_status(path, ec))) {
                    // Whole files their owners write (downloads, packs) are dense:
                    // charged their length, which a file just written may not
                    // have allocated yet (APFS allocates later).
                    auto size = static_cast<std::int64_t>(std::filesystem::file_size(path));
                    if (const auto g = growing.find(name); g != growing.end()) size = std::min(size, g->second);
                    files.emplace_back(std::filesystem::last_write_time(path), name, size);
                }
            }
        }
        std::sort(files.begin(), files.end());
        for (const auto& [time, file, size] : files)
            record(file, size);
        // A file whose publication is pending (its temporary, named after it,
        // is reserved) stays registered though it is not there yet: renamed
        // into place and then interrupted, it is still found (clean_downloads).
        exec("DELETE FROM files WHERE path NOT IN (SELECT path FROM chunks) AND NOT EXISTS "
             "(SELECT 1 FROM downloads WHERE substr(downloads.path, 1, length(files.path) + 5) = files.path || '.tmp.');");
        evict();
        reconciled_ = true;
    }

    // What a file occupies on disk: its size, or less for a sparse file
    // (account_file's mirrors), whose holes take no space.
    static std::int64_t occupied_bytes(const std::filesystem::path& path)
    {
        const auto size = static_cast<std::int64_t>(std::filesystem::file_size(path));
#ifndef _WIN32
        struct stat st{};
        if (::stat(path.c_str(), &st) == 0)
            return std::min<std::int64_t>(size, static_cast<std::int64_t>(st.st_blocks) * 512);
#endif
        return size;
    }

    template<class Entries> void scan(const std::filesystem::path& base, Entries& files)
    {
        namespace fs = std::filesystem;
        for (auto it = fs::recursive_directory_iterator(base); it != fs::recursive_directory_iterator(); ++it) {
            if (it->is_symlink()) {
                it.disable_recursion_pending();
                continue;
            }
            if (it->path().filename() != ".zarray" || !it->is_regular_file())
                continue;
            const auto array = it->path().parent_path();
            for (auto chunk = fs::recursive_directory_iterator(array); chunk != fs::recursive_directory_iterator(); ++chunk) {
                if (chunk->is_symlink()) {
                    chunk.disable_recursion_pending();
                    continue;
                }
                if (!chunk->is_regular_file())
                    continue;
                const auto key = utf8GenericString(chunk->path().lexically_relative(array));
                if (key.empty() || key.front() < '0' || key.front() > '9' ||
                    key.find_first_not_of("0123456789./") != std::string::npos)
                    continue;
                files.emplace_back(chunk->last_write_time(), utf8String(chunk->path()), chunk->file_size());
            }
        }
    }

    std::filesystem::path root_;
    sqlite3* db_ = nullptr;
    std::mutex mutex_;
    bool reconciled_ = false;
    std::atomic<std::int64_t> min_free_bytes_{0};
    std::map<std::string, std::shared_ptr<HttpClient>> clients_;
    std::atomic<bool> low_space_{false}, low_space_warned_{false};
};

}  // namespace vcr
