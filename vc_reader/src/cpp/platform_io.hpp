// File primitives the reader's caches, chunk reads and writers share. POSIX
// definitions are inline here; the Windows (MinGW/UCRT) ones are in platform_io.cpp,
// part of vc_reader_catalog, so public headers never pull in <windows.h>. Each
// mirrors the POSIX call it replaces: -1 (or nullptr) with errno set on failure,
// unless noted.
#pragma once

#include <fcntl.h>
#include <sys/stat.h>
#include "utf8_path.hpp"

#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <string>
#include <system_error>
#include <vector>

#ifndef _WIN32
#include <sys/file.h>
#include <sys/mman.h>
#include <unistd.h>
#endif

namespace vcr::platform {

struct FileTime {
    std::int64_t seconds = 0, nanoseconds = 0;
};

// What fstat(2) reports, with 64-bit sizes on every platform (MinGW's struct stat
// holds a 32-bit size). Windows reports no inode and whole-second times.
struct FileStat {
    std::int64_t size = 0;
    bool regular = false, directory = false;
    std::uint64_t device = 0, inode = 0;
    FileTime modified, changed;
};

// The `\\?\` form of an absolute Windows path, for the POSIX-semantics rename, which takes
// no relative or `.`/`..` names; empty where there is none and the caller keeps MoveFileEx:
// a path that is not absolute (relative, `C:foo`, `\foo`) or a `\\.\` device path. Pure string
// work, so it is tested on every platform. A trailing separator is dropped; a verbatim path is
// kept as given; UNC `\\server\share\x` becomes `\\?\UNC\server\share\x`.
inline std::wstring verbatim_path(std::wstring path)
{
    for (auto& c : path) if (c == L'/') c = L'\\';
    if (path.compare(0, 4, L"\\\\?\\") == 0) return path;
    if (path.compare(0, 4, L"\\\\.\\") == 0) return {};
    const bool unc = path.compare(0, 2, L"\\\\") == 0;
    const bool drive = path.size() >= 3 && ((path[0] >= L'a' && path[0] <= L'z') || (path[0] >= L'A' && path[0] <= L'Z')) &&
                       path[1] == L':' && path[2] == L'\\';
    if (!unc && !drive) return {};
    const std::size_t fixed = unc ? 2 : 1;  // server and share, or the drive, never popped by `..`
    std::vector<std::wstring> parts;
    for (std::size_t i = 0; i < path.size();) {
        std::size_t j = path.find(L'\\', i);
        if (j == std::wstring::npos) j = path.size();
        std::wstring part = path.substr(i, j - i);
        i = j + 1;
        if (part.empty() || part == L".") continue;
        if (part == L"..") { if (parts.size() > fixed) parts.pop_back(); continue; }
        parts.push_back(std::move(part));
    }
    if (parts.size() < fixed) return {};
    std::wstring out = unc ? L"\\\\?\\UNC" : L"\\\\?\\";
    for (std::size_t k = 0; k < parts.size(); ++k) {
        if (unc || k) out += L'\\';
        out += parts[k];
    }
    if (drive && parts.size() == 1) out += L'\\';
    return out;
}

// Where Windows has no POSIX delete, remove_file first renames the file to
// `.<name>.removing-<pid>-<n>` beside it, so such names are reserved. Listings skip them: the
// file is about to go, or a removal stopped part way (the program ended between the rename and
// the delete, or the rename back failed) and left it there.
inline constexpr wchar_t kRemovalMark[] = L".removing-";
inline bool removal_leftover(const std::string& name)
{
    const auto digits = [&](std::size_t from, std::size_t to) {
        if (from >= to) return false;
        for (auto i = from; i < to; ++i)
            if (name[i] < '0' || name[i] > '9') return false;
        return true;
    };
    const auto mark = name.rfind(".removing-");
    if (name.size() < 2 || name[0] != '.' || mark == std::string::npos || mark < 2) return false;
    const auto dash = name.find('-', mark + 10);
    return dash != std::string::npos && digits(mark + 10, dash) && digits(dash + 1, name.size());
}

#ifdef _WIN32

// open(2). The descriptor is binary and not inherited, and the file is shared for
// read, write and delete, so it can be renamed over or removed while open, as on POSIX.
int open_file(const std::filesystem::path& path, int flags, int mode = 0644);
// pread(2), reading at most 1 GiB. Moves the descriptor's file position: readers
// that depend on it get their own descriptor (reopen_read).
std::int64_t pread(int fd, void* buffer, std::size_t n, std::int64_t offset);
// A descriptor for reading the same file from its start, with its own position.
int reopen_read(int fd);
int fsync(int fd);
// No-op: NTFS journals the rename itself.
void sync_directory(const std::filesystem::path& directory, const std::string& what);
// Replaces `to` with `from`. Unless `durable`, a POSIX-semantics rename first, so a reader
// holding `to` open (open_file shares it for delete) keeps the old bytes, as on POSIX;
// otherwise, or where that is refused, MoveFileEx(MOVEFILE_REPLACE_EXISTING), and `durable`
// also waits for the move to reach the disk.
void replace_file(const std::filesystem::path& from, const std::filesystem::path& to, bool durable);
// Removes the file (or symbolic link) at `path`, or throws and leaves it as it was; a missing
// file is not an error. A POSIX-semantics delete first, so the name is free at once and other
// handles (open_file shares for delete) keep reading. Where that is refused (FAT, exFAT, older
// Windows), the file is opened exclusively, so the delete is refused while another reader or
// writer holds it; otherwise it is renamed to a temporary name beside it (see
// removal_leftover) and deleted there, so the name is free at once even while a handle that
// only reads attributes is still open. If that delete then fails, the file is renamed back; if
// its name was taken meanwhile, the error names the temporary path where the file was left.
void remove_file(const std::filesystem::path& path);
int fstat(int fd, FileStat& out);
const std::uint8_t* map_read(int fd, std::size_t size);
void unmap(const std::uint8_t* data, std::size_t size);
// No-op on Windows.
inline void advise_willneed(const std::uint8_t*, std::int64_t, std::int64_t) {}
// LockFileEx over the whole file. Windows locks are mandatory: lock only dedicated
// lock files or files only the holder reads and writes.
int lock_exclusive(int fd, bool wait);
std::string make_temp_directory(std::string pattern);
long process_id();

#else

// open(2) with close-on-exec.
inline int open_file(const std::filesystem::path& path, int flags, int mode = 0644)
{
    return ::open(path.c_str(), flags | O_CLOEXEC, mode);
}

// pread(2): up to n bytes at offset, 0 at end of file.
inline std::int64_t pread(int fd, void* buffer, std::size_t n, std::int64_t offset)
{
    return ::pread(fd, buffer, n, static_cast<off_t>(offset));
}

// A descriptor for reading the same file from its start. dup(2) shares the file
// offset with `fd`.
inline int reopen_read(int fd)
{
    const int copy = ::dup(fd);
    if (copy >= 0) ::lseek(copy, 0, SEEK_SET);
    return copy;
}

inline int fsync(int fd) { return ::fsync(fd); }

// Makes a rename in `directory` durable; throws std::system_error.
inline void sync_directory(const std::filesystem::path& directory, const std::string& what)
{
    const int dir = ::open(directory.c_str(), O_RDONLY | O_DIRECTORY | O_CLOEXEC);
    if (dir < 0 || ::fsync(dir)) {
        const int error = errno;
        if (dir >= 0) ::close(dir);
        throw std::system_error(error, std::generic_category(), "fsync directory of " + what);
    }
    ::close(dir);
}

// Renames `from` over `to`, replacing it atomically if it exists; throws
// std::filesystem::filesystem_error. Callers wanting durability sync the directory.
inline void replace_file(const std::filesystem::path& from, const std::filesystem::path& to, bool /*durable*/)
{
    std::filesystem::rename(from, to);
}

// Unlinks `path`; a missing file is not an error. Open handles keep reading the old file.
inline void remove_file(const std::filesystem::path& path)
{
    std::filesystem::remove(path);
}

inline int fstat(int fd, FileStat& out)
{
    struct stat st{};
    if (::fstat(fd, &st) != 0) return -1;
#if defined(__APPLE__)
    out.modified = {static_cast<std::int64_t>(st.st_mtimespec.tv_sec), static_cast<std::int64_t>(st.st_mtimespec.tv_nsec)};
    out.changed = {static_cast<std::int64_t>(st.st_ctimespec.tv_sec), static_cast<std::int64_t>(st.st_ctimespec.tv_nsec)};
#else
    out.modified = {static_cast<std::int64_t>(st.st_mtim.tv_sec), static_cast<std::int64_t>(st.st_mtim.tv_nsec)};
    out.changed = {static_cast<std::int64_t>(st.st_ctim.tv_sec), static_cast<std::int64_t>(st.st_ctim.tv_nsec)};
#endif
    out.size = static_cast<std::int64_t>(st.st_size);
    out.regular = S_ISREG(st.st_mode);
    out.directory = S_ISDIR(st.st_mode);
    out.device = static_cast<std::uint64_t>(st.st_dev);
    out.inode = static_cast<std::uint64_t>(st.st_ino);
    return 0;
}

// A read-only shared mapping of the first `size` bytes of `fd`; nullptr on failure.
inline const std::uint8_t* map_read(int fd, std::size_t size)
{
    void* view = ::mmap(nullptr, size, PROT_READ, MAP_SHARED, fd, 0);
    return view == MAP_FAILED ? nullptr : static_cast<const std::uint8_t*>(view);
}

inline void unmap(const std::uint8_t* data, std::size_t size) { ::munmap(const_cast<std::uint8_t*>(data), size); }

// Hints that bytes [first, first + length) of a mapping are read soon.
inline void advise_willneed(const std::uint8_t* mapping, std::int64_t first, std::int64_t length)
{
    const std::int64_t page = ::sysconf(_SC_PAGESIZE);
    const std::int64_t aligned = first / page * page;
    ::madvise(const_cast<std::uint8_t*>(mapping) + aligned, static_cast<std::size_t>(first + length - aligned),
              MADV_WILLNEED);
}

// An exclusive whole-file lock, released when the descriptor closes (flock(2)).
// Without `wait`, fails with EWOULDBLOCK while another descriptor holds it.
inline int lock_exclusive(int fd, bool wait) { return ::flock(fd, LOCK_EX | (wait ? 0 : LOCK_NB)); }

// mkdtemp(3): creates a new directory named `pattern` with its trailing XXXXXX
// replaced, and returns its name. Throws std::system_error.
inline std::string make_temp_directory(std::string pattern)
{
    if (!::mkdtemp(pattern.data())) throw std::system_error(errno, std::generic_category(), "mkdtemp");
    return pattern;
}

inline long process_id() { return static_cast<long>(::getpid()); }

#endif

}  // namespace vcr::platform
