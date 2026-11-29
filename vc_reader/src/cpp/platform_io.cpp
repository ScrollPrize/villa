// Windows definitions of the file primitives in platform_io.hpp. POSIX ones are
// inline in the header, so this file is empty there.
#ifdef _WIN32

#include "platform_io.hpp"

#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <io.h>
#include <process.h>

#include <algorithm>
#include <cstring>
#include <random>
#include <vector>

#ifndef O_ACCMODE  // not in the Microsoft <fcntl.h>
#define O_ACCMODE (O_RDONLY | O_WRONLY | O_RDWR)
#endif

namespace vcr::platform {
namespace {
int errno_from(DWORD error)
{
    switch (error) {
    case ERROR_FILE_NOT_FOUND:
    case ERROR_PATH_NOT_FOUND:
    case ERROR_INVALID_NAME:
    case ERROR_BAD_NETPATH:
        return ENOENT;
    case ERROR_ACCESS_DENIED:
        return EACCES;
    case ERROR_FILE_EXISTS:
    case ERROR_ALREADY_EXISTS:
        return EEXIST;
    case ERROR_SHARING_VIOLATION:
        return EBUSY;
    case ERROR_LOCK_VIOLATION:
    case ERROR_IO_PENDING:
        return EWOULDBLOCK;
    case ERROR_TOO_MANY_OPEN_FILES:
        return EMFILE;
    case ERROR_DISK_FULL:
    case ERROR_HANDLE_DISK_FULL:
        return ENOSPC;
    case ERROR_DIRECTORY:
        return ENOTDIR;
    case ERROR_NOT_ENOUGH_MEMORY:
    case ERROR_OUTOFMEMORY:
        return ENOMEM;
    case ERROR_INVALID_HANDLE:
        return EBADF;
    default:
        return EIO;
    }
}

HANDLE os_handle(int fd) { return reinterpret_cast<HANDLE>(::_get_osfhandle(fd)); }

constexpr DWORD kShareAll = FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE;

// A CRT descriptor owning `handle`; closes the handle if none is available.
int adopt(HANDLE handle, int flags)
{
    const int fd = ::_open_osfhandle(reinterpret_cast<intptr_t>(handle), flags | _O_NOINHERIT);
    if (fd < 0) {
        ::CloseHandle(handle);
        errno = EMFILE;
    }
    return fd;
}
}  // namespace

int open_file(const std::filesystem::path& path, int flags, int /*mode*/)
{
    DWORD access = GENERIC_READ;
    if ((flags & O_ACCMODE) == O_WRONLY) access = GENERIC_WRITE;
    else if ((flags & O_ACCMODE) == O_RDWR) access = GENERIC_READ | GENERIC_WRITE;
    DWORD disposition = OPEN_EXISTING;
    if ((flags & O_CREAT) && (flags & O_EXCL)) disposition = CREATE_NEW;
    else if ((flags & O_CREAT) && (flags & O_TRUNC)) disposition = CREATE_ALWAYS;
    else if (flags & O_CREAT) disposition = OPEN_ALWAYS;
    else if (flags & O_TRUNC) disposition = TRUNCATE_EXISTING;
    const HANDLE handle = ::CreateFileW(path.c_str(), access, kShareAll, nullptr, disposition, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (handle == INVALID_HANDLE_VALUE) {
        errno = errno_from(::GetLastError());
        return -1;
    }
    return adopt(handle, flags & (O_ACCMODE | O_APPEND));
}

std::int64_t pread(int fd, void* buffer, std::size_t n, std::int64_t offset)
{
    OVERLAPPED at{};
    at.Offset = static_cast<DWORD>(static_cast<std::uint64_t>(offset));
    at.OffsetHigh = static_cast<DWORD>(static_cast<std::uint64_t>(offset) >> 32);
    DWORD got = 0;
    const DWORD want = static_cast<DWORD>(std::min<std::size_t>(n, std::size_t(1) << 30));
    if (!::ReadFile(os_handle(fd), buffer, want, &got, &at)) {
        const DWORD error = ::GetLastError();
        if (error == ERROR_HANDLE_EOF) return 0;
        errno = errno_from(error);
        return -1;
    }
    return got;
}

int reopen_read(int fd)
{
    const HANDLE handle = ::ReOpenFile(os_handle(fd), GENERIC_READ, kShareAll, 0);
    if (handle == INVALID_HANDLE_VALUE) {
        errno = errno_from(::GetLastError());
        return -1;
    }
    return adopt(handle, _O_RDONLY);
}

int fsync(int fd) { return ::_commit(fd); }

void sync_directory(const std::filesystem::path&, const std::string&) {}

namespace {
// FILE_RENAME_INFO_EX, declared here because older MinGW headers lack it.
struct RenameInfoEx {
    DWORD flags;
    HANDLE root;
    DWORD nameBytes;
    WCHAR name[1];
};
constexpr DWORD kReplaceIfExists = 0x1, kPosixSemantics = 0x2;
constexpr FILE_INFO_BY_HANDLE_CLASS kFileRenameInfoEx = static_cast<FILE_INFO_BY_HANDLE_CLASS>(22);

// Renames `from` over `to` with POSIX semantics: the name changes at once and a handle
// open on the old `to` (shared for delete) keeps reading the old file. Needs Windows 10 1607
// and NTFS; returns false where unsupported or refused, and the caller falls back.
bool replace_posix(const std::filesystem::path& from, const std::filesystem::path& to)
{
    const HANDLE source = ::CreateFileW(from.c_str(), DELETE | SYNCHRONIZE, kShareAll, nullptr, OPEN_EXISTING,
                                        FILE_ATTRIBUTE_NORMAL, nullptr);
    if (source == INVALID_HANDLE_VALUE) return false;
    std::error_code ignored;
    // A path with no verbatim form (device, drive-relative) is left to the MoveFileEx fallback.
    const std::wstring target = verbatim_path(std::filesystem::absolute(to, ignored).wstring());
    if (target.empty()) { ::CloseHandle(source); return false; }
    std::vector<char> raw(sizeof(RenameInfoEx) + target.size() * sizeof(WCHAR));
    auto* info = reinterpret_cast<RenameInfoEx*>(raw.data());
    info->flags = kReplaceIfExists | kPosixSemantics;
    info->root = nullptr;
    info->nameBytes = static_cast<DWORD>(target.size() * sizeof(WCHAR));
    std::memcpy(info->name, target.c_str(), target.size() * sizeof(WCHAR));
    const bool done = ::SetFileInformationByHandle(source, kFileRenameInfoEx, info, static_cast<DWORD>(raw.size())) != 0;
    ::CloseHandle(source);
    return done;
}
}  // namespace

void replace_file(const std::filesystem::path& from, const std::filesystem::path& to, bool durable)
{
    // A durable replace keeps MoveFileEx: only it can wait for the move to reach the disk.
    if (!durable && replace_posix(from, to)) return;
    const DWORD flags = MOVEFILE_REPLACE_EXISTING | (durable ? MOVEFILE_WRITE_THROUGH : 0);
    if (!::MoveFileExW(from.c_str(), to.c_str(), flags)) {
        const std::error_code error(static_cast<int>(::GetLastError()), std::system_category());
        throw std::filesystem::filesystem_error("cannot replace file", from, to, error);
    }
}

namespace {
// FILE_DISPOSITION_INFO_EX, declared here because older MinGW headers lack it.
struct DispositionInfoEx {
    DWORD flags;
};
constexpr DWORD kDispositionDelete = 0x1, kDispositionPosixSemantics = 0x2;
constexpr FILE_INFO_BY_HANDLE_CLASS kFileDispositionInfoEx = static_cast<FILE_INFO_BY_HANDLE_CLASS>(21);

[[noreturn]] void remove_failed(const std::filesystem::path& path, DWORD error)
{
    throw std::filesystem::filesystem_error("cannot remove file", path,
                                            std::error_code(static_cast<int>(error), std::system_category()));
}
}  // namespace

void remove_file(const std::filesystem::path& path)
{
    // FILE_FLAG_OPEN_REPARSE_POINT: a symbolic link is removed itself, as by std::filesystem::remove.
    HANDLE handle = ::CreateFileW(path.c_str(), DELETE | SYNCHRONIZE, kShareAll, nullptr, OPEN_EXISTING,
                                  FILE_ATTRIBUTE_NORMAL | FILE_FLAG_OPEN_REPARSE_POINT, nullptr);
    if (handle == INVALID_HANDLE_VALUE) {
        const DWORD error = ::GetLastError();
        if (error == ERROR_FILE_NOT_FOUND || error == ERROR_PATH_NOT_FOUND) return;
        remove_failed(path, error);
    }
    DispositionInfoEx posix{kDispositionDelete | kDispositionPosixSemantics};
    const bool removed = ::SetFileInformationByHandle(handle, kFileDispositionInfoEx, &posix, sizeof posix) != 0;
    ::CloseHandle(handle);
    if (removed) return;
    // No POSIX delete here (FAT, exFAT, older Windows). An ordinary delete of a file another
    // handle holds would leave the name pending; an exclusive open is refused while a handle with
    // data or delete access is open, and with none the name is gone when this handle closes. A
    // handle that only reads attributes does not block the open and can still hold the name briefly.
    handle = ::CreateFileW(path.c_str(), DELETE | SYNCHRONIZE, 0, nullptr, OPEN_EXISTING,
                           FILE_ATTRIBUTE_NORMAL | FILE_FLAG_OPEN_REPARSE_POINT, nullptr);
    if (handle == INVALID_HANDLE_VALUE) remove_failed(path, ::GetLastError());
    FILE_DISPOSITION_INFO legacy{TRUE};
    const bool deleted = ::SetFileInformationByHandle(handle, FileDispositionInfo, &legacy, sizeof legacy) != 0;
    const DWORD error = deleted ? 0 : ::GetLastError();
    ::CloseHandle(handle);
    if (!deleted) remove_failed(path, error);
}

int fstat(int fd, FileStat& out)
{
    struct _stat64 st{};
    if (::_fstat64(fd, &st) != 0) return -1;
    out.size = static_cast<std::int64_t>(st.st_size);
    out.regular = (st.st_mode & _S_IFMT) == _S_IFREG;
    out.directory = (st.st_mode & _S_IFMT) == _S_IFDIR;
    out.device = static_cast<std::uint64_t>(st.st_dev);
    out.inode = static_cast<std::uint64_t>(st.st_ino);
    out.modified = {static_cast<std::int64_t>(st.st_mtime), 0};
    out.changed = {static_cast<std::int64_t>(st.st_ctime), 0};
    return 0;
}

const std::uint8_t* map_read(int fd, std::size_t size)
{
    const HANDLE mapping = ::CreateFileMappingW(os_handle(fd), nullptr, PAGE_READONLY, 0, 0, nullptr);
    if (!mapping) {
        errno = errno_from(::GetLastError());
        return nullptr;
    }
    void* view = ::MapViewOfFile(mapping, FILE_MAP_READ, 0, 0, size);
    const DWORD error = ::GetLastError();
    ::CloseHandle(mapping);  // the view keeps the mapping alive
    if (!view) errno = errno_from(error);
    return static_cast<const std::uint8_t*>(view);
}

void unmap(const std::uint8_t* data, std::size_t) { ::UnmapViewOfFile(data); }

int lock_exclusive(int fd, bool wait)
{
    OVERLAPPED whole{};
    const DWORD flags = LOCKFILE_EXCLUSIVE_LOCK | (wait ? 0 : LOCKFILE_FAIL_IMMEDIATELY);
    if (::LockFileEx(os_handle(fd), flags, 0, MAXDWORD, MAXDWORD, &whole)) return 0;
    errno = errno_from(::GetLastError());
    return -1;
}

std::string make_temp_directory(std::string pattern)
{
    static constexpr char letters[] = "abcdefghijklmnopqrstuvwxyz0123456789";
    if (pattern.size() < 6 || pattern.compare(pattern.size() - 6, 6, "XXXXXX") != 0)
        throw std::system_error(EINVAL, std::generic_category(), "mkdtemp " + pattern);
    std::random_device random;
    for (int attempt = 0; attempt < 100; ++attempt) {
        for (std::size_t i = pattern.size() - 6; i < pattern.size(); ++i)
            pattern[i] = letters[random() % (sizeof letters - 1)];
        std::error_code error;
        if (std::filesystem::create_directory(utf8Path(pattern), error)) return pattern;
        if (error) throw std::system_error(error, "mkdtemp " + pattern);
    }
    throw std::system_error(EEXIST, std::generic_category(), "mkdtemp " + pattern);
}

long process_id() { return static_cast<long>(::_getpid()); }

}  // namespace vcr::platform

#endif
