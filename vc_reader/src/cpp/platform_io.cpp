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
#include <atomic>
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

// Renames the file open as `handle` (with DELETE access) to the full path `target`. FileRenameInfo
// has the same layout, its first field read as ReplaceIfExists.
bool rename_handle(HANDLE handle, const std::wstring& target, DWORD flags, FILE_INFO_BY_HANDLE_CLASS kind)
{
    std::vector<char> raw(sizeof(RenameInfoEx) + target.size() * sizeof(WCHAR));
    auto* info = reinterpret_cast<RenameInfoEx*>(raw.data());
    info->flags = flags;
    info->root = nullptr;
    info->nameBytes = static_cast<DWORD>(target.size() * sizeof(WCHAR));
    std::memcpy(info->name, target.c_str(), target.size() * sizeof(WCHAR));
    return ::SetFileInformationByHandle(handle, kind, info, static_cast<DWORD>(raw.size())) != 0;
}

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
    const bool done = rename_handle(source, target, kReplaceIfExists | kPosixSemantics, kFileRenameInfoEx);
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

constexpr wchar_t kRemovalMark[] = L".removing-";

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
    // handle holds leaves the name taken until that handle closes. An exclusive open is refused
    // while a handle with data or delete access is open. A handle that only reads attributes does
    // not block that open, so once the delete is accepted the file is renamed to a temporary
    // dot-prefixed name beside it: the name is free at once, and the file goes when the last
    // handle closes. Deleting before renaming means a refused delete never moves the file.
    handle = ::CreateFileW(path.c_str(), DELETE | SYNCHRONIZE, 0, nullptr, OPEN_EXISTING,
                           FILE_ATTRIBUTE_NORMAL | FILE_FLAG_OPEN_REPARSE_POINT, nullptr);
    if (handle == INVALID_HANDLE_VALUE) remove_failed(path, ::GetLastError());
    FILE_DISPOSITION_INFO legacy{TRUE};
    if (!::SetFileInformationByHandle(handle, FileDispositionInfo, &legacy, sizeof legacy)) {
        const DWORD error = ::GetLastError();
        ::CloseHandle(handle);
        remove_failed(path, error);
    }
    static std::atomic<unsigned long> removals{0};
    std::error_code ignored;
    const auto full = std::filesystem::absolute(path, ignored);
    const auto temporary = full.parent_path() / (L"." + full.filename().wstring() + kRemovalMark +
                                                 std::to_wstring(::GetCurrentProcessId()) + L"-" +
                                                 std::to_wstring(++removals));
    const std::wstring hidden = verbatim_path(temporary.wstring());
    if (hidden.empty() || !rename_handle(handle, hidden, 0, FileRenameInfo)) {
        const DWORD error = hidden.empty() ? ERROR_INVALID_NAME : ::GetLastError();
        legacy.DeleteFile = FALSE;
        ::SetFileInformationByHandle(handle, FileDispositionInfo, &legacy, sizeof legacy);
        ::CloseHandle(handle);
        remove_failed(path, error);
    }
    ::CloseHandle(handle);
}

bool removal_pending(const std::filesystem::path& path)
{
    const auto name = path.filename().wstring();
    if (name.size() < 2 || name[0] != L'.' || name.find(kRemovalMark) == std::wstring::npos) return false;
    const HANDLE handle = ::CreateFileW(path.c_str(), FILE_READ_ATTRIBUTES, kShareAll, nullptr, OPEN_EXISTING,
                                        FILE_FLAG_OPEN_REPARSE_POINT, nullptr);
    if (handle == INVALID_HANDLE_VALUE) return ::GetLastError() == ERROR_ACCESS_DENIED;  // as for a deleted file
    ::CloseHandle(handle);
    return false;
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
