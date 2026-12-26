#pragma once

// Anonymous, lazily committed pages on POSIX and Windows.

#include <cstddef>

namespace vc::pages {

// Current process id (getpid / _getpid).
int pid();

// Zero-initialised anonymous pages (MAP_ANONYMOUS / VirtualAlloc). Pages only
// become resident on first touch. Throws std::bad_alloc on failure.
void* anonAlloc(std::size_t bytes);
void anonFree(void* ptr, std::size_t bytes) noexcept;

// The same for memory of which only parts are used: each part is committed
// before it is touched (again is fine). Windows counts the committed bytes
// against memory and the page file, touched or not; on POSIX untouched pages
// cost nothing and committing does nothing.
void* anonReserve(std::size_t bytes);
void anonCommit(void* ptr, std::size_t bytes);

}  // namespace vc::pages
