#pragma once
#include <cstddef>
#include <optional>

namespace vc::objects {
// SQLite's process-wide configuration, applied once before SQLite initializes.
//
// Memory statistics are off by default: with them on, every SQLite allocation
// and free takes one process-wide mutex, which serializes parallel readers.
// They are for debugging and profiling only: pass memoryStatistics=true here,
// or set VC_SQLITE_MEMORY_STATISTICS=1. The first store connection applies the
// default when the application configured nothing.
//
// An explicit call must come before SQLite initializes (any connection); it
// never opens, closes or reconfigures connections, changes stored data, or
// alters read checks. A call that asks for nothing after the runtime was
// configured is a no-op.
void configureSqliteRuntime(std::optional<bool> memoryStatistics = {},
                            std::size_t pageCacheBulkBytes = 0);
// The default above, once per process; every connection open calls it.
void applySqliteRuntimeDefaults();
}
