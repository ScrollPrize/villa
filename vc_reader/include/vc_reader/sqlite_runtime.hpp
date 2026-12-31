#pragma once
#include <sqlite3.h>

#include <cstdlib>
#include <cstring>
#include <mutex>

namespace vcr {
// SQLite's process-wide default for every SQLite user here (the disk cache, the
// object store), applied before each one's first connection: memory statistics
// off. With them on, every SQLite allocation and free takes one process-wide
// mutex, which serializes parallel readers. VC_SQLITE_MEMORY_STATISTICS=1 turns
// them on for debugging and profiling. Configuring does not initialize SQLite;
// once something has initialized it, its configuration stands.
inline bool sqliteMemoryStatisticsRequested()
{
    const char* value = std::getenv("VC_SQLITE_MEMORY_STATISTICS");
    return value && std::strcmp(value, "1") == 0;
}
// Consumed by the default below, or by an explicit configuration (the object
// store's configureSqliteRuntime), which the default then leaves alone.
inline std::once_flag& sqliteRuntimeConfigured()
{
    static std::once_flag once;
    return once;
}
inline void applySqliteRuntimeDefaults()
{
    std::call_once(sqliteRuntimeConfigured(),
                   [] { sqlite3_config(SQLITE_CONFIG_MEMSTATUS, int(sqliteMemoryStatisticsRequested())); });
}
}  // namespace vcr
