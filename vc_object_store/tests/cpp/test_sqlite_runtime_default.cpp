// Without any configuration, the first store connection turns SQLite's memory
// statistics off (their process-wide mutex serializes parallel readers).
#include "TestSupport.hpp"
#include "vc_object_store/objects/ObjectStore.hpp"
#include <sqlite3.h>

int main()
{
    TemporaryDirectory dir;
    auto store = vc::objects::ObjectStore::create(dir.path / "default.vcobj", vc::objects::OpenOptions{.author = "runtime-test"});
    int current = 0, peak = 0;
    require(sqlite3_status(SQLITE_STATUS_MEMORY_USED, &current, &peak, 0) == SQLITE_OK && current == 0 && peak == 0,
            "a store connection leaves SQLite memory statistics off by default");
    return 0;
}
