// One store, open in this program while another one writes to it and exits, as VC3D's store is
// while vc_grow_seg_from_seed saves a patch. The other program is this test, started with arguments.
#include "TestSupport.hpp"
#include "vc_object_store/objects/ObjectStore.hpp"
#include <cstdlib>
#include <iostream>
#include <vector>

using namespace vc::objects;

namespace {
void addNote(ObjectStore& store, const std::string& uuid)
{
    auto txn = store.write();
    ObjectRecord record;
    record.uuid = uuid;
    record.kind = "note";
    store.upsertObject(txn, record);
    txn.commit();
}

void requireAll(const ObjectStore& store, const std::vector<std::string>& uuids, const char* message)
{
    const auto read = store.read();
    const LocalStoreReader reader(store, read);
    for (const auto& uuid : uuids) require(reader.currentObject(uuid).has_value(), message);
}
} // namespace

int main(int argc, char** argv) try
{
    OpenOptions options;
    options.author = "two-programs-test";
    if (argc == 3) {
        auto store = ObjectStore::open(argv[1], options);
        addNote(store, argv[2]);
        return 0;
    }

    TemporaryDirectory directory;
    const auto path = directory.path / "shared.vcobj";
    std::vector<std::string> written;
    {
        auto store = ObjectStore::create(path, options);
        for (int round = 0; round < 3; ++round) {
            written.push_back(util::newUuid());
            addNote(store, written.back());
            requireAll(store, written, "the open store lost a write");
            written.push_back(util::newUuid());
            const auto other = '"' + std::string(argv[0]) + "\" \"" + path.string() + "\" " + written.back();
            require(std::system(other.c_str()) == 0, "the other program could not write");
            requireAll(store, written, "the open store misses what the other program wrote");
        }
    }
    const auto store = ObjectStore::open(path, OpenOptions{.readOnly = true});
    requireAll(store, written, "a write is gone after both programs closed the store");
    std::cout << "store shared by two programs ok\n";
    return 0;
} catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
}
