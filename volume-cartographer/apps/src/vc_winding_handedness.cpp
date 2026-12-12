// vc_winding_handedness: show or state the scroll's winding direction on a
// store's umbilicus.
//
//   vc_winding_handedness <store.vcobj> [--volume <id>]
//       print what the umbilicus of the volume states and who stated it
//   vc_winding_handedness <store.vcobj> [--volume <id>] --set catalog
//       look the direction up in the open-data catalog (its orientation of
//       the volume) and keep it in the store
//   vc_winding_handedness <store.vcobj> [--volume <id>] --set +1|-1
//       state it by hand, for a volume the catalog does not orient
//   vc_winding_handedness <store.vcobj> --base <store.vcobj> [--base ...] --volume <id> --import <umbilicus file> --set ...
//       for stores that cannot take it (published, packed): a new store over
//       them as its bases, holding an umbilicus record of the volume (the file,
//       in the volume's voxels, as its provenance; no points) with the direction
//
// +1: the winding index grows with atan2(dy, dx) about the umbilicus; -1:
// against it. --volume may be left out when the store holds one umbilicus.
#include <vc_object_store/objects/ObjectCollection.hpp>
#include <vc_object_store/objects/ObjectStore.hpp>
#include <vc_object_store/Uuid.hpp>
#include <vc_object_store/objects/GeometryCoordinates.hpp>
#include <vc_object_store/objects/UmbilicusFile.hpp>
#include <vc_object_store/objects/StoreReader.hpp>
#include <vc_object_store/objects/VolumeUmbilicus.hpp>
#include <vc_reader/catalog.hpp>

#include <nlohmann/json.hpp>

#include <filesystem>
#include <iostream>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using Json = nlohmann::json;

std::string declaredVolume(const vc::objects::ObjectRecord& record)
{
    const auto meta = Json::parse(record.meta.empty() ? std::string("{}") : record.meta, nullptr, false);
    if (!meta.is_object()) return {};
    const auto coordinates = meta.find("coordinates");
    if (coordinates == meta.end() || !coordinates->is_object()) return {};
    return coordinates->value("volume_uuid", std::string{});
}

int run(const std::vector<std::string>& args)
{
    std::string path, volume, set, import;
    std::vector<std::filesystem::path> bases;
    for (std::size_t i = 0; i < args.size(); ++i) {
        if (args[i] == "--volume" && i + 1 < args.size()) volume = args[++i];
        else if (args[i] == "--set" && i + 1 < args.size()) set = args[++i];
        else if (args[i] == "--base" && i + 1 < args.size()) bases.push_back(args[++i]);
        else if (args[i] == "--import" && i + 1 < args.size()) import = args[++i];
        else if (path.empty() && !args[i].starts_with("--")) path = args[i];
        else throw std::invalid_argument("unexpected argument " + args[i]);
    }
    if (path.empty()) throw std::invalid_argument("usage: vc_winding_handedness <store.vcobj> [--volume <id>] [--set catalog|+1|-1]");
    if (!set.empty() && set != "catalog" && set != "+1" && set != "1" && set != "-1")
        throw std::invalid_argument("--set takes catalog, +1 or -1");

    vc::objects::OpenOptions options;
    options.readOnly = set.empty();
    options.author = "vc_winding_handedness";
    if (!bases.empty()) {
        if (volume.empty() || import.empty() || set.empty()) throw std::invalid_argument("--base needs --volume, --import and --set");
        if (std::filesystem::exists(path)) throw std::runtime_error(path + " exists: --base makes a new store");
        if (set == "catalog") throw std::invalid_argument("--base states the direction by hand: --set +1 or -1");
        const auto file = vc::objects::readUmbilicusFile(import);
        if (!file.metadataErrors.empty()) throw std::runtime_error("umbilicus metadata: " + file.metadataErrors.front());
        // The record alone, its coordinates and direction (no points: a store over a packed base has no edge index, which
        // a geometry write needs; consumers such as the fiber cache read the points from the file).
        auto collection = vc::objects::ObjectCollection::create(path, bases, options);
        auto txn = collection.write();
        vc::objects::ObjectRecord record;
        record.uuid = vc::objects::util::newUuid();
        record.kind = "umbilicus";
        record.name = "umbilicus";
        record.meta = Json{{"coordinates", vc::objects::volumeCoordinates(volume, 1.)}, {"provenance", {{"imported_from", import}}},
                           {vc::objects::kWindingHandednessMetaKey, set == "-1" ? -1 : 1},
                           {vc::objects::kWindingHandednessSourceMetaKey, "manual"}}.dump();
        (void)collection.upsertObject(txn, record);
        txn.commit();
        Json baseNames = Json::array();
        for (const auto& b : bases) baseNames.push_back(b.string());
        std::cout << Json{{"store", path}, {"bases", baseNames}, {"volume", volume}, {"umbilicus", record.uuid}, {"winding_handedness", set == "-1" ? -1 : 1},
                          {"source", "manual"}}.dump() << '\n';
        return 0;
    }
    if (!import.empty()) throw std::invalid_argument("--import only with --base");
    auto store = vc::objects::ObjectStore::open(path, options);
    const auto umbilicusOf = [&]() {
        const auto txn = store.read();
        const vc::objects::LocalStoreReader reader(store, txn);
        std::vector<vc::objects::ObjectRecord> records;
        if (volume.empty()) {
            vc::objects::ObjectSelection selection;
            selection.kind = "umbilicus";
            records = reader.selectObjects(selection);
        } else {
            records = vc::objects::volumeUmbilici(reader, volume);
        }
        if (records.empty()) throw std::runtime_error(volume.empty() ? "the store holds no umbilicus" : "no umbilicus maps to volume " + volume);
        if (records.size() > 1)
            throw std::runtime_error(volume.empty() ? "the store holds several umbilici: name the volume with --volume"
                                                    : "several umbilici map to volume " + volume);
        return records.front();
    };
    auto record = umbilicusOf();
    if (volume.empty()) volume = declaredVolume(record);
    if (!set.empty()) {
        int handedness = 0;
        std::string source = "manual";
        if (set == "catalog") {
            if (volume.empty()) throw std::runtime_error("the umbilicus declares no volume: name it with --volume");
            std::tie(handedness, source) = vcr::catalog::catalogVolumeWindingHandedness(volume);
        } else {
            handedness = set == "-1" ? -1 : 1;
        }
        auto txn = store.write();
        vc::objects::setUmbilicusWindingHandedness(store, txn, record, handedness, source);
        txn.commit();
        record = umbilicusOf();
    }
    const auto stated = vc::objects::umbilicusWindingHandedness(record);
    Json out{{"store", path}, {"volume", volume}, {"umbilicus", record.name.empty() ? record.uuid : record.name},
             {"winding_handedness", stated ? Json(*stated) : Json()},
             {"source", vc::objects::umbilicusWindingHandednessSource(record)}};
    std::cout << out.dump() << '\n';
    return 0;
}
} // namespace

int main(int argc, char** argv)
{
    try {
        return run(std::vector<std::string>(argv + 1, argv + argc));
    } catch (const std::exception& problem) {
        std::cerr << "vc_winding_handedness: " << problem.what() << '\n';
        return 1;
    }
}
