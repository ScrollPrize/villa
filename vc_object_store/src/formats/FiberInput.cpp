#include "formats/GeometryInput.hpp"
#include "vc_object_store/objects/FiberJson.hpp"
#include "vc_object_store/Uuid.hpp"
#include <map>
#include <set>
namespace vc::objects::formats {
namespace {
// A fiber file without a UUID (as VC3D wrote before fibers had identities) is
// named from its file name, so every import of that file, and every branch
// that names it by file, resolves to the same fiber, unless the options require
// source UUIDs. With a namespace its key is instead its stem, which is also how
// version-3 branches name their targets.
nlohmann::json fiberIdentity(nlohmann::json root, const std::filesystem::path& path,
    const SourceIngestOptions& options)
{
    const auto& uuidNamespace = options.uuidNamespace;
    if (!uuidNamespace && !root.contains("uuid")) {
        if (options.requireSourceUuids)
            throw std::runtime_error("fiber has no UUID; import it with a UUID namespace: " + path.string());
        root["uuid"] = util::nameUuid("vc3d_fiber/" + path.filename().string());
    } else
        deriveSourceUuid(root, "fiber", path.stem().string(), uuidNamespace);
    root["uuid"] = util::canonicalUuid(root.at("uuid").get<std::string>());
    return root;
}
std::string fileUuid(const nlohmann::json& root, const std::filesystem::path& path,
    const SourceIngestOptions& options)
{
    return fiberIdentity(root, path, options).at("uuid").get<std::string>();
}

// The name a file has on disk. A case-insensitive volume opens it under other
// spellings too, and a name-based identity must not depend on which one was used.
// A name that matches a directory entry exactly, or no file at all, is returned as is;
// a spelling that cannot be traced to one entry is refused.
std::filesystem::path onDisk(const std::filesystem::path& path,
    std::map<std::filesystem::path, std::set<std::filesystem::path>>& listings)
{
    namespace fs = std::filesystem;
    std::error_code ec;
    if (!fs::exists(path, ec)) return path;
    const auto directory = fs::absolute(path).parent_path();
    auto [names, fresh] = listings.try_emplace(directory);
    if (fresh)
        for (fs::directory_iterator it(directory, ec), end; !ec && it != end; it.increment(ec))
            names->second.insert(it->path().filename());
    if (names->second.empty() || names->second.contains(path.filename())) return path;
    std::vector<fs::path> matches;
    for (const auto& name : names->second)
        if (fs::equivalent(directory / name, path, ec)) matches.push_back(name);
    if (matches.size() != 1)
        throw std::runtime_error("fiber file is named differently on disk; use its exact name: " + path.string());
    return path.parent_path() / matches.front();
}

Prepared fiberDocument(const nlohmann::json& root, const std::filesystem::path& path,
    const SourceIngestOptions& options = {})
{
    auto result = decodeFiberJson(fiberIdentity(root, path, options).dump());
    if (result.object.name.empty()) result.object.name = path.stem().string();
    result.object.storageKind = "file";
    result.object.storageRef = std::filesystem::absolute(path).lexically_normal().string();
    return result;
}
}
Prepared fiber(const std::filesystem::path& path) { return fiberDocument(readJson(path), path); }

std::vector<Prepared> fibers(const std::filesystem::path& path, const std::vector<std::string>& available,
    const SourceIngestOptions& options)
{
    const auto& uuidNamespace = options.uuidNamespace;
    namespace fs = std::filesystem;
    using Json = nlohmann::json;
    std::set<std::string> existing, incoming;
    for (const auto& uuid : available) existing.insert(util::canonicalUuid(uuid));
    std::vector<Prepared> batch;
    size_t embedded = 0; // leading documents that came inside a collection
    std::map<fs::path, std::set<fs::path>> listings;
    const auto add = [&](const Json& document, const fs::path& source) {
        auto decoded = fiberDocument(document, source, options);
        if (!incoming.insert(decoded.object.uuid).second) throw std::runtime_error("duplicate fiber UUID in import");
        batch.push_back(std::move(decoded));
    };
    const auto read = [&](const fs::path& given) {
        const auto source = onDisk(given, listings);
        const auto root = readJson(source);
        if (root.is_object() && root.value("type", "") == "vc3d_fiber") add(root, source);
        else {
            if (!root.is_object() || root.value("type", "") != "vc3d_fiber_collection" || root.value("version", 0) != 1 ||
                !root.at("point_collections").is_array()) throw std::runtime_error("expected fiber JSON or fiber collection");
            for (const auto& document : root.at("point_collections"))
                add(document, source.parent_path() / (util::canonicalUuid(document.at("uuid").get<std::string>()) + ".json"));
            embedded = batch.size();
        }
    };
    if (fs::is_directory(path)) {
        std::vector<fs::path> files;
        for (const auto& entry : fs::directory_iterator(path))
            if (entry.is_regular_file() && entry.path().extension() == ".json") files.push_back(entry.path());
        std::sort(files.begin(), files.end());
        for (const auto& file : files) {
            const auto root = readJson(file);
            if (root.is_object() && root.value("type", "") == "vc3d_fiber") add(root, file);
        }
    } else read(path);
    if (batch.empty()) throw std::runtime_error("no fibers were found");
    // Versions 1 and 3 name branch targets only by file; they resolve through the peer file's UUID.
    // So do the version-4 files VC3D saved before the store, whose branches have a branch_file but
    // no target_uuid. Inside a collection branch_file names no file, so target_uuid stays required.
    // Reciprocal declarations are reconciled by the relationship importer.
    std::map<fs::path, std::string> fileUuids;
    for (size_t i = 0; i < batch.size(); ++i) {
        const auto source = fs::path(batch[i].object.storageRef);
        // Copy before appending peers, which can reallocate the batch.
        const auto metadata = batch[i].source;
        const bool legacy = metadata.value("version", 0) < 4;
        auto dropped = Json::array();
        for (const auto* key : {"branches", "adjacent_branches"}) {
            auto kept = Json::array();
            for (auto branch : metadata.value(key, Json::array())) {
                const bool byFile = legacy ||
                    (i >= embedded && !branch.contains("target_uuid") && branch.contains("branch_file"));
                const auto peerPath = [&] {
                    return onDisk(source.parent_path() /
                        fs::path(branch.at("branch_file").get<std::string>()).filename(), listings);
                };
                // Only a declaration that must be resolved from an absent file can dangle.
                const bool known = !byFile && branch.contains("target_uuid") &&
                    (existing.contains(util::canonicalUuid(branch.at("target_uuid").get<std::string>())) ||
                     incoming.contains(util::canonicalUuid(branch.at("target_uuid").get<std::string>())));
                if (!known && branch.contains("branch_file") && !fs::exists(peerPath())) {
                    if (!options.dropDanglingBranches)
                        throw std::runtime_error("branch target file is absent: " + peerPath().string());
                    auto record = branch;
                    record["declaration"] = key;
                    dropped.push_back(std::move(record));
                    continue;
                }
                if (byFile) {
                    const auto peer = peerPath();
                    if (!fileUuids.contains(peer))
                        fileUuids[peer] = fileUuid(readJson(peer), peer, options);
                    branch["target_uuid"] = fileUuids.at(peer);
                }
                const auto target = util::canonicalUuid(branch.at("target_uuid").get<std::string>());
                kept.push_back(branch);
                if (existing.contains(target) || incoming.contains(target)) continue;
                const auto peer = readJson(peerPath());
                if (fileUuid(peer, peerPath(), options) != target)
                    throw std::runtime_error("branch target UUID does not match its artifact");
                add(peer, peerPath());
            }
            if (metadata.contains(key)) batch[i].source[key] = std::move(kept);
        }
        if (!dropped.empty()) batch[i].source["dropped_branches"] = std::move(dropped);
    }
    return batch;
}
}
