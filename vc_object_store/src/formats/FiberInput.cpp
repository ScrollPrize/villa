#include "formats/GeometryInput.hpp"
#include "vc_object_store/objects/FiberJson.hpp"
#include "vc_object_store/Uuid.hpp"
#include <algorithm>
#include <cctype>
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
    size_t embedded = 0;
    const auto add = [&](const Json& document, const fs::path& source) {
        auto decoded = fiberDocument(document, source, options);
        if (!incoming.insert(decoded.object.uuid).second) throw std::runtime_error("duplicate fiber UUID in import");
        batch.push_back(std::move(decoded));
    };
    const auto read = [&](const fs::path& source) {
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
    // So do version-4 branches that VC3D saved in fiber files with a branch_file but no target_uuid,
    // as in the published fiber annotations; a collection's branch_file names no file beside it.
    // Reciprocal declarations are reconciled by the relationship importer.
    std::map<fs::path, std::string> fileUuids;
    // A branch_file names its peer exactly: on a case-insensitive volume a
    // spelling that differs only in case would open the same file under a
    // second name and so a second identity. Only a directory entry with
    // exactly that name counts, as on a case-sensitive volume.
    std::map<fs::path, std::set<std::string>> entries;
    const auto listed = [&](const fs::path& dir) -> const std::set<std::string>& {
        auto found = entries.find(dir);
        if (found == entries.end()) {
            std::set<std::string> names;
            std::error_code ec;
            for (const auto& entry : fs::directory_iterator(dir, ec))
                names.insert(entry.path().filename().string());
            found = entries.emplace(dir, std::move(names)).first;
        }
        return found->second;
    };
    // The entry must also lead to a file: a broken link is an absent peer.
    const auto peerExists = [&](const fs::path& peer) {
        std::error_code ec;
        return listed(peer.parent_path()).contains(peer.filename().string()) && fs::exists(peer, ec);
    };
    const auto absentMessage = [&](const fs::path& peer) {
        std::string message = "branch target file is absent: " + peer.string();
        auto lower = [](std::string text) {
            std::transform(text.begin(), text.end(), text.begin(), [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
            return text;
        };
        for (const auto& name : listed(peer.parent_path()))
            if (lower(name) == lower(peer.filename().string()))
                return message + " (a file named " + name + " differs only in case; branch_file names its peer exactly)";
        return message;
    };
    for (size_t i = 0; i < batch.size(); ++i) {
        const auto source = fs::path(batch[i].object.storageRef);
        // Copy before appending peers, which can reallocate the batch.
        const auto metadata = batch[i].source;
        const bool legacy = metadata.value("version", 0) < 4;
        auto dropped = Json::array();
        for (const auto* key : {"branches", "adjacent_branches"}) {
            auto kept = Json::array();
            bool rewrite = legacy;
            for (auto branch : metadata.value(key, Json::array())) {
                const bool byFile = legacy || (i >= embedded && !branch.contains("target_uuid") && branch.contains("branch_file"));
                rewrite = rewrite || byFile;
                // Looked up exactly as written, on every volume (see peerExists).
                const auto peerPath = [&] {
                    return source.parent_path() / fs::path(branch.at("branch_file").get<std::string>()).filename();
                };
                // Only a declaration that must be resolved from an absent file can dangle.
                const bool known = !byFile && branch.contains("target_uuid") &&
                    (existing.contains(util::canonicalUuid(branch.at("target_uuid").get<std::string>())) ||
                     incoming.contains(util::canonicalUuid(branch.at("target_uuid").get<std::string>())));
                if (!known && branch.contains("branch_file") && !peerExists(peerPath())) {
                    if (!options.dropDanglingBranches)
                        throw std::runtime_error(absentMessage(peerPath()));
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
            if ((rewrite || !dropped.empty()) && metadata.contains(key)) batch[i].source[key] = std::move(kept);
        }
        if (!dropped.empty()) batch[i].source["dropped_branches"] = std::move(dropped);
    }
    return batch;
}
}
