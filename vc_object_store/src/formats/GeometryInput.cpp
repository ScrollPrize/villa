#include "formats/GeometryInput.hpp"
#include "vc_object_store/Uuid.hpp"
#include <fstream>
namespace vc::objects::formats {
using Json = nlohmann::json;
namespace fs = std::filesystem;
Json readJson(const fs::path& path)
{
    std::ifstream input(path);
    if (!input) throw std::runtime_error("cannot read " + path.string());
    return Json::parse(input);
}
std::string uuid(const Json& data)
{
    return util::canonicalUuid(data.at("uuid").get<std::string>());
}
void deriveSourceUuid(Json& root, const std::string& kind, const std::string& key,
    const std::optional<std::string>& uuidNamespace)
{
    if (!uuidNamespace) return;
    const auto existing = root.find("uuid");
    if (existing != root.end() && existing->is_string() && util::isUuid(existing->get<std::string>())) return;
    if (key.empty()) throw std::runtime_error("cannot derive a UUID from an empty source name");
    const auto name = kind + ":" + key;
    root["uuid"] = util::nameUuid(*uuidNamespace, name);
    root["uuid_derivation"] = {{"namespace", util::canonicalUuid(*uuidNamespace)}, {"name", name}};
}
ObjectRecord sourceObject(const Json& root, const std::string& kind, const fs::path& source)
{
    ObjectRecord result;
    // A folder given as "NAME/" normalizes to a path whose last part is empty.
    const auto path = fs::absolute(source).lexically_normal();
    result.uuid = uuid(root); result.kind = kind; result.name = (path.has_filename() ? path : path.parent_path()).stem().string();
    result.storageKind = "file"; result.storageRef = path.string();
    result.formatVersion = root.value("version", int64_t(1));
    result.name = root.value("name", result.name);
    if (root.contains("tags") && root.at("tags").is_array())
        for (const auto& tag : root.at("tags")) result.tags.push_back(tag.get<std::string>());
    // VC's meta.json keeps status tags as an object keyed by tag name.
    if (root.contains("tags") && root.at("tags").is_object())
        for (const auto& [name, value] : root.at("tags").items()) result.tags.push_back(name);
    return result;
}
}
