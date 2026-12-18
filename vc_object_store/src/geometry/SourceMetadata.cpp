#include "geometry/SourceMetadata.hpp"
#include "geometry/GeometrySnapshot.hpp"
#include "vc_object_store/objects/GeometryCoordinates.hpp"
#include "vc_object_store/objects/SurfaceCreate.hpp"

namespace vc::objects::detail {
using Json = nlohmann::json;
Json nativeMetadata(const StoreReader& reader, const ObjectRecord& object, const GeometryRevision& revision, const std::vector<ObjectVersion>& selection)
{
    const auto metadata = Json::parse(object.meta);
    auto result = geometryTransferMetadata(metadata);
    if (object.kind == "surface") result["scale"] = Json::parse(revision.attributes).at("scale");
    result.erase("origin");
    if (object.kind != "surface")
        for (const auto& array : revision.arrays) if (const auto& name = array.name; name == "points" || name == "control_points" || name == "line_points")
            result[object.kind=="point_collection" ? "point_attributes" : name+"_attributes"] =
                reader.geometryPointAnnotations(revision.uuid,name);
    result["name"] = object.name;
    if (object.kind == "point_collection" && metadata.contains("source") && result.contains("tags") && result.at("tags").is_object()) {
        auto tags = Json::object();
        for (const auto& tag : object.tags) tags[tag] = result.at("tags").value(tag, Json(""));
        result["tags"] = std::move(tags);
    } else if (!object.tags.empty() || (result.contains("tags") && result.at("tags").is_array())) result["tags"] = object.tags;
    auto pointIdentity = [](const Anchor& anchor, const std::string& array) {
        if (anchor.points.empty() || anchor.points.front().array != array || anchor.points.front().index.size() != 1)
            throw std::runtime_error("native relationship requires an explicit " + array + " point reference");
        return anchor.points.front().index.front();
    };
    if (object.kind == "point_collection") {
        GeometrySnapshot snapshot; snapshot.revision = revision;
        snapshot.arrays["point_ids"] = reader.readGeometryArray(revision.uuid, "point_ids");
        const auto ids = snapshot.values<int64_t>("point_ids");
        auto& extras = result["point_attributes"];
        if (extras.is_null()) extras = Json(std::vector<Json>(ids.size(), Json::object()));
        if (!extras.is_array() || extras.size() != ids.size()) throw std::runtime_error("point annotations do not match geometry");
        for (auto& point : extras) { if (point.is_null()) point = Json::object(); point["links"] = Json::array(); }
        result["windings_linked"] = Json::array();
        std::vector<EdgeRecord> edges;
        for (const auto& selected : reader.relationshipsAt(selection))
            if(selected.applicable) edges.push_back(selected.relationship.record);
        for (const auto& edge : edges) {
            if (edge.aUuid != object.uuid && edge.bUuid != object.uuid) continue;
            if (edge.kind != "point_link" && edge.kind != "collection_winding") continue;
            if (edge.kind == "point_link") {
                auto link = [&](const std::string& owner, const Anchor& a, const Anchor& b) {
                    if (owner != object.uuid) return;
                    const auto aId = pointIdentity(a, "point_ids"), bId = pointIdentity(b, "point_ids");
                    const auto found = std::find(ids.begin(), ids.end(), aId);
                    if (found == ids.end()) throw std::runtime_error("point link ID missing from exported geometry");
                    extras[found - ids.begin()]["links"].push_back(bId);
                };
                link(edge.aUuid, edge.aAnchor, edge.bAnchor); link(edge.bUuid, edge.bAnchor, edge.aAnchor);
            } else {
                const auto targetId=edge.otherEndpoint(object.uuid);
                const auto pin = std::find_if(selection.begin(), selection.end(), [&](const auto& ref) { return ref.objectUuid == targetId; });
                const auto target = pin == selection.end() ? std::nullopt : reader.selectedObject(targetId, {}, {}, *pin);
                if (!target) throw std::runtime_error("native winding link target is missing");
                const auto targetMeta = Json::parse(target->record.meta).at("source");
                result["windings_linked"].push_back(std::stoll(targetMeta.at("source_collection_id").get<std::string>()));
            }
        }
        for (auto& point : extras) std::sort(point["links"].begin(), point["links"].end());
        std::sort(result["windings_linked"].begin(), result["windings_linked"].end());
    } else if (object.kind == "track" && object.track) {
        result["external_key"] = object.track->externalKey;
        result["family"] = object.track->family;
    }
    if (object.kind == "surface") {
        // GrowPatch writes these on the selected record. Imports keep them in source.
        for (const char* key : {"max_gen", "elapsed_time_s"}) {
            if (const auto value = metadata.find(key); value != metadata.end()) {
                if (value->is_null()) result.erase(key);
                else result[key] = *value;
            }
        }
        // GrowPatch reads this marker when resuming from a TIFXYZ surface.
        if (const auto anchor = metadata.find("seed_anchor"); anchor != metadata.end())
            result["seed_anchor"] = *anchor;
        auto support = surfaceInpaintSupport(metadata);
        if (support.is_null()) result.erase("inpaint_support");
        else result["inpaint_support"] = std::move(support);
    }
    return result;
}
} // namespace vc::objects::detail
