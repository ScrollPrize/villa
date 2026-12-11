#include "vc/core/PointCollections.hpp"
#include <algorithm>
#include <cmath>
#include <map>
#include <set>
#include <vector>
#include <fstream>
#include <iostream>

using Json = nlohmann::json;

#define VC_POINTCOLLECTIONS_JSON_VERSION "1"

// -- Vec3f/Vec2f helpers --
static Json vec3f_to_json(const cv::Vec3f& v) {
    auto a = Json::array();
    a.push_back(Json((double)v[0]));
    a.push_back(Json((double)v[1]));
    a.push_back(Json((double)v[2]));
    return a;
}

static cv::Vec3f vec3f_from_json(const Json& j) {
    return {j.at(0).get<float>(), j.at(1).get<float>(), j.at(2).get<float>()};
}

static Json vec2f_to_json(const cv::Vec2f& v) {
    auto a = Json::array();
    a.push_back(Json((double)v[0]));
    a.push_back(Json((double)v[1]));
    return a;
}

static cv::Vec2f vec2f_from_json(const Json& j) {
    return {j.at(0).get<float>(), j.at(1).get<float>()};
}

// -- to_json / from_json --
void to_json(Json& j, const ColPoint& p) {
    j = Json{
        {"p", vec3f_to_json(p.p)},
        {"creation_time", Json((int64_t)p.creation_time)}
    };
    if (!std::isnan(p.winding_annotation)) {
        j["wind_a"] = (double)p.winding_annotation;
    } else {
        j["wind_a"] = nullptr;
    }
    if (!p.links.empty()) {
        Json links = Json::array();
        for (const uint64_t linkedId : p.links) {
            links.push_back(Json(linkedId));
        }
        j["links"] = std::move(links);
    }
    if (p.fiber_dir == "h" || p.fiber_dir == "v") {
        j["fiber_dir"] = Json(p.fiber_dir);
    }
}

void from_json(const Json& j, ColPoint& p) {
    p.p = vec3f_from_json(j.at("p"));
    if (j.contains("wind_a") && !j.at("wind_a").is_null()) {
        p.winding_annotation = j.at("wind_a").get<float>();
    } else {
        p.winding_annotation = std::nan("");
    }
    if (j.contains("creation_time")) {
        p.creation_time = j.at("creation_time").get<int64_t>();
    } else {
        p.creation_time = 0;
    }
    p.links.clear();
    if (j.contains("links") && j.at("links").is_array()) {
        Json links = j.at("links");
        for (const auto& linked : links) {
            if (linked.is_number_integer()) {
                p.links.push_back(linked.get<uint64_t>());
            }
        }
    }
    p.fiber_dir.clear();
    if (j.contains("fiber_dir") && j.at("fiber_dir").is_string()) {
        const std::string dir = j.at("fiber_dir").get<std::string>();
        if (dir == "h" || dir == "v") {
            p.fiber_dir = dir;
        }
    }
}

void to_json(Json& j, const CollectionMetadata& m) {
    j = Json{
        {"winding_is_absolute", Json(m.absolute_winding_number)}
    };
}

void from_json(const Json& j, CollectionMetadata& m) {
    if (j.contains("winding_is_absolute") && j.at("winding_is_absolute").is_boolean()) {
        m.absolute_winding_number = j.at("winding_is_absolute").get<bool>();
    } else {
        m.absolute_winding_number = true;
    }
}

void to_json(Json& j, const PointCollections::Collection& c) {
    Json points_obj = Json::object();
    for (const auto& pair : c.points) {
        Json pj;
        to_json(pj, pair.second);
        points_obj[std::to_string(pair.first)] = pj;
    }

    Json metadata_j;
    to_json(metadata_j, c.metadata);

    j = Json{
        {"uuid", Json(c.uuid)},
        {"name", Json(c.name)},
        {"points", std::move(points_obj)},
        {"metadata", std::move(metadata_j)},
        {"color", vec3f_to_json(c.color)}
    };

    if (c.anchor2d.has_value()) {
        j["anchor2d"] = vec2f_to_json(c.anchor2d.value());
    }

    if (c.autoFillMode != PointCollections::WindingFillMode::None) {
        j["autoFillMode"] = Json(static_cast<int>(c.autoFillMode));
        j["autoFillConstant"] = Json((double)c.autoFillConstant);
    }

    if (!c.tags.empty()) {
        Json tags_obj = Json::object();
        for (const auto& [key, val] : c.tags) {
            tags_obj[key] = Json(val);
        }
        j["tags"] = std::move(tags_obj);
    }

    if (!c.windings_linked.empty()) {
        Json linked = Json::array();
        for (const uint64_t id : c.windings_linked) {
            linked.push_back(Json(id));
        }
        j["windings_linked"] = std::move(linked);
    }
}

void from_json(const Json& j, PointCollections::Collection& c) {
    if (j.contains("uuid")) {
        if (!j.at("uuid").is_string() ||
            !vc::objects::util::isUuid(j.at("uuid").get<std::string>())) {
            throw std::runtime_error("Point collection has an invalid uuid");
        }
        c.uuid = j.at("uuid").get<std::string>();
    }
    c.name = j.at("name").get<std::string>();

    Json points_obj = j.at("points");  // copy — ref into at() cache gets evicted by nested at() calls
    if (points_obj.is_object()) {
        for (auto it = points_obj.begin(); it != points_obj.end(); ++it) {
            uint64_t id = std::stoull(it.key());
            ColPoint p;
            from_json(*it, p);
            p.id = id;
            c.points[id] = p;
        }
    }

    if (j.contains("metadata") && j.at("metadata").is_object())
        from_json(j.at("metadata"), c.metadata);
    else
        c.metadata = {};
    if (j.contains("color") && j.at("color").is_array())
        c.color = vec3f_from_json(j.at("color"));
    else
        c.color = cv::Vec3f{0.2f, 0.8f, 1.0f};

    if (j.contains("anchor2d") && !j.at("anchor2d").is_null()) {
        c.anchor2d = vec2f_from_json(j.at("anchor2d"));
    } else {
        c.anchor2d = std::nullopt;
    }

    if (j.contains("autoFillMode") && j.at("autoFillMode").is_number()) {
        int modeInt = j.at("autoFillMode").get<int>();
        if (modeInt >= 0 && modeInt <= 3) {
            c.autoFillMode = static_cast<PointCollections::WindingFillMode>(modeInt);
        }
    }
    if (j.contains("autoFillConstant") && j.at("autoFillConstant").is_number()) {
        c.autoFillConstant = j.at("autoFillConstant").get<float>();
    }

    if (j.contains("tags") && j.at("tags").is_object()) {
        Json tags_obj = j.at("tags");
        for (auto it = tags_obj.begin(); it != tags_obj.end(); ++it) {
            if ((*it).is_string()) {
                c.tags[it.key()] = (*it).get<std::string>();
            }
        }
    }

    c.windings_linked.clear();
    if (j.contains("windings_linked") && j.at("windings_linked").is_array()) {
        Json linked = j.at("windings_linked");
        for (const auto& id : linked) {
            if (id.is_number_integer()) {
                c.windings_linked.push_back(id.get<uint64_t>());
            }
        }
    }
}

uint64_t PointCollections::addCollection(const std::string& name)
{
    return findOrCreateCollectionByName(name);
}

ColPoint PointCollections::addPoint(const std::string& collectionName, const cv::Vec3f& point)
{
    uint64_t collection_id = findOrCreateCollectionByName(collectionName);

    ColPoint new_point;
    new_point.id = getNextPointId();
    new_point.collectionId = collection_id;
    new_point.p = point;
    new_point.creation_time = static_cast<int64_t>(std::chrono::duration_cast<std::chrono::milliseconds>(
        std::chrono::system_clock::now().time_since_epoch()).count());

    _collections[collection_id].points[new_point.id] = new_point;
    onPointAdded(new_point);
    return new_point;
}

void PointCollections::addPoints(const std::string& collectionName, const std::vector<cv::Vec3f>& points)
{
    uint64_t collection_id = findOrCreateCollectionByName(collectionName);
    auto& collection_points = _collections[collection_id].points;

    std::vector<ColPoint> added_points;
    added_points.reserve(points.size());
    const int64_t creation_time = static_cast<int64_t>(std::chrono::duration_cast<std::chrono::milliseconds>(
        std::chrono::system_clock::now().time_since_epoch()).count());
    for (const auto& p : points) {
        ColPoint new_point;
        new_point.id = getNextPointId();
        new_point.collectionId = collection_id;
        new_point.p = p;
        new_point.creation_time = creation_time;
        collection_points[new_point.id] = new_point;
        added_points.push_back(new_point);
        onPointAdded(new_point);
    }
    if (!added_points.empty()) {
        onPointsAdded(added_points);
    }
}

void PointCollections::updatePoint(const ColPoint& point)
{
    const auto collection = _collections.find(point.collectionId);
    if (collection != _collections.end() && collection->second.points.contains(point.id)) {
        collection->second.points[point.id] = point;
        onPointChanged(point);
    }
}

void PointCollections::removePoint(vc::PointRef point)
{
    const auto collection = _collections.find(point.collectionId);
    if (collection != _collections.end() && collection->second.points.erase(point.pointId) != 0) {
        onPointRemoved(point);
    }
}

void PointCollections::clearCollection(uint64_t collectionId)
{
    if (_collections.count(collectionId)) {
        auto& collection = _collections.at(collectionId);
        std::vector<vc::PointRef> removed_points;
        removed_points.reserve(collection.points.size());
        for (const auto& pair : collection.points) {
            removed_points.push_back({collectionId, pair.first});
        }
        if (!removed_points.empty()) {
            onPointsRemoved(removed_points);
        }
        _collections.erase(collectionId);
        onCollectionRemoved(collectionId);
    }
}

void PointCollections::clearAll()
{
    std::vector<vc::PointRef> removed_points;
    for (const auto& [collectionId, collection] : _collections) {
        for (const auto& [pointId, point] : collection.points) {
            (void)point;
            removed_points.push_back({collectionId, pointId});
        }
    }
    if (!removed_points.empty()) {
        onPointsRemoved(removed_points);
    }
    _collections.clear();
    onCollectionRemoved(-1); // Sentinel for "all removed"
}

void PointCollections::renameCollection(uint64_t collectionId, const std::string& newName)
{
    if (_collections.count(collectionId)) {
        _collections.at(collectionId).name = newName;
        onCollectionChanged(collectionId);
    }
}

std::optional<uint64_t> PointCollections::getCollectionId(const std::string& name) const
{
    return findCollectionByName(name);
}

const std::unordered_map<uint64_t, PointCollections::Collection>& PointCollections::getAllCollections() const
{
    return _collections;
}

void PointCollections::setCollectionMetadata(uint64_t collectionId, const CollectionMetadata& metadata)
{
    if (_collections.count(collectionId)) {
        _collections.at(collectionId).metadata = metadata;
        onCollectionChanged(collectionId);
    }
}

void PointCollections::setCollectionColor(uint64_t collectionId, const cv::Vec3f& color)
{
    if (_collections.count(collectionId)) {
        _collections.at(collectionId).color = color;
        onCollectionChanged(collectionId);
    }
}

void PointCollections::setCollectionAnchor2d(uint64_t collectionId, const std::optional<cv::Vec2f>& anchor)
{
    if (_collections.count(collectionId)) {
        _collections.at(collectionId).anchor2d = anchor;
        onCollectionChanged(collectionId);
    }
}

void PointCollections::setCollectionTag(uint64_t collectionId, const std::string& key, const std::string& value)
{
    if (_collections.count(collectionId)) {
        _collections.at(collectionId).tags[key] = value;
        onCollectionChanged(collectionId);
    }
}

void PointCollections::removeCollectionTag(uint64_t collectionId, const std::string& key)
{
    if (_collections.count(collectionId)) {
        _collections.at(collectionId).tags.erase(key);
        onCollectionChanged(collectionId);
    }
}

void PointCollections::setCollectionWindingsLinked(uint64_t collectionId, const std::vector<uint64_t>& linkedCollectionIds)
{
    if (_collections.count(collectionId)) {
        _collections.at(collectionId).windings_linked = linkedCollectionIds;
        onCollectionChanged(collectionId);
    }
}

std::optional<ColPoint> PointCollections::getPoint(vc::PointRef point) const
{
    const auto collection = _collections.find(point.collectionId);
    if (collection == _collections.end()) {
        return std::nullopt;
    }
    const auto found = collection->second.points.find(point.pointId);
    if (found != collection->second.points.end()) return found->second;
    return std::nullopt;
}

std::vector<vc::PointRef> PointCollections::findPointRefs(uint64_t pointId) const
{
    std::vector<vc::PointRef> refs;
    for (const auto& [collectionId, collection] : _collections) {
        if (collection.points.contains(pointId)) refs.push_back({collectionId, pointId});
    }
    std::sort(refs.begin(), refs.end(), [](const vc::PointRef& lhs, const vc::PointRef& rhs) {
        return lhs.collectionId < rhs.collectionId;
    });
    return refs;
}

std::vector<ColPoint> PointCollections::getPoints(const std::string& collectionName) const
{
    std::vector<ColPoint> points;
    auto collection_id_opt = findCollectionByName(collectionName);
    if (collection_id_opt) {
        const auto& collection = _collections.at(*collection_id_opt);
        for (const auto& pair : collection.points) {
            points.push_back(pair.second);
        }
    }
    return points;
}

std::string PointCollections::generateNewCollectionName(const std::string& prefix) const
{
    int i = 1;
    std::string new_name;
    do {
        new_name = prefix + std::to_string(i++);
        bool name_exists = false;
        for(const auto& pair : _collections) {
            if (pair.second.name == new_name) {
                name_exists = true;
                break;
            }
        }
        if (!name_exists) break;
    } while (true);
    return new_name;
}

void PointCollections::autoFillWindingNumbers(uint64_t collectionId, WindingFillMode mode, float constantValue)
{
    if (_collections.count(collectionId)) {
        auto& collection = _collections.at(collectionId);

        std::vector<ColPoint*> points_to_sort;
        for(auto& pair : collection.points) {
            points_to_sort.push_back(&pair.second);
        }

        std::sort(points_to_sort.begin(), points_to_sort.end(),
            [](const ColPoint* a, const ColPoint* b) {
                return a->id < b->id;
            });

        float winding_counter;
        if (mode == WindingFillMode::Decremental) {
            winding_counter = static_cast<float>(points_to_sort.size());
        } else {
            winding_counter = 1.0f;
        }

        for(ColPoint* point : points_to_sort) {
            switch (mode) {
                case WindingFillMode::None:
                    break;
                case WindingFillMode::Incremental:
                    point->winding_annotation = winding_counter;
                    winding_counter += 1.0f;
                    break;
                case WindingFillMode::Decremental:
                    point->winding_annotation = winding_counter;
                    winding_counter -= 1.0f;
                    break;
                case WindingFillMode::Constant:
                    point->winding_annotation = constantValue;
                    break;
            }
        }

        onCollectionChanged(collectionId); // single signal for the whole batch
    }
}

void PointCollections::resetWindingNumbers()
{
    for (auto& [cid, collection] : _collections) {
        for (auto& [pid, point] : collection.points) {
            point.winding_annotation = std::nan("");
        }
        collection.metadata.absolute_winding_number = false;
        collection.autoFillMode = WindingFillMode::None;
        collection.autoFillConstant = 0.0f;
        onCollectionChanged(cid);
    }
}

void PointCollections::setAutoFillMode(uint64_t collectionId, WindingFillMode mode, float constantValue)
{
    if (_collections.count(collectionId)) {
        _collections.at(collectionId).autoFillMode = mode;
        _collections.at(collectionId).autoFillConstant = constantValue;
        onCollectionChanged(collectionId);
    }
}

PointCollections::WindingFillMode PointCollections::getAutoFillMode(uint64_t collectionId) const
{
    if (_collections.count(collectionId)) {
        return _collections.at(collectionId).autoFillMode;
    }
    return WindingFillMode::None;
}

float PointCollections::computeAutoFillValue(uint64_t collectionId) const
{
    if (!_collections.count(collectionId)) {
        return NAN;
    }
    const auto& col = _collections.at(collectionId);

    switch (col.autoFillMode) {
        case WindingFillMode::None:
            return NAN;
        case WindingFillMode::Constant:
            return col.autoFillConstant;
        case WindingFillMode::Incremental: {
            float maxVal = 0.0f;
            bool found = false;
            for (const auto& [pid, pt] : col.points) {
                if (!std::isnan(pt.winding_annotation)) {
                    if (!found || pt.winding_annotation > maxVal) {
                        maxVal = pt.winding_annotation;
                        found = true;
                    }
                }
            }
            return found ? maxVal + 1.0f : 1.0f;
        }
        case WindingFillMode::Decremental: {
            float minVal = 0.0f;
            bool found = false;
            for (const auto& [pid, pt] : col.points) {
                if (!std::isnan(pt.winding_annotation)) {
                    if (!found || pt.winding_annotation < minVal) {
                        minVal = pt.winding_annotation;
                        found = true;
                    }
                }
            }
            return found ? minVal - 1.0f : -1.0f;
        }
    }
    return NAN;
}

PointCollections PointCollections::subset(const std::function<bool(const Collection&)>& keep) const
{
    PointCollections copy;
    copy._next_point_id = _next_point_id;
    copy._next_collection_id = _next_collection_id;
    for (const auto& [id, collection] : _collections) {
        if (keep(collection)) {
            copy._collections.emplace(id, collection);
        }
    }
    return copy;
}

bool PointCollections::saveToJSON(const std::string& filename) const
{
    Json j = Json::object();
    j["vc_pointcollections_json_version"] = VC_POINTCOLLECTIONS_JSON_VERSION;
    Json collections_obj = Json::object();
    for (const auto& pair : _collections) {
        Json cj;
        to_json(cj, pair.second);
        collections_obj[std::to_string(pair.first)] = cj;
    }
    j["collections"] = collections_obj;

    std::ofstream o(filename);
    if (!o.is_open()) {
        std::cerr << "Failed to open file for writing: " << filename << std::endl;
        return false;
    }
    o << j.dump(4);
    o.flush();
    // A full disk or quota failure surfaces here, not at open(); without
    // this check the write is reported successful and the file is truncated.
    if (!o.good()) {
        std::cerr << "Failed while writing: " << filename << std::endl;
        return false;
    }
    o.close();
    if (o.fail()) {
        std::cerr << "Failed to finish writing: " << filename << std::endl;
        return false;
    }
    return true;
}

bool PointCollections::loadFromJSON(const std::string& filename)
{
    Json j;
    try {
        j = nlohmann::json::parse(std::ifstream(filename));
    } catch (const std::exception& e) {
        std::cerr << "Failed to parse JSON: " << e.what() << std::endl;
        return false;
    }

    // Parse the whole document before touching the store, so a malformed
    // file (for example an invalid collection uuid) leaves it unchanged.
    std::unordered_map<uint64_t, Collection> collections;
    try {
        if (!j.contains("vc_pointcollections_json_version") || j.at("vc_pointcollections_json_version").get<std::string>() != VC_POINTCOLLECTIONS_JSON_VERSION) {
            throw std::runtime_error("JSON file has incorrect version or is missing version info.");
        }

        Json collections_obj = j.at("collections");  // copy — ref into at() cache gets evicted by nested at() calls
        if (!collections_obj.is_object()) {
            return false;
        }

        for (auto it = collections_obj.begin(); it != collections_obj.end(); ++it) {
            uint64_t id = std::stoull(it.key());
            Collection col;
            from_json(*it, col);
            col.id = id;
            for (auto& point_pair : col.points) {
                point_pair.second.collectionId = col.id;
            }
            collections[col.id] = std::move(col);
        }

    } catch (const std::exception& e) {
        std::cerr << "Failed to extract data from JSON: " << e.what() << std::endl;
        return false;
    }

    clearAll();
    for (auto& [id, col] : collections) {
        _collections[id] = std::move(col);
    }

    // Recalculate next IDs
    _next_collection_id = 1;
    _next_point_id = 1;
    for (const auto& col_pair : _collections) {
        if (col_pair.first >= _next_collection_id) {
            _next_collection_id = col_pair.first + 1;
        }
        for (const auto& point_pair : col_pair.second.points) {
            if (point_pair.first >= _next_point_id) {
                _next_point_id = point_pair.first + 1;
            }
        }
    }

    std::vector<uint64_t> collectionIds;
    for (const auto& [col_id, _] : _collections) {
        collectionIds.push_back(col_id);
    }
    onCollectionsAdded(collectionIds);

    return true;
}

PointCollections::MergeOutcome PointCollections::mergeUnanchoredFromJSON(const std::string& filename, double scale)
{
    MergeOutcome outcome;
    if (!std::isfinite(scale) || scale <= 0) {
        outcome.error = "the scale between the file's voxels and these is not a positive number";
        return outcome;
    }
    std::map<uint64_t, Collection> parsed;  // By the file's ids, in order
    try {
        const Json j = nlohmann::json::parse(std::ifstream(filename));
        if (!j.contains("vc_pointcollections_json_version") ||
            j.at("vc_pointcollections_json_version").get<std::string>() != VC_POINTCOLLECTIONS_JSON_VERSION) {
            throw std::runtime_error("the file has another version or none");
        }
        const Json collections = j.at("collections");
        if (!collections.is_object()) {
            throw std::runtime_error("the file has no collections");
        }
        for (auto it = collections.begin(); it != collections.end(); ++it) {
            Collection col;
            from_json(*it, col);
            if (col.anchor2d.has_value()) {
                continue;
            }
            col.id = std::stoull(it.key());
            for (auto& [_, point] : col.points) {
                point.p *= static_cast<float>(scale);
            }
            parsed.emplace(col.id, std::move(col));
        }
    } catch (const std::exception& e) {
        outcome.error = e.what();
        return outcome;
    }

    // What the comparison ignores: runtime ids of linked collections.
    const auto content = [](const Collection& col) {
        Json j;
        to_json(j, col);
        j.erase("windings_linked");
        return j;
    };
    std::set<std::string> names;
    for (const auto& [_, col] : _collections) {
        names.insert(col.name);
    }
    std::map<uint64_t, uint64_t> collectionIds;  // File id to id in memory
    std::set<uint64_t> unchangedPoints;          // Same ids in the file and here
    std::vector<Collection> added;
    for (auto& [fileId, col] : parsed) {
        const auto same = std::find_if(_collections.begin(), _collections.end(), [&](const auto& entry) {
            return !entry.second.anchor2d && entry.second.uuid == col.uuid;
        });
        if (same != _collections.end() && content(same->second) == content(col)) {
            collectionIds[fileId] = same->first;
            for (const auto& [pointId, _] : col.points) {
                unchangedPoints.insert(pointId);
            }
            ++outcome.unchanged;
            continue;
        }
        if (same != _collections.end() || names.contains(col.name)) {
            const std::string base = col.name + " (recovered)";
            std::string name = base;
            for (int n = 2; names.contains(name); ++n) {
                name = base + " " + std::to_string(n);
            }
            outcome.renamed.emplace_back(col.name, name);
            col.name = name;
        }
        names.insert(col.name);
        added.push_back(std::move(col));
    }

    std::map<uint64_t, uint64_t> pointIds;  // File id to new id
    for (auto& col : added) {
        const uint64_t fileId = col.id;
        col.id = getNextCollectionId();
        col.uuid = vc::objects::util::newUuid();
        collectionIds[fileId] = col.id;
        for (const auto& [pointId, _] : col.points) {
            pointIds[pointId] = getNextPointId();
        }
    }
    std::vector<uint64_t> addedIds;
    for (auto& col : added) {
        std::unordered_map<uint64_t, ColPoint> points;
        for (auto& [pointId, point] : col.points) {
            point.id = pointIds.at(pointId);
            point.collectionId = col.id;
            std::vector<uint64_t> links;
            for (const uint64_t linked : point.links) {
                if (const auto found = pointIds.find(linked); found != pointIds.end()) {
                    links.push_back(found->second);
                } else if (unchangedPoints.contains(linked)) {
                    links.push_back(linked);
                }
            }
            point.links = std::move(links);
            points.emplace(point.id, std::move(point));
        }
        col.points = std::move(points);
        std::vector<uint64_t> linked;
        for (const uint64_t other : col.windings_linked) {
            if (const auto found = collectionIds.find(other); found != collectionIds.end()) {
                linked.push_back(found->second);
            }
        }
        col.windings_linked = std::move(linked);
        addedIds.push_back(col.id);
        _collections[col.id] = std::move(col);
    }
    outcome.added = static_cast<int>(addedIds.size());
    if (!addedIds.empty()) {
        onCollectionsAdded(addedIds);
    }
    outcome.ok = true;
    return outcome;
}

std::map<uint64_t, Json> PointCollections::anchoredCollections() const
{
    std::map<uint64_t, Json> result;
    for (const auto& [id, collection] : _collections) {
        if (collection.anchor2d.has_value()) {
            Json cj;
            to_json(cj, collection);
            result.emplace(id, std::move(cj));
        }
    }
    return result;
}

void PointCollections::applyAnchorOffset(float offsetX, float offsetY)
{
    if (offsetX == 0.0f && offsetY == 0.0f) {
        return;
    }

    int updatedCount = 0;
    for (auto& pair : _collections) {
        if (pair.second.anchor2d.has_value()) {
            cv::Vec2f& anchor = pair.second.anchor2d.value();
            anchor[0] += offsetX;
            anchor[1] += offsetY;
            updatedCount++;
            onCollectionChanged(pair.first);
        }
    }

    if (updatedCount > 0) {
        std::cerr << "Applied offset (" << offsetX << "," << offsetY << ") to " << updatedCount << " correction anchors" << std::endl;
    }
}

bool PointCollections::replaceAnchoredCollections(const std::map<uint64_t, Json>& collections)
{
    // Parse every collection before installing any, so malformed input does
    // not leave a partial load behind.
    std::vector<Collection> parsed;
    try {
        for (const auto& [id, json] : collections) {
            Collection col;
            from_json(json, col);
            if (!col.anchor2d.has_value()) {
                continue;
            }
            col.id = id;
            parsed.push_back(std::move(col));
        }
    } catch (const std::exception& e) {
        std::cerr << "Invalid correction collections: " << e.what() << std::endl;
        return false;
    }
    // Switching surfaces replaces the previous surface's corrections.
    installCollections(true, std::move(parsed));
    return true;
}

bool PointCollections::replaceUnanchoredCollections(const std::vector<Json>& collections)
{
    std::vector<Collection> parsed;
    try {
        for (const auto& json : collections) {
            Collection col;
            from_json(json, col);
            if (col.anchor2d.has_value()) {
                continue;
            }
            col.id = 0;
            parsed.push_back(std::move(col));
        }
    } catch (const std::exception& e) {
        std::cerr << "Invalid point collections: " << e.what() << std::endl;
        return false;
    }
    installCollections(false, std::move(parsed));
    return true;
}

void PointCollections::installCollections(bool anchored, std::vector<Collection> parsed)
{
    std::vector<uint64_t> toRemove;
    for (const auto& [id, col] : _collections) {
        if (col.anchor2d.has_value() == anchored) {
            toRemove.push_back(id);
        }
    }
    for (uint64_t id : toRemove) {
        clearCollection(id);
    }
    for (const auto& col : parsed) {
        if (col.id >= _next_collection_id) {
            _next_collection_id = col.id + 1;
        }
        for (const auto& point_pair : col.points) {
            if (point_pair.first >= _next_point_id) {
                _next_point_id = point_pair.first + 1;
            }
        }
    }

    std::vector<uint64_t> addedCollectionIds;
    for (auto& col : parsed) {
        // A collection keeps its id unless another holds it (or it has none).
        if (col.id == 0 || _collections.contains(col.id)) {
            col.id = getNextCollectionId();
        }
        for (auto& point_pair : col.points) {
            point_pair.second.collectionId = col.id;
        }
        addedCollectionIds.push_back(col.id);
        _collections[col.id] = std::move(col);
    }
    if (!addedCollectionIds.empty()) {
        onCollectionsAdded(addedCollectionIds);
    }
}

uint64_t PointCollections::getNextPointId()
{
    return _next_point_id++;
}

uint64_t PointCollections::getNextCollectionId()
{
    return _next_collection_id++;
}

std::optional<uint64_t> PointCollections::findCollectionByName(const std::string& name) const
{
    for (const auto& pair : _collections) {
        if (pair.second.name == name) {
            return pair.first;
        }
    }
    return std::nullopt;
}

uint64_t PointCollections::findOrCreateCollectionByName(const std::string& name)
{
    auto existing_id = findCollectionByName(name);
    if (existing_id) {
        return *existing_id;
    }

    uint64_t new_id = getNextCollectionId();
    cv::Vec3f color = {
        static_cast<float>(rand()) / static_cast<float>(RAND_MAX),
        static_cast<float>(rand()) / static_cast<float>(RAND_MAX),
        static_cast<float>(rand()) / static_cast<float>(RAND_MAX)
    };
    _collections[new_id] = {new_id, name, {}, {}, color};
    onCollectionsAdded({new_id});
    return new_id;
}
