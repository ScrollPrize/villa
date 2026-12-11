#pragma once

#include <opencv2/core/mat.hpp>
#include <string>
#include <vector>
#include <unordered_map>
#include <cmath>
#include <map>
#include <optional>
#include <filesystem>
#include <functional>
#include <algorithm>

#include <nlohmann/json.hpp>
#include <vc_object_store/Uuid.hpp>

namespace vc {
struct PointRef
{
    uint64_t collectionId{0};
    uint64_t pointId{0};

    friend bool operator==(const PointRef&, const PointRef&) = default;
};
} // namespace vc

template<>
struct std::hash<vc::PointRef>
{
    std::size_t operator()(const vc::PointRef& ref) const noexcept
    {
        const std::size_t first = std::hash<uint64_t>{}(ref.collectionId);
        const std::size_t second = std::hash<uint64_t>{}(ref.pointId);
        return first ^ (second + 0x9e3779b9U + (first << 6U) + (first >> 2U));
    }
};


struct ColPoint
{
    uint64_t id;
    uint64_t collectionId;
    cv::Vec3f p = {0,0,0};
    float winding_annotation = NAN;
    int64_t creation_time = 0;
    std::vector<uint64_t> links;
    std::string fiber_dir;
};

struct CollectionMetadata
{
    bool absolute_winding_number = true;
};

// Qt-free point-collection data + IO. VCCollection is a thin QObject subclass
// that turns the protected onXxx hooks into Qt signals.
class PointCollections
{
public:
    enum class WindingFillMode {
        None,
        Incremental,
        Decremental,
        Constant
    };

    struct Collection
    {
        uint64_t id;
        std::string name;
        std::unordered_map<uint64_t, ColPoint> points;
        CollectionMetadata metadata;
        cv::Vec3f color;
        std::optional<cv::Vec2f> anchor2d;  // 2D grid anchor for drag-and-drop corrections
        WindingFillMode autoFillMode = WindingFillMode::None;
        float autoFillConstant = 0.0f;
        std::unordered_map<std::string, std::string> tags;
        std::vector<uint64_t> windings_linked;
        std::string uuid = vc::objects::util::newUuid();
    };

    PointCollections() = default;
    virtual ~PointCollections() = default;
    // The virtual destructor would otherwise leave copies only: a subset or
    // recovery copy returned by value moves.
    PointCollections(const PointCollections&) = default;
    PointCollections(PointCollections&&) noexcept = default;
    PointCollections& operator=(const PointCollections&) = default;
    PointCollections& operator=(PointCollections&&) noexcept = default;

    uint64_t addCollection(const std::string& name);
    ColPoint addPoint(const std::string& collectionName, const cv::Vec3f& point);
    void addPoints(const std::string& collectionName, const std::vector<cv::Vec3f>& points);
    void updatePoint(const ColPoint& point);
    void removePoint(vc::PointRef point);

    void clearCollection(uint64_t collectionId);
    void clearAll();
    void renameCollection(uint64_t collectionId, const std::string& newName);

    std::optional<uint64_t> getCollectionId(const std::string& name) const;
    const std::unordered_map<uint64_t, Collection>& getAllCollections() const;
    void setCollectionMetadata(uint64_t collectionId, const CollectionMetadata& metadata);
    void setCollectionColor(uint64_t collectionId, const cv::Vec3f& color);
    void setCollectionAnchor2d(uint64_t collectionId, const std::optional<cv::Vec2f>& anchor);
    void setCollectionTag(uint64_t collectionId, const std::string& key, const std::string& value);
    void removeCollectionTag(uint64_t collectionId, const std::string& key);
    void setCollectionWindingsLinked(uint64_t collectionId, const std::vector<uint64_t>& linkedCollectionIds);
    std::optional<ColPoint> getPoint(vc::PointRef point) const;
    std::vector<vc::PointRef> findPointRefs(uint64_t pointId) const;
    std::vector<ColPoint> getPoints(const std::string& collectionName) const;
    std::string generateNewCollectionName(const std::string& prefix = "col") const;
    void autoFillWindingNumbers(uint64_t collectionId, WindingFillMode mode, float constantValue = 0.0f);
    void resetWindingNumbers();
    void setAutoFillMode(uint64_t collectionId, WindingFillMode mode, float constantValue = 0.0f);
    WindingFillMode getAutoFillMode(uint64_t collectionId) const;
    float computeAutoFillValue(uint64_t collectionId) const;

   // A copy with only the collections `keep` accepts (same ids, same next-id
   // floors); the others are never copied.
   [[nodiscard]] PointCollections subset(const std::function<bool(const Collection&)>& keep) const;

   bool saveToJSON(const std::string& filename) const;
   bool loadFromJSON(const std::string& filename);

   // Segment-specific corrections: the collections anchored on a surface
   // (anchor2d set), as collection JSON by collection id.
   [[nodiscard]] std::map<uint64_t, nlohmann::json> anchoredCollections() const;
   // Replace the anchored collections with `collections` (collection JSON by
   // id). Parses every collection before installing any; collections without
   // anchor2d are skipped. Returns false (changing nothing) on malformed input.
   bool replaceAnchoredCollections(const std::map<uint64_t, nlohmann::json>& collections);
   // Replace the collections without anchor2d (a volume's) with
   // `collections` (collection JSON, new runtime ids; points keep theirs).
   // Parses every collection before installing any; anchored ones are skipped.
   // Returns false (changing nothing) on malformed input.
   bool replaceUnanchoredCollections(const std::vector<nlohmann::json>& collections);

   struct MergeOutcome
   {
       bool ok = false;
       std::string error;
       // Collections added, and those left out as equal to one in memory.
       int added = 0;
       int unchanged = 0;
       // Added under another name (as "<name> (recovered)"): name in the file
       // to name in memory.
       std::vector<std::pair<std::string, std::string>> renamed;
   };
   // Add the collections without anchor2d from a saveToJSON file to those in
   // memory, keeping everything loaded. Positions are multiplied by `scale`
   // (the file's voxels to the voxels in memory). A collection equal to the
   // one in memory with its uuid is left out; one whose uuid is in memory
   // with other content, or whose name is taken, is added under a free
   // "<name> (recovered)" name. Added collections and their points get new
   // ids and uuids; point links and linked windings follow them. The whole
   // file is parsed first, so a malformed one changes nothing.
   MergeOutcome mergeUnanchoredFromJSON(const std::string& filename, double scale = 1.0);

   // Store-backed callers provide the retained allocation floor, not just the
   // maximum ID visible in a restored/current collection.
   void reservePointIds(uint64_t firstUnused) { _next_point_id = std::max(_next_point_id, firstUnused); }

   // Apply grid offset to all anchor2d values (for surface growth remapping)
   void applyAnchorOffset(float offsetX, float offsetY);

protected:
    // Change hooks; the QObject shim overrides these to emit signals.
    virtual void onCollectionChanged(uint64_t) {}
    virtual void onCollectionsAdded(const std::vector<uint64_t>&) {}
    virtual void onCollectionRemoved(uint64_t) {}
    virtual void onPointAdded(const ColPoint&) {}
    virtual void onPointsAdded(const std::vector<ColPoint>&) {}
    virtual void onPointChanged(const ColPoint&) {}
    virtual void onPointRemoved(vc::PointRef) {}
    virtual void onPointsRemoved(const std::vector<vc::PointRef>&) {}

private:
    // Remove the anchored (or unanchored) collections and install `parsed`.
    void installCollections(bool anchored, std::vector<Collection> parsed);
    uint64_t getNextPointId();
    uint64_t getNextCollectionId();

    std::optional<uint64_t> findCollectionByName(const std::string& name) const;
    uint64_t findOrCreateCollectionByName(const std::string& name);

    std::unordered_map<uint64_t, Collection> _collections;
    uint64_t _next_point_id = 1;
    uint64_t _next_collection_id = 1;
};

void to_json(nlohmann::json& j, const ColPoint& p);
void from_json(const nlohmann::json& j, ColPoint& p);

void to_json(nlohmann::json& j, const CollectionMetadata& m);
void from_json(const nlohmann::json& j, CollectionMetadata& m);

void to_json(nlohmann::json& j, const PointCollections::Collection& c);
void from_json(const nlohmann::json& j, PointCollections::Collection& c);
