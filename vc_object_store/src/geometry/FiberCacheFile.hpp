#pragma once
// Fiber cache file internals shared by the host reader and the CUDA loader.
#include "vc_object_store/geometry/FiberCache.hpp"
#include <string>

namespace vc::geometry::fiber_cache {

inline constexpr char kMagic[8] = {'V', 'C', 'F', 'I', 'B', 'C', 'A', 'C'};
// Reads are split into pieces of at least this many bytes across workers.
inline constexpr std::size_t kReadPiece = std::size_t(8) << 20;

struct RawHeader {
    char magic[8] = {};
    uint32_t version = kFiberCacheVersion;
    uint32_t blockSize = uint32_t(kFiberCacheBlockSize);
    uint32_t positionScale = uint32_t(kFiberCachePositionScale);
    uint32_t reserved = 0;
    double interval = 0., liftUnit = 0.;
    int64_t blockCount = 0, hCount = 0, vCount = 0;
    uint64_t offsets[kFiberCacheArrayCount + 1] = {};
    uint64_t payloadOffset = 0, keyBytes = 0, provenanceBytes = 0;
};

std::size_t align(std::size_t value, std::size_t to);

// A file read with pread, from several threads at once. Defined in FiberCache.cpp only (not inline): the CUDA
// loader is compiled by another compiler, and an inline copy from it could replace the host compiler's.
class File {
public:
    explicit File(const std::filesystem::path& path);
    ~File();
    File(const File&) = delete;
    File& operator=(const File&) = delete;
    [[nodiscard]] bool open() const { return fd_ >= 0; }
    void read(void* to, std::size_t bytes, uint64_t at) const;
    void readParallel(void* to, std::size_t bytes, uint64_t at, std::size_t workers) const;

private:
    std::string path_;
    int fd_ = -1;
};

std::optional<FiberCacheInfo> readInfo(const File&);
FiberCacheView view(const FiberCacheInfo&, const std::byte* payload);

}  // namespace vc::geometry::fiber_cache
