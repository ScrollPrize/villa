#include "vc_object_store/geometry/FiberCache.hpp"
#include "geometry/FiberCacheFile.hpp"
#include "vc_object_store/ParallelFor.hpp"

#ifndef _WIN32
#include <fcntl.h>
#include <unistd.h>
#endif

#include <algorithm>
#include <cstring>
#include <fstream>
#include <stdexcept>

namespace vc::geometry {
namespace fiber_cache {

std::size_t align(std::size_t value, std::size_t to) { return (value + to - 1) / to * to; }

#ifdef _WIN32
// No pread there: every read opens the file for itself, so reads from several threads stay independent.
File::File(const std::filesystem::path& path) : path_(path.string()), fd_(std::ifstream(path, std::ios::binary) ? 0 : -1) {}
File::~File() = default;
void File::read(void* to, std::size_t bytes, uint64_t at) const
{
    std::ifstream in(path_, std::ios::binary);
    in.seekg(std::streamoff(at));
    if (!in.read(static_cast<char*>(to), std::streamsize(bytes))) throw std::runtime_error("fiber cache: cannot read " + path_);
}
#else
File::File(const std::filesystem::path& path) : path_(path.string()), fd_(::open(path.c_str(), O_RDONLY | O_CLOEXEC)) {}
File::~File()
{
    if (fd_ >= 0) ::close(fd_);
}
void File::read(void* to, std::size_t bytes, uint64_t at) const
{
    auto* out = static_cast<char*>(to);
    while (bytes) {
        const auto got = ::pread(fd_, out, bytes, off_t(at));
        if (got <= 0) throw std::runtime_error("fiber cache: cannot read " + path_);
        out += got; bytes -= std::size_t(got); at += uint64_t(got);
    }
}
#endif
void File::readParallel(void* to, std::size_t bytes, uint64_t at, std::size_t workers) const
{
    const std::size_t parts = std::max<std::size_t>(1, std::min(workers, (bytes + kReadPiece - 1) / kReadPiece));
    if (parts == 1) return read(to, bytes, at);
    const std::size_t piece = align((bytes + parts - 1) / parts, kFiberCachePayloadAlign);
    objects::parallelFor(parts, parts, [&](std::size_t p) {
        const std::size_t first = p * piece;
        if (first < bytes) read(static_cast<char*>(to) + first, std::min(piece, bytes - first), at + first);
    });
}

std::optional<FiberCacheInfo> readInfo(const File& file)
{
    if (!file.open()) return std::nullopt;
    RawHeader raw;
    try { file.read(&raw, sizeof raw, 0); } catch (const std::runtime_error&) { return std::nullopt; }
    if (std::memcmp(raw.magic, kMagic, sizeof raw.magic) != 0 || raw.version != kFiberCacheVersion
        || raw.blockSize != uint32_t(kFiberCacheBlockSize) || raw.positionScale != uint32_t(kFiberCachePositionScale))
        return std::nullopt;
    FiberCacheInfo info;
    info.interval = raw.interval; info.liftUnit = raw.liftUnit;
    info.blockCount = raw.blockCount; info.hCount = raw.hCount; info.vCount = raw.vCount;
    std::copy(std::begin(raw.offsets), std::end(raw.offsets), info.offsets.begin());
    info.payloadOffset = raw.payloadOffset;
    info.key.resize(raw.keyBytes); info.provenance.resize(raw.provenanceBytes);
    file.read(info.key.data(), info.key.size(), sizeof raw);
    file.read(info.provenance.data(), info.provenance.size(), sizeof raw + raw.keyBytes);
    return info;
}

FiberCacheView view(const FiberCacheInfo& info, const std::byte* payload)
{
    const auto at = [&](int k) { return payload + info.offsets[std::size_t(k)]; };
    FiberCacheView v;
    v.blocks = reinterpret_cast<const FiberCacheBlock*>(at(0));
    v.blockCount = info.blockCount;
    v.hXyz = reinterpret_cast<const uint16_t*>(at(1));
    v.hNormal = reinterpret_cast<const int16_t*>(at(2));
    v.hWinding = reinterpret_cast<const int16_t*>(at(3));
    v.hCount = info.hCount;
    v.vXyz = reinterpret_cast<const uint16_t*>(at(4));
    v.vNormal = reinterpret_cast<const int16_t*>(at(5));
    v.vWinding = reinterpret_cast<const int16_t*>(at(6));
    v.vLift = reinterpret_cast<const int16_t*>(at(7));
    v.vCount = info.vCount;
    v.hFiber = reinterpret_cast<const int32_t*>(at(8));
    v.vFiber = reinterpret_cast<const int32_t*>(at(9));
    v.liftUnit = float(info.liftUnit);
    return v;
}

}  // namespace fiber_cache

using namespace fiber_cache;

void writeFiberCache(const std::filesystem::path& path, const FiberCacheArrays& a, double interval, double liftUnit,
                     const std::string& key, const std::string& provenance)
{
    const auto h = int64_t(a.hWinding.size()), v = int64_t(a.vWinding.size());
    if (a.hXyz.size() != 3 * std::size_t(h) || a.hNormal.size() != 3 * std::size_t(h) || a.vXyz.size() != 3 * std::size_t(v)
        || a.vNormal.size() != 3 * std::size_t(v) || a.vLift.size() != std::size_t(v) || a.hFiber.size() != std::size_t(h)
        || a.vFiber.size() != std::size_t(v))
        throw std::invalid_argument("fiber cache: array sizes disagree");
    const std::array<std::pair<const void*, std::size_t>, kFiberCacheArrayCount> arrays{{
        {a.blocks.data(), a.blocks.size() * sizeof(FiberCacheBlock)},
        {a.hXyz.data(), a.hXyz.size() * 2}, {a.hNormal.data(), a.hNormal.size() * 2}, {a.hWinding.data(), a.hWinding.size() * 2},
        {a.vXyz.data(), a.vXyz.size() * 2}, {a.vNormal.data(), a.vNormal.size() * 2}, {a.vWinding.data(), a.vWinding.size() * 2},
        {a.vLift.data(), a.vLift.size() * 2}, {a.hFiber.data(), a.hFiber.size() * 4}, {a.vFiber.data(), a.vFiber.size() * 4}}};
    RawHeader raw;
    std::memcpy(raw.magic, kMagic, sizeof raw.magic);
    raw.interval = interval; raw.liftUnit = liftUnit;
    raw.blockCount = int64_t(a.blocks.size()); raw.hCount = h; raw.vCount = v;
    uint64_t at = 0;
    for (std::size_t k = 0; k < arrays.size(); ++k) { raw.offsets[k] = at; at = align(at + arrays[k].second, kFiberCacheArrayAlign); }
    raw.offsets[kFiberCacheArrayCount] = at;
    raw.keyBytes = key.size(); raw.provenanceBytes = provenance.size();
    raw.payloadOffset = align(sizeof raw + key.size() + provenance.size(), kFiberCachePayloadAlign);

    auto temporary = path;
    temporary += ".partial";
    {
        std::ofstream out(temporary, std::ios::binary | std::ios::trunc);
        if (!out) throw std::runtime_error("fiber cache: cannot write " + temporary.string());
        const std::vector<char> zeros(kFiberCachePayloadAlign, 0);
        out.write(reinterpret_cast<const char*>(&raw), sizeof raw);
        out.write(key.data(), std::streamsize(key.size()));
        out.write(provenance.data(), std::streamsize(provenance.size()));
        out.write(zeros.data(), std::streamsize(raw.payloadOffset - (sizeof raw + key.size() + provenance.size())));
        uint64_t written = 0;
        for (std::size_t k = 0; k < arrays.size(); ++k) {
            out.write(zeros.data(), std::streamsize(raw.offsets[k] - written));
            out.write(static_cast<const char*>(arrays[k].first), std::streamsize(arrays[k].second));
            written = raw.offsets[k] + arrays[k].second;
        }
        out.write(zeros.data(), std::streamsize(raw.offsets[kFiberCacheArrayCount] - written));
        if (!out.flush()) throw std::runtime_error("fiber cache: cannot write " + temporary.string());
    }
    std::filesystem::rename(temporary, path);
}

std::optional<FiberCacheInfo> readFiberCacheInfo(const std::filesystem::path& path)
{
    return readInfo(File(path));
}

FiberCacheView FiberCacheHost::view() const { return fiber_cache::view(info, payload.data()); }

FiberCacheHost readFiberCache(const std::filesystem::path& path, std::size_t workers)
{
    const File file(path);
    auto info = readInfo(file);
    if (!info) throw std::runtime_error("fiber cache: not a fiber cache of version " + std::to_string(kFiberCacheVersion) + ": " + path.string());
    FiberCacheHost out;
    out.payload.resize(info->offsets[kFiberCacheArrayCount]);
    file.readParallel(out.payload.data(), out.payload.size(), info->payloadOffset, workers);
    out.info = std::move(*info);
    return out;
}

FiberCacheChecksum fiberCacheChecksum(const FiberCacheView& v)
{
    FiberCacheChecksum sum;
    for (int64_t b = 0; b < v.blockCount; ++b) {
        const auto& block = v.blocks[b];
        const int64_t origin[3] = {int64_t(block.ix) * kFiberCacheBlockSize * kFiberCachePositionScale,
                                   int64_t(block.iy) * kFiberCacheBlockSize * kFiberCachePositionScale,
                                   int64_t(block.iz) * kFiberCacheBlockSize * kFiberCachePositionScale};
        for (int64_t i = block.hFirst; i < block.hFirst + block.hCount; ++i) {
            for (int a = 0; a < 3; ++a) { sum.hPosition[a] += origin[a] + v.hXyz[3 * i + a]; sum.hNormal[a] += v.hNormal[3 * i + a]; }
            sum.hWinding += v.hWinding[i];
            ++sum.hPoints;
        }
        for (int64_t i = block.vFirst; i < block.vFirst + block.vCount; ++i) {
            for (int a = 0; a < 3; ++a) { sum.vPosition[a] += origin[a] + v.vXyz[3 * i + a]; sum.vNormal[a] += v.vNormal[3 * i + a]; }
            sum.vWinding += v.vWinding[i];
            sum.vLift += v.vLift[i];
            ++sum.vPoints;
        }
    }
    return sum;
}

#if !defined(VC_OBJECT_STORE_HAS_CUDA)
FiberCacheDevice::FiberCacheDevice(const std::filesystem::path&, int, std::size_t)
{
    throw std::runtime_error("fiber cache: built without CUDA");
}
FiberCacheDevice::FiberCacheDevice(FiberCacheDevice&&) noexcept = default;
FiberCacheDevice& FiberCacheDevice::operator=(FiberCacheDevice&&) noexcept = default;
FiberCacheDevice::~FiberCacheDevice() = default;
FiberCacheChecksum fiberCacheChecksum(const FiberCacheDevice&)
{
    throw std::runtime_error("fiber cache: built without CUDA");
}
#endif

}  // namespace vc::geometry
