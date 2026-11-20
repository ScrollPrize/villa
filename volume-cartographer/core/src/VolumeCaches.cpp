#include "vc/core/util/VolumeCaches.hpp"

#include "vc/core/util/RemoteCacheSettings.hpp"

#include <vc_reader/array.hpp>
#include <vc_reader/cache.hpp>

#include <stdexcept>
#include <utility>

namespace vc {
namespace {

std::filesystem::path normalizedRoot(const std::filesystem::path& root)
{
    return std::filesystem::absolute(root).lexically_normal();
}

} // namespace

const std::shared_ptr<VolumeCaches>& VolumeCaches::process()
{
    static const std::shared_ptr<VolumeCaches> caches = [] {
        std::shared_ptr<VolumeCaches> created(new VolumeCaches());
        created->process_ = true;
        return created;
    }();
    return caches;
}

void VolumeCaches::configureProcess(const ProcessCacheSettings& settings)
{
    if (settings.memoryBytes || settings.memoryAvailableFraction) {
        vcr::cache::ProcessMemoryBudget budget;
        if (settings.memoryBytes) budget.bytes = *settings.memoryBytes;
        if (settings.memoryAvailableFraction) {
            if (!(*settings.memoryAvailableFraction > 0))
                throw std::invalid_argument("process memory cache fraction must be in (0, 1)");
            budget.availableFraction = *settings.memoryAvailableFraction;
        }
        vcr::cache::configureProcessMemoryCache(budget);
    }
    if (settings.remoteCacheRoot.empty()) return;
    const auto root = normalizedRoot(settings.remoteCacheRoot);
    auto& caches = *process();
    std::lock_guard lock(caches.mutex_);
    const auto& current = caches.root_ ? *caches.root_ : caches.configuredRoot_;
    if (!current.empty() && current != root)
        throw std::logic_error("a process has one remote cache root: '" + current.string() +
                               "' is already set, '" + root.string() + "' was asked for");
    caches.configuredRoot_ = root;
}

std::shared_ptr<VolumeCaches> VolumeCaches::detached(std::size_t memoryBytes, std::filesystem::path remoteCacheRoot)
{
    std::shared_ptr<VolumeCaches> caches(new VolumeCaches());
    caches->memoryBytes_ = memoryBytes;
    if (!remoteCacheRoot.empty()) caches->configuredRoot_ = normalizedRoot(remoteCacheRoot);
    return caches;
}

std::shared_ptr<vcr::MemoryCache> VolumeCaches::memory() const
{
    if (process_) return vcr::cache::processMemoryCache();
    std::lock_guard lock(mutex_);
    if (!memory_) memory_ = std::make_shared<vcr::MemoryCache>(memoryBytes_);
    return memory_;
}

bool VolumeCaches::memoryCreated() const
{
    if (process_) return vcr::cache::processMemoryCacheCreated();
    std::lock_guard lock(mutex_);
    return memory_ != nullptr;
}

std::filesystem::path VolumeCaches::remoteCacheRoot() const
{
    {
        std::lock_guard lock(mutex_);
        if (root_) return *root_;
        if (!configuredRoot_.empty()) {
            root_ = configuredRoot_;
            return *root_;
        }
    }
    // Neither configured nor detached to a root of its own: the process root,
    // which is VC's configured remote cache directory.
    auto root = process_ ? vc::settings::remoteCachePath() : process()->remoteCacheRoot();
    std::lock_guard lock(mutex_);
    if (!root_) root_ = configuredRoot_.empty() ? std::move(root) : configuredRoot_;
    return *root_;
}

vcr::zarr::OpenOptions VolumeCaches::uncachedOpenOptions(bool remote) const
{
    if (!remote) return {};
    return vc::settings::remoteOpenOptions(remoteCacheRoot());
}

vcr::zarr::OpenOptions VolumeCaches::openOptions(bool remote) const
{
    auto options = uncachedOpenOptions(remote);
    options.memoryCache = memory();
    return options;
}

} // namespace vc
