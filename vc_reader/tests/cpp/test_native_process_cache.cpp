#include <vc_reader/array.hpp>
#include <vc_reader/cache.hpp>

#include "../support/Checks.hpp"

#include <iostream>
#include <stdexcept>

using vcr::test::require;

int main()
{
    try {
        using namespace vcr::cache;
        require(!processMemoryCacheCreated(), "nothing is created before the first use");
        require(vcr::test::raises<std::invalid_argument>([] { configureProcessCaches({.memoryBytes = 1024, .memoryAvailableFraction = 1.0}); }),
                "a fraction of one is rejected");
        require(vcr::test::raises<std::invalid_argument>([] { configureProcessCaches({.memoryBytes = 1024, .memoryAvailableFraction = -0.5}); }),
                "a negative fraction is rejected");
        configureProcessCaches({.memoryBytes = std::size_t(3) << 20});
        configureProcessCaches({.memoryBytes = std::size_t(1) << 20});
        require(!processMemoryCacheCreated(), "configuring creates nothing");

        const auto cache = processMemoryCache();
        require(cache && processMemoryCacheCreated(), "the first use creates the cache");
        require(!cache->is_auto() && cache->max_bytes() == std::size_t(1) << 20,
                "the cache has the last budget configured before its first use");
        require(processMemoryCache() == cache, "every use returns the same cache");

        configureProcessCaches({.memoryBytes = std::size_t(1) << 20});
        require(cache->max_bytes() == std::size_t(1) << 20, "repeating the budget changes nothing");

        cache->put("a", std::make_shared<vcr::Chunk>(600 << 10));
        require(cache->wait_for_maintenance() && cache->get("a").first, "a chunk within the budget is kept");
        configureProcessCaches({.memoryBytes = std::size_t(2) << 20});
        require(processMemoryCache() == cache && cache->max_bytes() == std::size_t(2) << 20,
                "another byte budget resizes the one cache");
        require(cache->get("a").first, "growing the budget keeps what the cache holds");
        configureProcessCaches({.memoryBytes = std::size_t(256) << 10});
        require(cache->wait_for_maintenance() && cache->nbytes() <= std::size_t(256) << 10 && !cache->get("a").first,
                "a smaller budget evicts down to it");

        require(vcr::test::raises<std::logic_error>([] { configureProcessCaches({.memoryBytes = std::size_t(1) << 20, .memoryAvailableFraction = 0.5}); }),
                "a share of available memory is rejected once a byte-budget cache exists");
        require(processMemoryCache() == cache && cache->max_bytes() == std::size_t(256) << 10,
                "a rejected budget changes nothing");

        vcr::MemoryCache automatic(vcr::MemoryCache::AutoOptions{});
        require(vcr::test::raises<std::logic_error>([&] { automatic.set_max_bytes(1); }),
                "an auto-sized cache has no byte budget to set");
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
    return 0;
}
