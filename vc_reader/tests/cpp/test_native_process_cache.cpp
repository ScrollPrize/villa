#include <vc_reader/array.hpp>
#include <vc_reader/cache.hpp>
#include <iostream>
#include <stdexcept>

void require(bool value, const char* message)
{
    if (!value) throw std::runtime_error(message);
}

template <typename Exception, typename Call>
bool throws(Call call)
{
    try { call(); } catch (const Exception&) { return true; }
    return false;
}

int main()
{
    try {
        using namespace vcr::cache;
        require(!processMemoryCacheCreated(), "nothing is created before the first use");
        require(throws<std::invalid_argument>([] { configureProcessMemoryCache({1024, 1.0}); }),
                "a fraction of one is rejected");
        require(throws<std::invalid_argument>([] { configureProcessMemoryCache({1024, -0.5}); }),
                "a negative fraction is rejected");
        configureProcessMemoryCache({std::size_t(3) << 20, 0});
        configureProcessMemoryCache({std::size_t(1) << 20, 0});
        require(!processMemoryCacheCreated(), "configuring creates nothing");

        const auto cache = processMemoryCache();
        require(cache && processMemoryCacheCreated(), "the first use creates the cache");
        require(!cache->is_auto() && cache->max_bytes() == std::size_t(1) << 20,
                "the cache has the last budget configured before its first use");
        require(processMemoryCache() == cache, "every use returns the same cache");

        configureProcessMemoryCache({std::size_t(1) << 20, 0});
        require(cache->max_bytes() == std::size_t(1) << 20, "repeating the budget changes nothing");

        cache->put("a", std::make_shared<vcr::Chunk>(600 << 10));
        require(cache->wait_for_maintenance() && cache->get("a").first, "a chunk within the budget is kept");
        configureProcessMemoryCache({std::size_t(2) << 20, 0});
        require(processMemoryCache() == cache && cache->max_bytes() == std::size_t(2) << 20,
                "another byte budget resizes the one cache");
        require(cache->get("a").first, "growing the budget keeps what the cache holds");
        configureProcessMemoryCache({std::size_t(256) << 10, 0});
        require(cache->wait_for_maintenance() && cache->nbytes() <= std::size_t(256) << 10 && !cache->get("a").first,
                "a smaller budget evicts down to it");

        require(throws<std::logic_error>([] { configureProcessMemoryCache({std::size_t(1) << 20, 0.5}); }),
                "a share of available memory is rejected once a byte-budget cache exists");
        require(processMemoryCache() == cache && cache->max_bytes() == std::size_t(256) << 10,
                "a rejected budget changes nothing");

        vcr::MemoryCache automatic(vcr::MemoryCache::AutoOptions{});
        require(throws<std::logic_error>([&] { automatic.set_max_bytes(1); }),
                "an auto-sized cache has no byte budget to set");
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
    return 0;
}
