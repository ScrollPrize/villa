// Returning from main after the process memory cache exists must end the process.
// The cache's maintenance threads start with it. On Windows the cache lives in the
// vc_reader DLL, whose static objects are destroyed during DLL detach, after
// ExitProcess has already ended every other thread; a destructor that joins those
// threads there never returns, and the process never exits.
#include <vc_reader/cache.hpp>
#include <iostream>

int main()
{
    auto cache = vcr::cache::processMemoryCache();
    if (!cache || !vcr::cache::processMemoryCacheCreated()) {
        std::cerr << "The process memory cache was not created\n";
        return 1;
    }
    cache.reset();
    std::cout << "Process memory cache created; returning from main" << std::endl;
    return 0;
}
