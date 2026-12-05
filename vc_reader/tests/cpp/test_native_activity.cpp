// ActivityMeter (vc_reader/activity.hpp): an array opened with a meter reports
// its chunk reads into it. Disk reads (a cache layer, a local store) and
// network requests are told apart; chunks from memory are not activity; a
// failed request leaves nothing in flight; an array without a meter does no
// accounting; the meter outlives its arrays and is shared between them.
#include <vc_reader/activity.hpp>
#include <vc_reader/array.hpp>

#include <chrono>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <vector>

namespace {

void require(bool value, const std::string& message)
{
    if (!value) throw std::runtime_error(message);
}

}  // namespace

int main()
{
    namespace fs = std::filesystem;
    const auto path = fs::temp_directory_path() / ("vcr-native-activity-" +
        std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    struct Cleanup { fs::path path; ~Cleanup() { std::error_code ec; fs::remove_all(path, ec); } } cleanup{path};
    try {
        // The guards themselves: balanced, also when the guarded work throws; free with no meter.
        {
            vcr::ActivityMeter meter;
            {
                const vcr::NetworkActivity first(&meter);
                const vcr::NetworkActivity second(&meter);
                require(meter.network_active == 2 && meter.network_started == 2, "two requests in flight");
            }
            require(meter.network_active == 0 && meter.network_started == 2, "requests end");
            const auto startedBefore = meter.network_started.load();
            // The guarded work fails with its own exception type, so a failed
            // check in here is not mistaken for it.
            struct WorkFailed {};
            bool raised = false;
            try {
                const vcr::DiskActivity read(&meter);
                raised = meter.disk_active == 1;
                throw WorkFailed{};
            } catch (const WorkFailed&) {
            }
            require(raised, "a disk read in progress");
            raised = false;
            try {
                const vcr::NetworkActivity request(&meter);
                raised = meter.network_active == 1;
                throw WorkFailed{};
            } catch (const WorkFailed&) {
            }
            require(raised, "a request in flight");
            require(meter.disk_active == 0 && meter.network_active == 0, "a failure leaves nothing in progress");
            require(meter.disk_completed == 0, "the guard alone completes nothing");
            require(meter.network_started == startedBefore + 1, "the failed request was started");
            const vcr::NetworkActivity none(nullptr);
            const vcr::DiskActivity alsoNone(nullptr);
        }

        const auto cache = path / "cache", store = path / "store";
        fs::create_directories(cache);
        fs::create_directories(store);
        const auto write_chunk = [](const fs::path& root, const std::string& key, std::uint8_t value) {
            std::vector<std::uint8_t> chunk(64, value);
            std::ofstream output(root / key, std::ios::binary);
            output.write(reinterpret_cast<const char*>(chunk.data()), std::streamsize(chunk.size()));
        };
        const auto meter = std::make_shared<vcr::ActivityMeter>();

        // A local store, shape (4, 4, 12), chunks 4^3: two stored chunks, one absent.
        vcr::ArraySpec local;
        local.shape = {4, 4, 12};
        local.chunks = {4, 4, 4};
        local.fill = {7};
        local.identity = store.string();
        local.layers = {{"array", store.string(), "", "", false}};
        local.activity = meter;
        write_chunk(store, "0.0.0", 1);
        write_chunk(store, "0.0.1", 2);
        {
            vcr::Array array(local, std::make_shared<vcr::MemoryCache>(1 << 20));
            require(array.chunk({0, 0, 0}) != nullptr && array.chunk({0, 0, 1}) != nullptr, "stored chunks read");
            require(meter->disk_completed == 2, "two chunks read from disk");
            require(meter->disk_completed == array.stats().disk_hits, "completed counts what disk_hits counts");
            // A chunk the local store does not hold resolves on disk too (as
            // fill); either way the meter says what disk_hits says.
            require(array.chunk({0, 0, 2}) == nullptr, "an absent chunk reads as fill");
            require(meter->disk_completed == array.stats().disk_hits, "completed follows disk_hits for an absent chunk");
            const auto resolved = meter->disk_completed.load();
            (void)array.chunk({0, 0, 0});
            (void)array.chunk({0, 0, 2});
            require(meter->disk_completed == resolved, "a chunk from memory is not activity");
            require(meter->disk_active == 0, "nothing in progress after the reads");
            require(meter->network_started == 0 && meter->network_active == 0, "a local array has no network activity");
            // Region reads without a memory cache take the uncached raw path.
            vcr::Array uncached(local, nullptr);
            const std::vector<double> coords{1, 1, 1, 1, 1, 5};
            std::vector<std::uint8_t> out(2, 0);
            uncached.sample_nearest(coords.data(), out.size(), out.data());
            require(out == std::vector<std::uint8_t>{1, 2}, "values through the uncached path");
            require(meter->disk_completed > resolved && meter->disk_active == 0, "the uncached path reports too");
        }
        // The arrays are gone; their counts are not.
        const auto afterLocal = meter->disk_completed.load();
        require(afterLocal >= 4, "the meter outlives its arrays");

        // A remote array with a disk cache: the cached chunk is a disk read; the
        // uncached one is a network request, which fails here (nothing listens).
        vcr::ArraySpec remote;
        remote.shape = {4, 4, 12};
        remote.chunks = {4, 4, 4};
        remote.fill = {7};
        remote.identity = "remote";
        remote.layers = {{"decoded", cache.string(), "", "", false}};
        remote.remote_url = "http://127.0.0.1:9/never-served";
        remote.http.retries = 0;
        remote.activity = meter;
        write_chunk(cache, "0.0.0", 42);
        {
            vcr::Array array(remote, std::make_shared<vcr::MemoryCache>(1 << 20));
            require(array.chunk({0, 0, 0}) != nullptr, "the cached chunk reads");
            require(meter->disk_completed == afterLocal + 1, "a cache hit is a disk read, shared meter");
            require(meter->network_started == 0, "a cache hit is no request");
            bool failed = false;
            try { (void)array.chunk({0, 0, 1}); } catch (const std::exception&) { failed = true; }
            require(failed, "the request fails");
            require(meter->network_started == 1, "one request started");
            require(meter->network_started == array.stats().remote_fetches, "started counts what remote_fetches counts");
            require(meter->network_active == 0, "a failed request is not left in flight");
            require(meter->disk_active == 0, "no disk read left in progress");
        }

        // Without a meter: the same reads, no accounting anywhere.
        {
            const auto before = meter->disk_completed.load();
            local.activity.reset();
            vcr::Array array(local, std::make_shared<vcr::MemoryCache>(1 << 20));
            require(array.chunk({0, 0, 0}) != nullptr, "reads without a meter");
            require(array.stats().disk_hits == 1, "stats still count");
            require(meter->disk_completed == before, "an unmetered array reports nowhere");
        }

        std::cout << "activity: ok\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "test_native_activity: " << e.what() << "\n";
        return 1;
    }
}
