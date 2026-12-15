// vc_reader's HTTP clients share one pool of libcurl handles per process: many
// clients, or one burst of requests, leave at most CurlHandles::kMaxIdle handles
// (each a connection and an eventfd) open; each client still runs at most its
// `connections` requests at once; a forked child starts with its own pool.
#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include <doctest/doctest.h>

#include "support/LoopbackHttpServer.hpp"

#include <vc_reader/native/http.hpp>

#include <sys/resource.h>
#include <sys/wait.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <filesystem>
#include <functional>
#include <future>
#include <iostream>
#include <memory>
#include <mutex>
#include <thread>
#include <vector>

using vc::test::LoopbackHttpServer;

namespace {

constexpr auto kMaxIdle = vcr::CurlHandles::kMaxIdle;
// Descriptors one idle handle may keep: its connection, this server's end of
// it, and libcurl's wakeup (an eventfd on Linux, a socket pair elsewhere).
constexpr std::size_t kPerIdleHandle = 4;

// The burst below needs a few hundred descriptors at once, more than macOS's
// default soft limit of 256.
const bool raisedLimit = [] {
    rlimit limit{};
    if (::getrlimit(RLIMIT_NOFILE, &limit) == 0 && limit.rlim_cur != RLIM_INFINITY && limit.rlim_cur < 4096) {
        limit.rlim_cur = limit.rlim_max == RLIM_INFINITY ? 4096 : std::min<rlim_t>(4096, limit.rlim_max);
        ::setrlimit(RLIMIT_NOFILE, &limit);
    }
    return true;
}();

// Answers /slow after `delay`, counting the requests in flight at once.
struct SlowServer {
    explicit SlowServer(std::chrono::milliseconds delay, int holdUntil = 0)
    {
        server.setHandler([this, delay, holdUntil, ready = release.get_future().share()](const LoopbackHttpServer::Request& request) -> std::optional<LoopbackHttpServer::Response> {
            if (request.path != "/slow")
                return std::nullopt;
            const int now = ++inFlight;
            for (int seen = maxInFlight; now > seen && !maxInFlight.compare_exchange_weak(seen, now);) {}
            if (holdUntil) {
                if (++arrived == holdUntil) release.set_value();
                ready.wait_for(std::chrono::seconds(8));
            } else {
                std::this_thread::sleep_for(delay);
            }
            --inFlight;
            return LoopbackHttpServer::Response{200, "hello", {}, false};
        });
    }
    std::string url() const { return server.url() + "/slow"; }

    std::atomic<int> inFlight{0}, maxInFlight{0};
    std::atomic<int> arrived{0};
    std::promise<void> release;
    LoopbackHttpServer server;  // last: stopped before the counters go
};

// Holds /gated requests until open(), counting those in flight. A request
// still held after 20 s is answered 500, which the tests count as a failure.
struct GatedServer {
    GatedServer()
    {
        server.setHandler([this](const LoopbackHttpServer::Request& request) -> std::optional<LoopbackHttpServer::Response> {
            if (request.path != "/gated")
                return std::nullopt;
            std::unique_lock lock(mutex);
            ++inFlight;
            changed.notify_all();
            const bool opened = changed.wait_for(lock, std::chrono::seconds(20), [this] { return isOpen; });
            --inFlight;
            return LoopbackHttpServer::Response{opened ? 200 : 500, "hello", {}, false};
        });
    }
    std::string url() const { return server.url() + "/gated"; }
    void close()
    {
        std::lock_guard lock(mutex);
        isOpen = false;
    }
    void open()
    {
        std::lock_guard lock(mutex);
        isOpen = true;
        changed.notify_all();
    }
    bool waitInFlight(int count)
    {
        std::unique_lock lock(mutex);
        return changed.wait_for(lock, std::chrono::seconds(20), [&] { return inFlight >= count; });
    }

    std::mutex mutex;
    std::condition_variable changed;
    bool isOpen = true;
    int inFlight = 0;
    LoopbackHttpServer server;  // last: stopped before the gate goes
};

// Runs `work` on a thread while requests are held at `gate`; opens the gate and
// joins the thread however the scope is left, so a failed REQUIRE never
// unwinds through a joinable thread.
struct HeldRequests {
    HeldRequests(GatedServer& gate, std::function<void()> work) : gate(gate)
    {
        gate.close();
        thread = std::thread(std::move(work));
    }
    ~HeldRequests() { release(); }
    void release()
    {
        gate.open();
        if (thread.joinable())
            thread.join();
    }
    GatedServer& gate;
    std::thread thread;
};

vcr::HttpOptions localOptions(int connections)
{
    vcr::HttpOptions options;
    options.connections = connections;
    options.bypass_proxy = true;  // never send 127.0.0.1 through an http_proxy
    options.retries = 0;
    return options;
}

// For requests held at a GatedServer: no stall timeout (libcurl's 0 disables it).
vcr::HttpOptions heldOptions(int connections)
{
    auto options = localOptions(connections);
    options.stall_timeout_s = 0;
    return options;
}

std::size_t openDescriptors()
{
    std::error_code ec;
    std::size_t n = 0;
    for (auto it = std::filesystem::directory_iterator("/dev/fd", ec); !ec && it != std::filesystem::directory_iterator(); it.increment(ec))
        ++n;
    return n;
}

// `count` requests through `client` at once; all must answer "hello".
void fetchConcurrently(vcr::HttpClient& client, const std::string& url, int count)
{
    std::vector<std::thread> threads;
    std::atomic<int> ok{0};
    for (int i = 0; i < count; ++i)
        threads.emplace_back([&] {
            try {
                std::vector<std::uint8_t> body;
                if (client.get(url, body) && std::string(body.begin(), body.end()) == "hello")
                    ++ok;
            } catch (const std::exception& e) {
                std::cerr << "request failed: " << e.what() << "\n";
            }
        });
    for (auto& t : threads)
        t.join();
    CHECK(ok.load() == count);
}

// Wait for the server's connection threads to close the ends of connections
// whose client handles were cleaned up.
std::size_t settledDescriptors(std::size_t bound)
{
    auto n = openDescriptors();
    for (int i = 0; i < 50 && n > bound; ++i) {
        std::this_thread::sleep_for(std::chrono::milliseconds(20));
        n = openDescriptors();
    }
    return n;
}

}  // namespace

TEST_CASE("Many clients keep at most kMaxIdle handles open")
{
    SlowServer slow(std::chrono::milliseconds(10));
    const auto before = openDescriptors();
    // Before the shared pool, 100 clients x 6 requests kept 600 handles open: a
    // client socket, libcurl's wakeup and this server's socket each, ~1800
    // descriptors on Linux.
    std::vector<std::unique_ptr<vcr::HttpClient>> clients;
    for (int i = 0; i < 100; ++i) {
        clients.push_back(std::make_unique<vcr::HttpClient>(localOptions(16)));
        fetchConcurrently(*clients.back(), slow.url(), 6);
    }
    CHECK(vcr::CurlHandles::instance().idle() <= kMaxIdle);
    const auto bound = before + kPerIdleHandle * kMaxIdle + 16;
    CHECK(settledDescriptors(bound) <= bound);

    // Handles outlive the clients that used them and serve new clients.
    clients.clear();
    vcr::HttpClient again(localOptions(4));
    fetchConcurrently(again, slow.url(), 4);
}

TEST_CASE("A burst beyond kMaxIdle is cut back to kMaxIdle when it ends")
{
    SlowServer slow(std::chrono::milliseconds(0), static_cast<int>(kMaxIdle) + 1);
    const auto before = openDescriptors();
    constexpr int kBurst = static_cast<int>(kMaxIdle) + 36;
    vcr::HttpClient wide(localOptions(kBurst));
    fetchConcurrently(wide, slow.url(), kBurst);
    // The burst really held more than kMaxIdle handles at once.
    CHECK(slow.maxInFlight.load() > static_cast<int>(kMaxIdle));
    CHECK(vcr::CurlHandles::instance().idle() == kMaxIdle);
    const auto bound = before + kPerIdleHandle * kMaxIdle + 16;
    CHECK(settledDescriptors(bound) <= bound);
}

TEST_CASE("Each client keeps its own limit of requests in flight")
{
    SlowServer slow(std::chrono::milliseconds(50));
    vcr::HttpClient narrow(localOptions(2));
    fetchConcurrently(narrow, slow.url(), 8);
    CHECK(slow.maxInFlight.load() <= 2);

    slow.maxInFlight = 0;
    vcr::HttpClient other(localOptions(2));
    std::thread a([&] { fetchConcurrently(narrow, slow.url(), 6); });
    std::thread b([&] { fetchConcurrently(other, slow.url(), 6); });
    a.join();
    b.join();
    CHECK(slow.maxInFlight.load() <= 4);
    CHECK(slow.maxInFlight.load() >= 3);  // the two limits are separate
}

TEST_CASE("Handles serving another origin do not hold connections to this one")
{
    // A hosted store client (few slots) and a chunk reader share the process's
    // handles. A handle that served the store used to keep its store connection
    // while it served the chunk host, so the store's next requests opened new
    // connections: every round below added the store client's slots again,
    // until a real server's connection limit was reached.
    SlowServer store(std::chrono::milliseconds(1));
    GatedServer chunks;
    vcr::HttpClient storeClient(localOptions(4));
    vcr::HttpClient chunkClient(heldOptions(8));
    std::size_t most = 0;
    for (int round = 0; round < 5; ++round) {
        fetchConcurrently(storeClient, store.url(), 4);
        // Hold 8 chunk requests in flight: on the old pool they took the most
        // recently released handles, the store's among them.
        HeldRequests held(chunks, [&] { fetchConcurrently(chunkClient, chunks.url(), 8); });
        REQUIRE(chunks.waitInFlight(8));
        fetchConcurrently(storeClient, store.url(), 4);
        most = std::max(most, store.server.openConnections());
    }
    CHECK(most <= 4);
    CHECK(store.server.openConnections() <= 4);
}

TEST_CASE("requestOrigin keys a connection's destination")
{
    using vcr::requestOrigin;
    CHECK(requestOrigin("HTTP://Host.Example:80/x?y=1") == "http://host.example:80");
    CHECK(requestOrigin("http://host.example/x") == "http://host.example:80");
    CHECK(requestOrigin("https://b.s3.us-east-1.amazonaws.com/k/0.0.0?X-Amz-Signature=abc") ==
          "https://b.s3.us-east-1.amazonaws.com:443");
    CHECK(requestOrigin("https://host.example?sig=1") == "https://host.example:443");
    CHECK(requestOrigin("http://user:pw@host.example:8080/#f") == "http://host.example:8080");
    CHECK(requestOrigin("http://127.0.0.1:9/x") == "http://127.0.0.1:9");
    CHECK(requestOrigin("http://[::1]:9/x") == "http://[::1]:9");
    CHECK(!requestOrigin("http://[fe80::1%25eth0]:9/x").empty());
    CHECK(requestOrigin("http://[fe80::1%25eth0]:9/x") != requestOrigin("http://[fe80::1%25eth1]:9/x"));
    CHECK(requestOrigin("not a url").empty());
}

TEST_CASE("An origin keeps as many idle handles as its returning clients' limits")
{
    GatedServer gated;
    const auto origin = vcr::requestOrigin(gated.url());
    auto& pool = vcr::CurlHandles::instance();
    REQUIRE(pool.idle(origin) == 0);
    {
        // Four two-slot clients hold 8 requests, so 8 handles exist at once.
        std::vector<std::unique_ptr<vcr::HttpClient>> clients;
        for (int i = 0; i < 4; ++i)
            clients.push_back(std::make_unique<vcr::HttpClient>(heldOptions(2)));
        HeldRequests held(gated, [&] {
            std::vector<std::thread> each;
            for (auto& client : clients)
                each.emplace_back([&] { fetchConcurrently(*client, gated.url(), 2); });
            for (auto& t : each)
                t.join();
        });
        REQUIRE(gated.waitInFlight(8));
    }
    CHECK(pool.idle(origin) == 2);
    for (int i = 0; i < 50 && gated.server.openConnections() > 2; ++i)
        std::this_thread::sleep_for(std::chrono::milliseconds(20));
    CHECK(gated.server.openConnections() <= 2);

    // A wider client returns more; narrower clients' later requests drain
    // retention toward their own limit, one returned handle at a time.
    vcr::HttpClient wide(heldOptions(6));
    {
        HeldRequests held(gated, [&] { fetchConcurrently(wide, gated.url(), 6); });
        REQUIRE(gated.waitInFlight(6));
    }
    CHECK(pool.idle(origin) == 6);
    vcr::HttpClient narrow(localOptions(2));
    for (std::size_t expected : {5u, 4u, 3u}) {
        fetchConcurrently(narrow, gated.url(), 1);
        CHECK(pool.idle(origin) == expected);
    }
}

TEST_CASE("A full pool makes room by closing the handle idle longest")
{
    constexpr auto kAll = vcr::CurlHandles::kMaxIdle;
    auto& pool = vcr::CurlHandles::instance();
    GatedServer a;
    SlowServer b(std::chrono::milliseconds(1)), c(std::chrono::milliseconds(1));
    const auto originA = vcr::requestOrigin(a.url()), originB = vcr::requestOrigin(b.url()),
               originC = vcr::requestOrigin(c.url());
    vcr::HttpClient wide(heldOptions(static_cast<int>(kAll)));
    {
        HeldRequests held(a, [&] { fetchConcurrently(wide, a.url(), static_cast<int>(kAll)); });
        REQUIRE(a.waitInFlight(static_cast<int>(kAll)));
    }
    REQUIRE(pool.idle(originA) == kAll);
    REQUIRE(pool.idle() == kAll);
    vcr::HttpClient one(localOptions(1));
    fetchConcurrently(one, b.url(), 1);
    CHECK(pool.idle(originB) == 1);
    CHECK(pool.idle(originA) == kAll - 1);
    // The next eviction takes another of A's (older), not B's (newer).
    fetchConcurrently(one, c.url(), 1);
    CHECK(pool.idle(originB) == 1);
    CHECK(pool.idle(originC) == 1);
    CHECK(pool.idle(originA) == kAll - 2);
    CHECK(pool.idle() == kAll);
}

TEST_CASE("A handle whose connection is uncertain is closed, not kept")
{
    using Response = LoopbackHttpServer::Response;
    auto& pool = vcr::CurlHandles::instance();
    LoopbackHttpServer a, b;
    const auto originA = vcr::requestOrigin(a.url()), originB = vcr::requestOrigin(b.url());
    std::atomic<int> calls{0};
    a.setHandler([&](const LoopbackHttpServer::Request& request) -> std::optional<Response> {
        if (request.path == "/retry")  // a redirect first, then (after B's 503) a plain answer
            return ++calls == 1 ? Response{302, "", {{"Location", b.url() + "/busy"}}, false}
                                : Response{200, "hello", {{"Connection", "close"}}, false};
        if (request.path == "/to-bad") return Response{302, "", {{"Location", b.url() + "/bad"}}, false};
        if (request.path == "/range") return Response{206, std::string(64, 'r'), {}, false};
        if (request.path == "/plain") return Response{200, "hello", {}, false};
        return std::nullopt;
    });
    b.setHandler([&](const LoopbackHttpServer::Request& request) -> std::optional<Response> {
        if (request.path == "/busy") return Response{503, "busy", {}, false};
        if (request.path == "/bad") return Response{400, "bad", {}, false};
        return std::nullopt;
    });
    auto retrying = localOptions(1);
    retrying.retries = 1;
    vcr::HttpClient client(retrying);
    std::vector<std::uint8_t> body;
    REQUIRE(pool.idle(originA) == 0);
    REQUIRE(pool.idle(originB) == 0);

    // An earlier attempt's redirect decides, even when the last attempt was plain.
    CHECK(client.get(a.url() + "/retry", body));
    CHECK(calls.load() == 2);
    CHECK(pool.idle(originA) == 0);
    CHECK(pool.idle(originB) == 0);

    // A redirect ending in an error status that throws.
    CHECK_THROWS(client.get(a.url() + "/to-bad", body));
    CHECK(pool.idle(originA) == 0);
    CHECK(pool.idle(originB) == 0);

    // A write callback that aborts the transfer.
    CHECK_THROWS(client.get_range(a.url() + "/range", body, "0-7", 8));
    CHECK(pool.idle(originA) == 0);

    // A transport failure (connection refused).
    std::string gone;
    {
        LoopbackHttpServer closed;
        gone = closed.url();
    }
    const auto originGone = vcr::requestOrigin(gone);
    REQUIRE(pool.idle(originGone) == 0);
    CHECK_THROWS(client.get(gone + "/x", body));
    CHECK(pool.idle(originGone) == 0);

    // A plain answer keeps its handle.
    CHECK(client.get(a.url() + "/plain", body));
    CHECK(pool.idle(originA) == 1);
}

TEST_CASE("A forked child gets its own pool")
{
    SlowServer slow(std::chrono::milliseconds(1));
    vcr::HttpClient client(localOptions(4));
    fetchConcurrently(client, slow.url(), 4);
    auto* parentPool = &vcr::CurlHandles::instance();
    REQUIRE(parentPool->idle() > 0);

    const pid_t child = ::fork();
    REQUIRE(child >= 0);
    if (child == 0) {
        // No doctest in the child: report through the exit status.
        auto& pool = vcr::CurlHandles::instance();
        int status = &pool == parentPool ? 10 : pool.idle() != 0 ? 11 : 0;
        if (status == 0) {
            try {
                vcr::HttpClient childClient(localOptions(1));
                std::vector<std::uint8_t> body;
                if (!childClient.get(slow.url(), body) || std::string(body.begin(), body.end()) != "hello")
                    status = 12;
            } catch (...) {
                status = 13;
            }
        }
        ::_exit(status);
    }
    int status = 0;
    REQUIRE(::waitpid(child, &status, 0) == child);
    REQUIRE(WIFEXITED(status));
    CHECK(WEXITSTATUS(status) == 0);
    // The parent's pool is untouched and still serves.
    CHECK(&vcr::CurlHandles::instance() == parentPool);
    fetchConcurrently(client, slow.url(), 2);
}

TEST_CASE("A forked child gets its own clients, also while the parent's are busy")
{
    // The parent's only request slot is held across the fork by a request that
    // only the parent's thread finishes: the child must not wait for it.
    SlowServer slow(std::chrono::milliseconds(1500));
    auto shared = vcr::httpClient(localOptions(1));
    REQUIRE(vcr::httpClient(localOptions(1)) == shared);
    std::thread busy([&] {
        std::vector<std::uint8_t> body;
        (void)shared->get(slow.url(), body);
    });
    for (int i = 0; i < 200 && slow.inFlight.load() == 0; ++i)
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
    REQUIRE(slow.inFlight.load() == 1);

    const pid_t child = ::fork();
    REQUIRE(child >= 0);
    if (child == 0) {
        int status = 0;
        auto own = vcr::httpClient(localOptions(1));
        if (own == shared) {
            status = 20;
        } else {
            try {
                std::vector<std::uint8_t> body;
                if (!own->get(slow.url(), body) || std::string(body.begin(), body.end()) != "hello")
                    status = 21;
            } catch (...) {
                status = 22;
            }
        }
        ::_exit(status);
    }
    int status = 0;
    REQUIRE(::waitpid(child, &status, 0) == child);
    busy.join();
    REQUIRE(WIFEXITED(status));
    CHECK(WEXITSTATUS(status) == 0);
    CHECK(vcr::httpClient(localOptions(1)) == shared);
}
