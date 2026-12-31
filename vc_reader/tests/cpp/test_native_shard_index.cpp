// Remote shard indexes: how many requests they cost, and that a retained index never yields stale chunks.
#include <vc_reader/native/zarr_storage.hpp>

#include "../support/Checks.hpp"
#include "../support/LoopbackHttpServer.hpp"

#include <chrono>
#include <iostream>
#include <latch>

namespace fs = std::filesystem;
using vcr::test::LoopbackHttpServer;
using vcr::test::raises;
using vcr::test::require;
using Bytes = std::vector<std::uint8_t>;
using Chunks = std::vector<std::optional<Bytes>>;

namespace {
void put(Bytes& out, std::uint64_t value, int bytes)
{
    for (int i = 0; i < bytes; ++i) out.push_back(std::uint8_t(value >> (8 * i)));
}

// A shard with its checksummed index at the end; nullopt: a chunk that is not stored.
Bytes shard(const Chunks& chunks, std::optional<std::size_t> invalid = {})
{
    Bytes out, index;
    for (std::size_t i = 0; i < chunks.size(); ++i) {
        put(index, !chunks[i] ? ~0ull : invalid == i ? 1ull << 40 : out.size(), 8);
        put(index, chunks[i] ? chunks[i]->size() : ~0ull, 8);
        if (chunks[i]) out.insert(out.end(), chunks[i]->begin(), chunks[i]->end());
    }
    put(index, vcr::crc32c(index.data(), index.size()), 4);
    out.insert(out.end(), index.begin(), index.end());
    return out;
}

struct Fixture {
    fs::path root = fs::temp_directory_path() /
        ("vcr-shard-index-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    LoopbackHttpServer server;
    std::atomic<std::uint64_t> requests{0}, bytes{0};
    std::unique_ptr<vcr::HttpClient> http;
    std::unique_ptr<vcr::ZarrStorage> storage;

    explicit Fixture(std::int64_t chunks = 2)
    {
        fs::create_directories(root);
        server.sendETags();
        server.serveDirectory(root);
        vcr::HttpOptions options;
        options.retries = 0;
        http = std::make_unique<vcr::HttpClient>(options);
        storage = std::make_unique<vcr::ZarrStorage>(server.url(), "", ".", vcr::Index{chunks}, true, true, 4096,
                                                     http.get(), requests, bytes);
    }
    ~Fixture() { std::error_code error; fs::remove_all(root, error); }

    void write(const std::string& name, const Bytes& contents) const
    {
        std::ofstream file(root / (name + ".part"), std::ios::binary);
        file.write(reinterpret_cast<const char*>(contents.data()), std::streamsize(contents.size()));
        file.close();
        fs::rename(root / (name + ".part"), root / name);
    }
    std::optional<Bytes> read(std::int64_t chunk)
    {
        Bytes body;
        if (!storage->read(std::to_string(chunk), body)) return std::nullopt;
        return body;
    }
    static bool isIndex(const LoopbackHttpServer::Request& r) { return r.header("range").starts_with("bytes=-"); }
    std::size_t indexReads(const std::string& name) const
    {
        const auto all = server.requests();
        return std::size_t(std::count_if(all.begin(), all.end(), [&](const auto& r) { return r.path == "/" + name && isIndex(r); }));
    }
};

const Bytes a0(100, 1), a1(50, 2), b0(70, 3), b1(30, 4), changed(90, 9);

void alternatingShardsReadEachIndexOnce()
{
    Fixture f;
    f.write("0", shard({a0, a1}));
    f.write("1", shard({b0, b1}));
    for (int round = 0; round < 5; ++round) {
        require(f.read(0) == a0 && f.read(2) == b0, "alternating chunk bytes");
        require(f.read(1) == a1 && f.read(3) == b1, "second chunk bytes");
    }
    require(f.indexReads("0") == 1 && f.indexReads("1") == 1, "each index is read once");
    require(f.requests == 22, "one request per chunk and one per shard index");
}

void oneShardCostsOneIndexRead()
{
    Fixture f;
    f.write("0", shard({a0, std::nullopt}));
    for (int i = 0; i < 4; ++i) require(f.read(0) == a0 && !f.read(1), "stored and absent chunk");
    require(f.requests == 5, "absent chunks of the current shard cost no request");
}

void retainedIndexesStayWithinTheirLimit()
{
    Fixture f(200000);  // 3.2 MB per index: two fit in 8 MiB
    for (int s = 0; s < 3; ++s) {
        Chunks chunks(200000);
        chunks[0] = Bytes(10, std::uint8_t(s));
        f.write(std::to_string(s), shard(chunks));
    }
    for (int s : {0, 1, 2, 1, 0}) require(f.read(s * 200000) == Bytes(10, std::uint8_t(s)), "large-index chunk");
    require(f.indexReads("1") == 1, "a recent index is retained");
    require(f.indexReads("0") == 2, "the oldest index is dropped at the limit");
}

void indexReadsOfTwoShardsOverlap()
{
    Fixture f;
    f.write("0", shard({a0, a1}));
    f.write("1", shard({b0, b1}));
    std::latch both(2);
    std::atomic<bool> overlapped{true};
    f.server.setHandler([&](const auto& r) -> std::optional<LoopbackHttpServer::Response> {
        if (Fixture::isIndex(r)) {
            both.count_down();
            for (int i = 0; i < 200 && !both.try_wait(); ++i) std::this_thread::sleep_for(std::chrono::milliseconds(10));
            if (!both.try_wait()) overlapped = false;
        }
        return std::nullopt;
    });
    std::optional<Bytes> first, second;
    std::thread one([&] { first = f.read(0); }), two([&] { second = f.read(2); });
    one.join();
    two.join();
    require(first == a0 && second == b0, "concurrent chunk bytes");
    require(overlapped, "one shard's index read does not wait for another's");
}

void concurrentReadsShareOneIndexRead()
{
    Fixture f;
    f.write("0", shard({a0, a1}));
    f.server.setHandler([](const auto& r) -> std::optional<LoopbackHttpServer::Response> {
        if (Fixture::isIndex(r)) std::this_thread::sleep_for(std::chrono::milliseconds(200));
        return std::nullopt;
    });
    std::latch start(8);
    std::atomic<int> right{0};
    std::vector<std::thread> threads;
    for (int t = 0; t < 8; ++t)
        threads.emplace_back([&, t] { start.arrive_and_wait(); right += f.read(t % 2) == (t % 2 ? a1 : a0); });
    for (auto& thread : threads) thread.join();
    require(right == 8 && f.indexReads("0") == 1, "eight readers, one index read");
}

void anotherReadersFailureIsNotShared()
{
    Fixture f;
    f.write("0", shard({a0, a1}));
    std::atomic<int> seen{0};
    f.server.setHandler([&](const auto& r) -> std::optional<LoopbackHttpServer::Response> {
        if (!Fixture::isIndex(r) || seen++ != 0) return std::nullopt;
        std::this_thread::sleep_for(std::chrono::milliseconds(200));
        return LoopbackHttpServer::Response{503, "", {}, false};
    });
    std::latch start(4);
    std::atomic<int> right{0}, failed{0};
    std::vector<std::thread> threads;
    for (int t = 0; t < 4; ++t)
        threads.emplace_back([&] {
            start.arrive_and_wait();
            try { right += f.read(0) == a0; } catch (const std::exception&) { ++failed; }
        });
    for (auto& thread : threads) thread.join();
    require(failed == 1 && right == 3, "only the read whose request failed reports it");
}

void brokenIndexIsNotRetained()
{
    for (const bool truncated : {false, true}) {
        Fixture f;
        const auto whole = shard({a0, a1});
        f.write("0", whole);
        std::atomic<int> seen{0};
        f.server.setHandler([&](const auto& r) -> std::optional<LoopbackHttpServer::Response> {
            if (!Fixture::isIndex(r) || seen++ != 0) return std::nullopt;
            std::string index(whole.end() - 36, whole.end());
            index[3] ^= 1;
            if (truncated) index.resize(20);
            return LoopbackHttpServer::Response{206, index, {{"ETag", "\"x\""}, {"Content-Range",
                "bytes " + std::to_string(whole.size() - 36) + "-" + std::to_string(whole.size() - 1) + "/" + std::to_string(whole.size())}}, false};
        });
        require(raises<std::runtime_error>([&] { f.read(0); }), "a damaged or cut index is an error");
        require(f.read(0) == a0, "the next read asks for the index again");
    }
}

void changedShardIsReadAgain()
{
    for (const bool weak : {false, true}) {
        Fixture f;
        if (weak) f.server.sendWeakETag("same");  // a tag that does not tell the revisions apart
        f.write("0", shard({a0, a1}));
        f.write("1", shard({b0, b1}));
        require(f.read(0) == a0 && f.read(2) == b0, "first revision");
        f.write("0", shard({a1, a0}));  // the same size: only the bytes and offsets differ
        require(f.read(0) == a1 && f.read(1) == a0, "the new revision, never the old offsets");
    }
}

void chunkWrittenLaterIsFound()
{
    Fixture f;
    f.write("0", shard({a0, std::nullopt}));
    f.write("1", shard({b0, b1}));
    require(f.read(0) == a0 && f.read(2) == b0, "first visit");
    f.write("0", shard({a0, changed}));
    require(f.read(1) == changed, "a chunk absent from the retained index is looked up again");
}

void invalidEntryIsReadAgain()
{
    Fixture f;
    f.write("0", shard({a0, a1}, 1));
    f.write("1", shard({b0, b1}));
    require(f.read(0) == a0 && f.read(2) == b0, "first visit");
    require(raises<std::runtime_error>([&] { f.read(1); }), "an invalid entry is an error");
    require(f.read(2) == b0, "another shard");
    f.write("0", shard({a0, a1}));
    require(f.read(1) == a1, "the repaired shard is read");
}

void removedShardIsAbsent()
{
    Fixture f;
    f.write("0", shard({a0, a1}));
    f.write("1", shard({b0, b1}));
    require(!f.read(4), "a shard that was never stored");
    require(f.read(0) == a0 && f.read(2) == b0, "first visit");
    fs::remove(f.root / "0");
    require(!f.read(0) && !f.read(1), "a removed shard holds no chunks");
}

void channelRangesFollowTheShard()
{
    constexpr std::size_t plane = 512, size = 7 * plane;
    const vcr::ChunkCodec codec{vcr::Codec::Blosc};
    vcr::EncodeOptions options;
    options.blocksize = 512;
    options.cname = "zstd";
    const auto encoded = [&](unsigned step) {
        Bytes plain(size);
        for (std::size_t i = 0; i < size; ++i) plain[i] = std::uint8_t(i * step / 7);
        return std::pair{plain, vcr::encode(codec, options, plain.data(), size, 1, {7, plane})};
    };
    const auto [plain, stored] = encoded(1);
    const auto [plainNew, storedNew] = encoded(3);
    Fixture f;
    f.write("0", shard({stored, a1}));
    f.write("1", shard({stored, b1}));
    const std::vector<std::size_t> selected{5}, relevant{5};
    const auto check = [&](const char* key, const Bytes& expected) {
        const auto result = f.storage->read_channels(key, codec, size, plane, selected, relevant);
        require(result && std::equal(result->channels.at(0).bytes->begin(), result->channels.at(0).bytes->end(),
                                     expected.begin() + 5 * plane), "channel bytes");
    };
    for (int round = 0; round < 3; ++round) { check("0", plain); check("2", plain); }
    require(f.indexReads("0") == 1 && f.indexReads("1") == 1, "channel reads keep the indexes");
    f.write("0", shard({storedNew, a1}));
    check("0", plainNew);
}

// Readers of several shards while they are replaced: every body is one of its chunk's revisions, or an error.
void replacedWhileRead()
{
    Fixture f;
    const auto publish = [&](int s, std::uint8_t tag) {
        f.write(std::to_string(s), shard({Bytes(100 + tag % 3, tag), Bytes(60, std::uint8_t(tag + 128))}));
    };
    for (int s = 0; s < 4; ++s) publish(s, 1);
    std::atomic<bool> wrong{false}, stop{false};
    std::vector<std::thread> threads;
    for (int t = 0; t < 6; ++t)
        threads.emplace_back([&, t] {
            for (int i = 0; i < 150; ++i) {
                const int chunk = (i * 5 + t * 3) % 8;
                try {
                    const auto body = f.read(chunk);
                    if (!body || body->empty()) { wrong = true; continue; }
                    const auto tag = std::uint8_t(body->front() - (chunk % 2 ? 128 : 0));
                    if (tag >= 128 || *body != Bytes(chunk % 2 ? 60 : 100 + tag % 3, body->front())) wrong = true;
                } catch (const std::runtime_error&) {}
            }
        });
    std::thread writer([&] {
        for (int i = 2; !stop; ++i) { publish(i % 4, std::uint8_t(i % 100 + 1)); std::this_thread::sleep_for(std::chrono::milliseconds(2)); }
    });
    for (auto& thread : threads) thread.join();
    stop = true;
    writer.join();
    require(!wrong, "no chunk mixes two revisions");
}
}  // namespace

int main()
{
    int failures = 0;
    const auto run = [&](const char* name, void (*test)()) {
        try { test(); std::cout << "ok      " << name << '\n'; }
        catch (const std::exception& error) { ++failures; std::cout << "FAILED  " << name << ": " << error.what() << '\n'; }
    };
#define RUN(test) run(#test, test)
    RUN(alternatingShardsReadEachIndexOnce);
    RUN(oneShardCostsOneIndexRead);
    RUN(retainedIndexesStayWithinTheirLimit);
    RUN(indexReadsOfTwoShardsOverlap);
    RUN(concurrentReadsShareOneIndexRead);
    RUN(anotherReadersFailureIsNotShared);
    RUN(brokenIndexIsNotRetained);
    RUN(changedShardIsReadAgain);
    RUN(chunkWrittenLaterIsFound);
    RUN(invalidEntryIsReadAgain);
    RUN(removedShardIsAbsent);
    RUN(channelRangesFollowTheShard);
    RUN(replacedWhileRead);
#undef RUN
    return failures != 0;
}
