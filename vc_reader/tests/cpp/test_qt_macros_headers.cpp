// Compile and unit smoke test guarding public vc_reader headers against Qt keyword macros
// (built with -Dslots= -Dsignals=public -Demit=, as in Qt6 targets without QT_NO_KEYWORDS),
// plus FIPS 180-4 SHA-256 test vectors and ChannelPolicy receipt-retention invariants.
#include <vc_reader/activity.hpp>
#include <vc_reader/array.hpp>
#include <vc_reader/file_ownership.hpp>
#include <vc_reader/zarr.hpp>
#include <vc_reader/reader.hpp>
#include <vc_reader/source_reader.hpp>
#include <vc_reader/native/zarr_storage.hpp>
#include <vc_reader/native/shard_index.hpp>
#include <vc_reader/native/channel_policy.hpp>

#include <cstdio>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

std::string hex_digest(const std::array<std::uint8_t, 32>& d)
{
    static constexpr char hex[] = "0123456789abcdef";
    std::string out(64, '\0');
    for (std::size_t i = 0; i < 32; ++i) {
        out[2 * i] = hex[d[i] >> 4];
        out[2 * i + 1] = hex[d[i] & 0x0fu];
    }
    return out;
}

void check_sha256_vectors()
{
    auto hash_str = [](std::string_view s) {
        return hex_digest(vcr::sha256_bytes(reinterpret_cast<const std::uint8_t*>(s.data()), s.size()));
    };
    // FIPS 180-4 / NIST CAVP standard test vectors across padding boundaries (0, 3, 55, 56, 63, 64, 1000000)
    if (hex_digest(vcr::sha256_bytes(nullptr, 0)) !=
        "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855")
        throw std::runtime_error("SHA-256 empty vector mismatch");
    if (hash_str("abc") !=
        "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad")
        throw std::runtime_error("SHA-256 'abc' vector mismatch");
    if (hash_str(std::string(55, 'a')) !=
        "9f4390f8d30c2dd92ec9f095b65e2b9ae9b0a925a5258e241c9f1e910f734318")
        throw std::runtime_error("SHA-256 55-byte boundary vector mismatch");
    if (hash_str("abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq") !=
        "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1")
        throw std::runtime_error("SHA-256 56-byte boundary vector mismatch");
    if (hash_str(std::string(63, 'a')) !=
        "7d3e74a05d7db15bce4ad9ec0658ea98e3f06eeecf16b4c6fff2da457ddc2f34")
        throw std::runtime_error("SHA-256 63-byte boundary vector mismatch");
    if (hash_str(std::string(64, 'a')) !=
        "ffe054fe7ae0cb6dc65c3af9b61d5209f439851db43d0ba5997337df154668eb")
        throw std::runtime_error("SHA-256 64-byte block vector mismatch");
    const std::vector<std::uint8_t> million_a(1000000, static_cast<std::uint8_t>('a'));
    if (hex_digest(vcr::sha256_bytes(million_a.data(), million_a.size())) !=
        "cdc76e5c9914fb9281a1c7e284d73e67f1809a48a497200e046d39ccc7112cd0")
        throw std::runtime_error("SHA-256 1M 'a' vector mismatch");
}

void check_channel_policy_receipts()
{
    vcr::ChannelPolicy policy;
    auto live_chunk = std::make_shared<const vcr::Chunk>(std::vector<std::uint8_t>(16, 42));
    vcr::ChannelPolicy::ActiveReadScope watch;
    watch.start(policy, {"arr|0/16"});

    vcr::CompletedFill target;
    target.revision = vcr::ShardRevision{true, true, "http://host/c/0/0", "\"v0\"", {}, 1024, 1, true};
    target.sha256 = vcr::sha256_bytes(live_chunk->data(), live_chunk->size());
    target.chunk = live_chunk;
    policy.record_completed_fill("arr|0/16", target);

    // Flood global 1 MiB LRU with 5,000 unrelated keys and verify budget + active-watch survival
    for (int i = 0; i < 5000; ++i) {
        vcr::CompletedFill noise;
        noise.revision = vcr::ShardRevision{true, true, "http://host/c/0/1", "\"v0\"", {}, 1024, 1, true};
        noise.write_root = "/tmp/cache";
        policy.record_completed_fill("arr|1/" + std::to_string(i), std::move(noise));
    }
    if (policy.completed_fills.bytes() > vcr::ChannelPolicy::kCompletedFillBudget)
        throw std::runtime_error("completed_fills exceeded 1 MiB budget");
    if (policy.lookup_completed_fills("arr|0/16", "http://host/c/0/0", watch.get()).empty())
        throw std::runtime_error("active watch lost receipt under cross-key LRU eviction");

    watch.reset();
    if (!policy.active_watches_.empty())
        throw std::runtime_error("ActiveReadScope failed to unlink watch");
}

}  // namespace

int main()
{
    check_sha256_vectors();
    check_channel_policy_receipts();
    return 0;
}
