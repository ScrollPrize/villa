#include <vc_reader/sampling.hpp>
#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include <doctest/doctest.h>

#include "vc/lasagna/Dataset.hpp"
#include "vc/lasagna/ChannelSampler.hpp"
#include "vc/lasagna/LasagnaNormalSampler.hpp"
#include "vc/lasagna/LineOptimizer.hpp"

#include <vc_reader/zarr.hpp>
#include <vc_reader/zarr_write.hpp>

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <future>
#include <barrier>
#include <random>
#include <string>
#include <vector>

namespace fs = std::filesystem;

namespace {

fs::path tmpDir(const std::string& tag)
{
    std::mt19937_64 rng(std::random_device{}());
    auto dir = fs::temp_directory_path() /
        ("vc_lasagna_normal_sampler_" + tag + "_" + std::to_string(rng()));
    fs::create_directories(dir);
    return dir;
}

struct DirectoryCleanup {
    fs::path path;
    ~DirectoryCleanup() { std::error_code ec; fs::remove_all(path, ec); }
};

void createU8Zarr(
    const fs::path& path,
    std::vector<size_t> shape,
    std::vector<size_t> chunks,
    const std::vector<uint8_t>* payload,
    std::optional<double> fillValue = 0.0)
{
    vcr::zarr::CreateOptions options;
    options.shape.assign(shape.begin(), shape.end());
    options.chunks.assign(chunks.begin(), chunks.end());
    options.compressor = "";
    options.fillValue = fillValue ? nlohmann::json(*fillValue) : nlohmann::json();
    auto writer = vcr::zarr::Writer::create(path, options);
    if (payload != nullptr)
        writer.writeChunk(vcr::Index(shape.size(), 0), payload->data(), payload->size());
}

void createConstantChunkedU8Zarr(
    const fs::path& path,
    const std::array<size_t, 3>& shape,
    const std::array<size_t, 3>& chunks,
    uint8_t value)
{
    auto writer = vcr::zarr::Writer::create(path, {
        .shape = {int64_t(shape[0]), int64_t(shape[1]), int64_t(shape[2])},
        .chunks = {int64_t(chunks[0]), int64_t(chunks[1]), int64_t(chunks[2])},
        .compressor = ""});
    const std::vector<uint8_t> bytes(chunks[0] * chunks[1] * chunks[2], value);
    for (size_t z = 0; z < (shape[0] + chunks[0] - 1) / chunks[0]; ++z)
        for (size_t y = 0; y < (shape[1] + chunks[1] - 1) / chunks[1]; ++y)
            for (size_t x = 0; x < (shape[2] + chunks[2] - 1) / chunks[2]; ++x)
                writer.writeChunk({int64_t(z), int64_t(y), int64_t(x)}, bytes.data(), bytes.size());
}

void writeText(const fs::path& path, const std::string& text)
{
    std::ofstream out(path);
    out << text;
}

} // namespace

TEST_CASE("LasagnaNormalSampler selects packed 4D channel groups")
{
    const auto dir = tmpDir("4d");
    const auto zarrPath = dir / "pred.zarr";
    std::vector<uint8_t> payload(3 * 2 * 2 * 2, 128);
    std::fill(payload.begin(),payload.begin()+16,255);
    createU8Zarr(zarrPath, {3, 2, 2, 2}, {3, 2, 2, 2}, &payload);
    const auto manifestPath = dir / "dataset.lasagna.json";
    writeText(manifestPath, R"({
        "version": 2,
        "packed_channel_view": true,
        "source_to_base": 1.0,
        "grad_mag_encode_scale": 255.0,
        "grad_mag_factor": 1.0,
        "groups": {
            "pred": {
                "zarr": "pred.zarr",
                "scaledown": 0,
                "channels": ["grad_mag", "nx", "ny"]
            }
        }
    })");

    const vc::lasagna::LasagnaDataset dataset = vc::lasagna::LasagnaDataset::open(manifestPath);
    const auto sample=vc::lasagna::LasagnaNormalSampler(dataset).sampleNormal({0.5,0.5,0.5});
    CHECK(sample.valid);
    CHECK(sample.normal[0]==doctest::Approx(1));
    CHECK(sample.normal[1]==doctest::Approx(0));
    CHECK(sample.normal[2]==doctest::Approx(0));
    fs::remove_all(dir);
}

TEST_CASE("Packed prediction sheet normals preserve channel identity and odd base extents")
{
    const auto dir=tmpDir("sheet_packed");
    const DirectoryCleanup cleanup{dir};
    // Channel chunking deliberately differs from total channels. Direction is
    // +X, sheet normal +Y: reading the direction by mistake must fail this test.
    auto packed=vcr::zarr::Writer::create(dir/"sd2/2",{
        .shape={7,2,2,2},.chunks={4,2,2,2},.compressor="",.fillValue=0.});
    const std::array<uint8_t,8> values{255,255,128,80,128,255,255,0};
    for(size_t c=0;c<2;++c) {
        std::vector<uint8_t> bytes(32);
        for(size_t k=0;k<4;++k)
            std::fill(bytes.begin()+8*k,bytes.begin()+8*(k+1),values[4*c+k]);
        // Only one voxel has presence, the dataset's validity channel. The
        // other seven sheet-normal corners are blank, not diagonal normals,
        // even though decoding (0,0) produces an axis.
        if(c==0) std::fill(bytes.begin()+1,bytes.begin()+8,uint8_t{0});
        if(c==1) for(size_t k=0;k<2;++k)
            std::fill(bytes.begin()+8*k+1,bytes.begin()+8*(k+1),uint8_t{0});
        packed.writeChunk({int64_t(c),0,0,0},bytes.data(),bytes.size());
    }
    writeText(dir/".zattrs",R"({"lasagna":{"version":3,"base_shape_zyx":[7,7,7],
        "source_to_base":1.0,"validity_channel":"presence","groups":{"sd2":{"scaledown":2,"zarr":"sd2/2",
        "channels":["presence","nx","ny","width","sheet_nx","sheet_ny","sheet_grad_mag"]}}}})");
    auto prediction=vc::lasagna::LasagnaDataset::open(dir);
    CHECK(prediction.manifest().raw.at("validity_channel")=="presence");
    CHECK(prediction.manifest().validityChannel=="presence");
    auto normals=vc::lasagna::fiberSheetNormalDataset(prediction);
    CHECK(normals.manifest().groups.size()==1);
    // The old sheet_grad_mag channel is carried along unused; presence validates.
    CHECK(normals.manifest().groupForChannel("grad_mag")==nullptr);
    CHECK(normals.manifest().groupForChannel("presence")!=nullptr);
    CHECK(normals.manifest().groupForChannel("unused_fiber_normal_sheet_grad_mag")!=nullptr);
    CHECK_FALSE(normals.manifest().raw.contains("grad_mag_encode_scale"));
    CHECK_NOTHROW(vc::lasagna::validateLasagnaNormalDatasetStructure(normals));
    vc::lasagna::LasagnaNormalSampler sampler(normals);
    CHECK(sampler.masksInvalidCorners());
    CHECK_FALSE(sampler.hasWindingDensity());
    CHECK_FALSE(sampler.sampleWindingDensity({2,2,2}).has_value());
    CHECK_THROWS_AS((void)sampler.normalAlignedWindingDistancesBatch({{{0,0,0},{4,4,4}}},2.,1),std::logic_error);
    const auto n=sampler.sampleNormal({2,2,2});
    REQUIRE(n.valid);
    CHECK(n.normal[0]==doctest::Approx(0));
    CHECK(n.normal[1]==doctest::Approx(1));
    CHECK(n.normal[2]==doctest::Approx(0));
    CHECK_FALSE(sampler.sampleNormal({4,4,4}).valid);
    std::vector<vc::lasagna::LasagnaNormalSampler::FloatNormalSample> sampled;
    (void)sampler.sampleNormalBatch(std::vector<cv::Vec3f>{{2,2,2},{4,4,4}},2,sampled);
    REQUIRE(sampled.size()==2);
    CHECK(sampled[0].valid);
    CHECK(sampled[0].normal[0]==doctest::Approx(0));
    CHECK(sampled[0].normal[1]==doctest::Approx(1));
    CHECK_FALSE(sampled[1].valid);
    std::vector<vc::lasagna::NormalSampleWithDerivative> doubles;
    (void)sampler.sampleNormalBatch(std::vector<cv::Vec3d>{{2,2,2},{4,4,4}},false,2,doubles);
    REQUIRE(doubles.size()==2);
    CHECK(doubles[0].sample.valid);
    CHECK(doubles[0].sample.normal[1]==doctest::Approx(1));
    CHECK_FALSE(doubles[1].sample.valid);
    // Policy sampling must preserve the corner-buffer reference exactly, with
    // channel chunking, replicated volume edges, invalid corners and bad points.
    // Each sampler reads through detached caches of its own, so the bytes one
    // policy keeps can be counted.
    vc::lasagna::LasagnaNormalSamplerOptions fusedOptions;
    fusedOptions.channelCache=true;
    const auto fusedCaches=vc::VolumeCaches::detached(1<<20);
    const auto fusedNormals=normals.withDetachedCaches(fusedCaches);
    vc::lasagna::LasagnaNormalSampler fused(fusedNormals,fusedOptions);
    auto referenceOptions=fusedOptions;
    referenceOptions.pointInterpolation=false;
    const auto referenceNormals=normals.withDetachedCaches(vc::VolumeCaches::detached(1<<20));
    vc::lasagna::LasagnaNormalSampler reference(referenceNormals,referenceOptions);
    const std::vector<cv::Vec3f> locations{{0,0,0},{2,2,2},{4,0,0},{4,4,4},
        {-1,0,0},{8,0,0},{NAN,0,0},{INFINITY,0,0},{1,2,3},{2,2,2}};
    std::vector<vc::lasagna::LasagnaNormalSampler::FloatNormalSample> policyValues,cornerValues;
    (void)fused.sampleNormalBatch(locations,1,policyValues);
    (void)reference.sampleNormalBatch(locations,1,cornerValues);
    REQUIRE(policyValues.size()==cornerValues.size());
    for(size_t i=0;i<locations.size();++i) {
        CHECK(policyValues[i].valid==cornerValues[i].valid);
        CHECK(policyValues[i].normal==cornerValues[i].normal);
    }
    CHECK(fusedCaches->memory()->nbytes()==24);
    CHECK(fusedCaches->memory()->size()==3);
    CHECK((fused.regionChannels()[0].array->cache_channels()==std::vector<int64_t>{0,4,5}));
    auto floatPacked=vcr::zarr::Writer::create(dir/"float",{
        .shape={7,2,2,2},.chunks={4,2,2,2},.dtype="<f4",.compressor="",.fillValue=0.});
    for(size_t c=0;c<2;++c) {
        std::vector<float> bytes(32);
        for(size_t k=0;k<4;++k)
            std::fill(bytes.begin()+8*k,bytes.begin()+8*(k+1),float(values[4*c+k]));
        if(c==0)std::fill(bytes.begin()+1,bytes.begin()+8,0.f);
        if(c==1)for(size_t k=0;k<2;++k)
            std::fill(bytes.begin()+8*k+1,bytes.begin()+8*(k+1),0.f);
        floatPacked.writeChunk({int64_t(c),0,0,0},reinterpret_cast<const uint8_t*>(bytes.data()),bytes.size()*sizeof(float));
    }
    auto floatManifest=normals.manifest();
    for(auto& group:floatManifest.groups) {
        group.relativeZarrKey=(dir/"float").string();
        group.sourceLocation=(dir/"float").string();
        group.zarrPath=dir/"float";
    }
    const auto floatCaches=vc::VolumeCaches::detached(1<<20);
    const auto floatDataset=normals.derived(floatManifest).withDetachedCaches(floatCaches);
    const auto floatReferenceDataset=floatDataset.withDetachedCaches(vc::VolumeCaches::detached(1<<20));
    vc::lasagna::LasagnaNormalSampler floatFused(floatDataset,fusedOptions),floatReference(floatReferenceDataset,referenceOptions);
    REQUIRE(floatFused.regionChannels()[0].float32);
    (void)floatFused.sampleNormalBatch(locations,1,policyValues);
    (void)floatReference.sampleNormalBatch(locations,1,cornerValues);
    for(size_t i=0;i<locations.size();++i) {
        CHECK(policyValues[i].valid==cornerValues[i].valid);
        CHECK(policyValues[i].normal==cornerValues[i].normal);
    }
    CHECK(floatCaches->memory()->nbytes()==96);
    auto arrays=vc::lasagna::LasagnaGroupArrays::uncached(prediction);
    const auto direction=vc::lasagna::bindLasagnaChannel(arrays,"nx");
    CHECK(vc::lasagna::sampleLasagnaChannel(direction,cv::Vec3d{2,2,2}).value()==255);
    CHECK(prediction.manifest().groupForChannel("sheet_nx")->channelIndex("sheet_nx")==4);
    auto bad=prediction.manifest(); bad.groups[0].channels.pop_back();  // drops the unused sheet_grad_mag
    {
        const vc::lasagna::LasagnaDataset badDataset(bad);
        auto badArrays=vc::lasagna::LasagnaGroupArrays::uncached(badDataset);
        CHECK_THROWS(vc::lasagna::bindLasagnaChannel(badArrays,"nx"));
    }
    CHECK_NOTHROW(vc::lasagna::fiberSheetNormalDataset(vc::lasagna::LasagnaDataset(bad)));
    bad.groups[0].channels.pop_back();  // drops sheet_ny
    CHECK_THROWS(vc::lasagna::fiberSheetNormalDataset(vc::lasagna::LasagnaDataset(bad)));
}

TEST_CASE("packed corner batches combine channels without changing corner values")
{
    using namespace vc::lasagna;
    const auto dir=tmpDir("channel_batch");
    const DirectoryCleanup cleanup{dir};
    for (bool floats : {false,true}) {
        const auto root=dir/(floats?"float":"byte"); fs::create_directories(root);
        auto writer=vcr::zarr::Writer::create(root/"pred.zarr",{
            .shape={7,3,3,3},.chunks={4,3,3,3},.dtype=floats?"<f4":"|u1",.compressor="blosc"});
        for (int c=0;c<2;++c) {
            std::vector<uint8_t> bytes(4*27);
            std::vector<float> f(4*27);
            for (size_t i=0;i<bytes.size();++i) {
                bytes[i]=uint8_t((c*108+i)%256); f[i]=bytes[i];
            }
            writer.writeChunk({c,0,0,0},floats?reinterpret_cast<const uint8_t*>(f.data()):bytes.data(),
                              floats?f.size()*sizeof(float):bytes.size());
        }
        writeText(root/"dataset.lasagna.json",R"({"version":2,"packed_channel_view":true,
            "source_to_base":1,"grad_mag_encode_scale":255,"grad_mag_factor":1,
            "groups":{"pred":{"zarr":"pred.zarr","scaledown":0,
                "channels":["extra0","extra1","extra2","extra3","nx","ny","grad_mag"]}}})");
        const auto dataset=LasagnaDataset::open(root/"dataset.lasagna.json");
        for (bool channelCache : {false,true}) {
            LasagnaGroupArrays arrays(dataset,channelCache);
            const auto nx=bindLasagnaChannel(arrays,"nx");
            const auto ny=bindLasagnaChannel(arrays,"ny");
            const auto mag=bindLasagnaChannel(arrays,"grad_mag");
            const std::vector<const LasagnaChannelBinding*> bindings{&ny,&mag,&nx,&ny};
            const std::vector<cv::Vec3f> points{{0.2f,0.4f,0.8f},{1.9f,1.4f,1.1f},{2,2,2},{-1,0,0},{0.2f,0.4f,0.8f}};
            LasagnaCornerBatch batch;
            sampleLasagnaChannelCornerBatch(bindings,points,batch);
            for(size_t b=0;b<bindings.size();++b) {
                std::vector<cv::Vec3d> doublePoints;
                for(const auto& p:points)doublePoints.emplace_back(p[0],p[1],p[2]);
                LasagnaCubes scalar;readLasagnaCubes(*bindings[b],doublePoints,scalar);
                CHECK(batch.valid==scalar.valid);
                for(size_t i=0;i<points.size();++i)if(batch.valid[i])
                    for(size_t k=0;k<8;++k)CHECK(batch.values[b][i][k]==scalar.values[i][k]);
            }
        }
        // A sampler has no cache of its own: its arrays hold their chunks in
        // the memory cache of the dataset's caches.
        LasagnaNormalSamplerOptions options;
        options.channelCache=true;
        LasagnaNormalSampler shared(dataset,options);
        const auto channels=shared.regionChannels();
        REQUIRE(channels[0].array->memory_cache());
        CHECK(channels[0].array->memory_cache()==channels[1].array->memory_cache());
        CHECK(channels[0].array->memory_cache()==dataset.caches()->memory());
        CHECK(channels[0].array->memory_cache()->max_bytes()>0);
    }
}

TEST_CASE("LasagnaNormalSampler supports 3D per-channel zarr groups and coordinate scaling")
{
    const auto dir = tmpDir("3d");
    std::vector<uint8_t> gradMag(2 * 2 * 2, 255);
    std::vector<uint8_t> nx(2 * 2 * 2, 255);
    std::vector<uint8_t> ny(2 * 2 * 2, 128);
    createU8Zarr(dir / "grad_mag.zarr", {2, 2, 2}, {2, 2, 2}, &gradMag);
    createU8Zarr(dir / "nx.zarr", {2, 2, 2}, {2, 2, 2}, &nx);
    createU8Zarr(dir / "ny.zarr", {2, 2, 2}, {2, 2, 2}, &ny);
    const auto manifestPath = dir / "dataset.lasagna.json";
    writeText(manifestPath, R"({
        "version": 2,
        "source_to_base": 2.0,
        "grad_mag_encode_scale": 255.0,
        "grad_mag_factor": 1.0,
        "groups": {
            "grad_mag_group": {"zarr": "grad_mag.zarr", "scaledown": 1, "channels": ["grad_mag"]},
            "nx_group": {"zarr": "nx.zarr", "scaledown": 1, "channels": ["nx"]},
            "ny_group": {"zarr": "ny.zarr", "scaledown": 1, "channels": ["ny"]}
        }
    })");

    vc::lasagna::LasagnaDataset dataset = vc::lasagna::LasagnaDataset::open(manifestPath);
    vc::lasagna::LasagnaNormalSampler sampler(dataset);

    const auto sample = sampler.sampleNormal({4.0, 4.0, 4.0});

    REQUIRE(sample.valid);
    CHECK(sample.normal[0] == doctest::Approx(1.0));
    CHECK(sample.normal[1] == doctest::Approx(0.0));
    CHECK(sample.normal[2] == doctest::Approx(0.0));

    vc::lasagna::LasagnaDataset scaledDataset =
        vc::lasagna::LasagnaDataset::open(manifestPath, {4.0});
    vc::lasagna::LasagnaNormalSampler scaledSampler(scaledDataset);
    const auto scaledSample = scaledSampler.sampleNormal({1.0, 1.0, 1.0});
    REQUIRE(scaledSample.valid);
    CHECK(scaledSample.normal[0] == doctest::Approx(sample.normal[0]));
    CHECK(scaledSample.normal[1] == doctest::Approx(sample.normal[1]));
    CHECK(scaledSample.normal[2] == doctest::Approx(sample.normal[2]));
    fs::remove_all(dir);
}

TEST_CASE("LasagnaNormalSampler integrates decoded grad_mag as winding distance")
{
    const auto dir = tmpDir("winding_distance");
    std::vector<uint8_t> gradMag(2 * 2 * 2, 100);
    std::vector<uint8_t> nx(2 * 2 * 2, 255);
    std::vector<uint8_t> ny(2 * 2 * 2, 128);
    createU8Zarr(dir / "grad_mag.zarr", {2, 2, 2}, {2, 2, 2}, &gradMag);
    createU8Zarr(dir / "nx.zarr", {2, 2, 2}, {2, 2, 2}, &nx);
    createU8Zarr(dir / "ny.zarr", {2, 2, 2}, {2, 2, 2}, &ny);
    const auto manifestPath = dir / "dataset.lasagna.json";
    writeText(manifestPath, R"({
        "version": 2,
        "grad_mag_encode_scale": 100.0,
        "grad_mag_factor": 1.0,
        "groups": {
            "grad_mag_group": {"zarr": "grad_mag.zarr", "scaledown": 0, "channels": ["grad_mag"]},
            "nx_group": {"zarr": "nx.zarr", "scaledown": 0, "channels": ["nx"]},
            "ny_group": {"zarr": "ny.zarr", "scaledown": 0, "channels": ["ny"]}
        }
    })");

    vc::lasagna::LasagnaDataset dataset = vc::lasagna::LasagnaDataset::open(manifestPath);
    vc::lasagna::LasagnaNormalSampler sampler(dataset);

    const auto density = sampler.sampleWindingDensity({0.5, 0.5, 0.5});
    REQUIRE(density.has_value());
    CHECK(*density == doctest::Approx(1.0));
    CHECK(sampler.windingDistance({0.0, 0.0, 0.0}, {1.0, 0.0, 0.0}, 0.25) ==
          doctest::Approx(1.0));
    CHECK(sampler.normalAlignedWindingDistance(
              {0.0, 0.0, 0.0}, {1.0, 0.0, 0.0}, 0.25) ==
          doctest::Approx(1.0));
    CHECK(sampler.windingDistance(
              {0.0, 0.0, 0.0}, {0.0, 1.0, 0.0}, 0.25) ==
          doctest::Approx(1.0));
    CHECK(sampler.normalAlignedWindingDistance(
              {0.0, 0.0, 0.0}, {0.0, 1.0, 0.0}, 0.25) ==
          doctest::Approx(0.0).epsilon(1.0e-9));
    const std::vector<std::pair<cv::Vec3d, cv::Vec3d>> connectors{
        {{0.0, 0.0, 0.0}, {1.0, 0.0, 0.0}},
        {{0.0, 0.0, 0.0}, {0.0, 1.0, 0.0}},
        {{0.5, 0.5, 0.5}, {0.5, 0.5, 0.5}},
    };
    const auto batchOne = sampler.normalAlignedWindingDistancesBatch(
        connectors, 0.25, 1);
    const auto batchFour = sampler.normalAlignedWindingDistancesBatch(
        connectors, 0.25, 4);
    REQUIRE(batchOne.size() == connectors.size());
    REQUIRE(batchFour.size() == batchOne.size());
    CHECK(batchOne[0] == doctest::Approx(1.0).epsilon(1.0e-6));
    CHECK(batchOne[1] == doctest::Approx(0.0).epsilon(1.0e-6));
    CHECK(batchOne[2] == doctest::Approx(0.0));
    for (std::size_t index = 0; index < batchOne.size(); ++index)
        CHECK(batchFour[index] == batchOne[index]);
    fs::remove_all(dir);
}

TEST_CASE("Batched aligned winding tracks scalar sampling on varying fields")
{
    const auto dir = tmpDir("winding_batch_varying");
    std::vector<uint8_t> gradMag(4 * 4 * 4);
    std::vector<uint8_t> nx(4 * 4 * 4);
    std::vector<uint8_t> ny(4 * 4 * 4);
    for (size_t index = 0; index < gradMag.size(); ++index) {
        gradMag[index] = static_cast<uint8_t>(40 + index * 3 % 180);
        nx[index] = static_cast<uint8_t>(80 + index * 5 % 150);
        ny[index] = static_cast<uint8_t>(50 + index * 7 % 180);
    }
    createU8Zarr(dir / "grad_mag.zarr", {4, 4, 4}, {4, 4, 4}, &gradMag);
    createU8Zarr(dir / "nx.zarr", {4, 4, 4}, {4, 4, 4}, &nx);
    createU8Zarr(dir / "ny.zarr", {4, 4, 4}, {4, 4, 4}, &ny);
    const auto manifestPath = dir / "dataset.lasagna.json";
    writeText(manifestPath, R"({
        "version": 2,
        "grad_mag_encode_scale": 100.0,
        "grad_mag_factor": 1.0,
        "groups": {
            "grad_mag_group": {"zarr": "grad_mag.zarr", "scaledown": 0, "channels": ["grad_mag"]},
            "nx_group": {"zarr": "nx.zarr", "scaledown": 0, "channels": ["nx"]},
            "ny_group": {"zarr": "ny.zarr", "scaledown": 0, "channels": ["ny"]}
        }
    })");

    const auto dataset = vc::lasagna::LasagnaDataset::open(manifestPath);
    vc::lasagna::LasagnaNormalSampler sampler(dataset);
    const std::vector<std::pair<cv::Vec3d, cv::Vec3d>> connectors{
        {{0.17, 0.31, 0.44}, {2.73, 1.82, 2.19}},
        {{2.61, 0.23, 1.11}, {0.29, 2.54, 2.77}},
        {{0.41, 2.49, 0.38}, {2.45, 0.52, 2.63}},
    };
    const auto batchOne = sampler.normalAlignedWindingDistancesBatch(
        connectors, 0.37, 1);
    const auto batchFour = sampler.normalAlignedWindingDistancesBatch(
        connectors, 0.37, 4);
    vc::lasagna::LasagnaNormalSamplerOptions referenceOptions;
    referenceOptions.windingPointInterpolation=false;
    vc::lasagna::LasagnaNormalSampler reference(dataset,referenceOptions);
    const auto referenceBatch=reference.normalAlignedWindingDistancesBatch(connectors,0.37,1);
    REQUIRE(batchOne.size() == connectors.size());
    REQUIRE(batchFour.size() == connectors.size());
    for (size_t index = 0; index < connectors.size(); ++index) {
        const double scalar = sampler.normalAlignedWindingDistance(
            connectors[index].first, connectors[index].second, 0.37);
        CHECK(batchOne[index] == doctest::Approx(scalar).epsilon(2.0e-5));
        CHECK(batchFour[index] == batchOne[index]);
        CHECK(batchOne[index] == referenceBatch[index]);
    }
    fs::remove_all(dir);
}

TEST_CASE("Interpolated winding samples preserve independent chunk layouts and bounded tiles")
{
    const auto dir=tmpDir("winding_independent_chunks");
    createConstantChunkedU8Zarr(dir/"density",{12,12,12},{5,4,3},255);
    createConstantChunkedU8Zarr(dir/"nx",{12,12,12},{3,4,5},220);
    auto writer=vcr::zarr::Writer::create(dir/"ny",{
        .shape={1,12,12,12},.chunks={1,4,3,2},.dtype="<f4",.compressor=""});
    const std::vector<float> bytes(4*3*2,128.f);
    for(int64_t z=0;z<3;++z)for(int64_t y=0;y<4;++y)for(int64_t x=0;x<6;++x)
        writer.writeChunk({0,z,y,x},reinterpret_cast<const uint8_t*>(bytes.data()),bytes.size()*sizeof(float));
    writeText(dir/"dataset.lasagna.json",R"({"version":2,"packed_channel_view":true,"grad_mag_encode_scale":100.0,"grad_mag_factor":1.0,
        "groups":{"density":{"zarr":"density","scaledown":0,"channels":["grad_mag"]},
                  "nx":{"zarr":"nx","scaledown":0,"channels":["nx"]},
                  "ny":{"zarr":"ny","scaledown":0,"channels":["ny"]}}})");
    const auto dataset=vc::lasagna::LasagnaDataset::open(dir/"dataset.lasagna.json");
    vc::lasagna::LasagnaNormalSamplerOptions directOptions;directOptions.readerThreads=4;
    vc::lasagna::LasagnaNormalSampler direct(dataset,directOptions);
    vc::lasagna::LasagnaNormalSamplerOptions referenceOptions;
    referenceOptions.windingPointInterpolation=false;referenceOptions.readerThreads=1;
    vc::lasagna::LasagnaNormalSampler reference(dataset,referenceOptions);
    std::vector<std::pair<cv::Vec3d,cv::Vec3d>> connectors;
    for(size_t i=0;i<1025;++i)
        connectors.push_back({{0.17,0.31,double(i%10)+0.44},{10.73,9.82,double(i%10)+0.19}});
    connectors.push_back({{11,11,11},{1,1,1}});
    connectors.push_back({{-1,0,0},{1,1,1}});
    connectors.push_back({{NAN,0,0},{1,1,1}});
    connectors.push_back({{1,1,1},{1,1,1}});
    const auto actual=direct.normalAlignedWindingDistancesBatch(connectors,0.37,4);
    const auto repeated=direct.normalAlignedWindingDistancesBatch(connectors,0.37,4);
    std::vector<std::pair<cv::Vec3d,cv::Vec3d>> expanded;
    for(int copy=0;copy<4;++copy)expanded.insert(expanded.end(),connectors.begin(),connectors.end());
    const auto expandedValues=direct.normalAlignedWindingDistancesBatch(expanded,0.37,4);
    for(size_t i=0;i<expandedValues.size();++i)CHECK(expandedValues[i]==actual[i%actual.size()]);
    const auto expected=reference.normalAlignedWindingDistancesBatch(connectors,0.37,1);
    vc::lasagna::LasagnaNormalSamplerOptions tiledOptions;
    tiledOptions.windingRegionBaseVoxels=2.;tiledOptions.windingBatchPoints=17;
    vc::lasagna::LasagnaNormalSampler tiled(dataset,tiledOptions);
    const auto tiledValues=tiled.normalAlignedWindingDistancesBatch(connectors,0.37,4);
    REQUIRE(actual.size()==expected.size());
    REQUIRE(tiledValues.size()==actual.size());
    for(size_t i=0;i<actual.size();++i){CHECK(actual[i]==expected[i]);CHECK(tiledValues[i]==actual[i]);CHECK(repeated[i]==actual[i]);}
    fs::remove_all(dir);
}

TEST_CASE("LasagnaNormalSampler interpolates unoriented normal tensors")
{
    const auto dir = tmpDir("tensor_interp");
    std::vector<uint8_t> gradMag(2 * 2 * 2, 255);
    std::vector<uint8_t> nx{
        255, 1,
        255, 1,
        255, 1,
        255, 1,
    };
    std::vector<uint8_t> ny(2 * 2 * 2, 128);
    createU8Zarr(dir / "grad_mag.zarr", {2, 2, 2}, {2, 2, 2}, &gradMag);
    createU8Zarr(dir / "nx.zarr", {2, 2, 2}, {2, 2, 2}, &nx);
    createU8Zarr(dir / "ny.zarr", {2, 2, 2}, {2, 2, 2}, &ny);
    const auto manifestPath = dir / "dataset.lasagna.json";
    writeText(manifestPath, R"({
        "version": 2,
        "grad_mag_encode_scale": 255.0,
        "grad_mag_factor": 1.0,
        "groups": {
            "grad_mag_group": {"zarr": "grad_mag.zarr", "scaledown": 0, "channels": ["grad_mag"]},
            "nx_group": {"zarr": "nx.zarr", "scaledown": 0, "channels": ["nx"]},
            "ny_group": {"zarr": "ny.zarr", "scaledown": 0, "channels": ["ny"]}
        }
    })");

    vc::lasagna::LasagnaDataset dataset = vc::lasagna::LasagnaDataset::open(manifestPath);
    vc::lasagna::LasagnaNormalSampler sampler(dataset);

    const auto sample = sampler.sampleNormal({0.5, 0.5, 0.5});

    REQUIRE(sample.valid);
    CHECK(std::abs(sample.normal[0]) == doctest::Approx(1.0).epsilon(1.0e-9));
    CHECK(sample.normal[1] == doctest::Approx(0.0).epsilon(1.0e-9));
    CHECK(sample.normal[2] == doctest::Approx(0.0).epsilon(1.0e-9));
    fs::remove_all(dir);
}

TEST_CASE("validity masks companion corners without diluting width or presence")
{
    using namespace vc::lasagna;
    const auto dir=tmpDir("valid_corners");
    std::vector<uint8_t> mask(8,0),nx(8,0),ny(8,0),width(8,0);
    mask[0]=255; nx[0]=255; ny[0]=128; width[0]=40;
    createU8Zarr(dir/"mask.zarr",{2,2,2},{2,2,2},&mask);
    createU8Zarr(dir/"nx.zarr",{2,2,2},{2,2,2},&nx);
    createU8Zarr(dir/"ny.zarr",{2,2,2},{2,2,2},&ny);
    createU8Zarr(dir/"width.zarr",{2,2,2},{2,2,2},&width);
    writeText(dir/"dataset.lasagna.json",R"({"version":2,"mask_invalid_normal_corners":true,
        "grad_mag_encode_scale":255,"grad_mag_factor":1,"groups":{
        "m":{"zarr":"mask.zarr","scaledown":0,"channels":["grad_mag"]},
        "x":{"zarr":"nx.zarr","scaledown":0,"channels":["nx"]},
        "y":{"zarr":"ny.zarr","scaledown":0,"channels":["ny"]},
        "w":{"zarr":"width.zarr","scaledown":0,"channels":["width"]}}})");
    auto dataset=LasagnaDataset::open(dir/"dataset.lasagna.json");
    LasagnaGroupArrays arrays(dataset);
    const auto m=bindLasagnaChannel(arrays,"grad_mag");
    const auto w=bindLasagnaChannel(arrays,"width");
    std::vector<std::vector<float>> out;
    sampleLasagnaVectorBatch({w},{{.5f,.5f,.5f},{1,1,1},{0,0,0}},out,false,&m);
    REQUIRE(out[0].size()==1); CHECK(out[0][0]==doctest::Approx(40));
    CHECK(out[1].empty()); REQUIRE(out[2].size()==1); CHECK(out[2][0]==doctest::Approx(40));
    CHECK(*sampleLasagnaChannel(m,cv::Vec3d(.5,.5,.5))==doctest::Approx(255./8));
    // The scalar form is Array::sample_linear; the cube form stays for tensors and masks.
    std::mt19937 rng(7);
    std::uniform_real_distribution<double> at(0.,1.);
    double largest=0;
    for(int i=0;i<2000;++i) {
        const cv::Vec3d p(at(rng),at(rng),at(rng));
        LasagnaCubes cubes;
        readLasagnaCubes(m,std::span(&p,1),cubes);
        largest=std::max(largest,std::abs(*sampleLasagnaChannel(m,p)-vcr::sampling::trilinear(cubes.values[0],cubes.fractionsXYZ[0])));
    }
    MESSAGE("largest scalar difference from the cube form: " << largest);
    CHECK(largest<1e-12);
    CHECK_FALSE(sampleLasagnaChannel(m,cv::Vec3d(1.5,.5,.5)).has_value());
    LasagnaNormalSampler sampler(dataset);
    auto n=sampler.sampleNormal({.5,.5,.5});
    REQUIRE(n.valid); CHECK(std::abs(n.normal[0])==doctest::Approx(1));
    CHECK_FALSE(sampler.sampleNormal({1,1,1}).valid);
    std::array<uint8_t,8> a{},b{},v{};
    a[0]=255;b[0]=128;v[0]=255;
    auto weights=vcr::sampling::cornerWeights({.5f,.5f,.5f});
    auto axis=interpolateLasagnaCompactAxisCorners(a,b,validLasagnaCornerWeights(weights,v));
    CHECK(std::abs(axis[0])==doctest::Approx(1)); CHECK(std::abs(axis[1])<1e-6);
    auto zero=interpolateLasagnaCompactAxisCorners(a,b,validLasagnaCornerWeights(vcr::sampling::cornerWeights({1,1,1}),v));
    CHECK(zero.dot(zero)==doctest::Approx(0));
    v.fill(255); CHECK(validLasagnaCornerWeights(weights,v)==weights);
    CHECK(sampler.masksInvalidCorners());
    auto legacyManifest=dataset.manifest();
    legacyManifest.raw["mask_invalid_normal_corners"]=false;
    LasagnaDataset legacyDataset(std::move(legacyManifest));
    LasagnaNormalSampler legacy(legacyDataset);
    CHECK_FALSE(legacy.masksInvalidCorners());
    const auto legacyNormal=legacy.sampleNormal({.5,.5,.5});
    REQUIRE(legacyNormal.valid);
    const auto legacyAxis=interpolateLasagnaCompactAxisCorners(a,b,weights);
    CHECK(std::abs(cv::Vec3d(legacyAxis).dot(legacyNormal.normal))==doctest::Approx(1).epsilon(1e-5));
    CHECK(std::abs(legacyNormal.normal[1])>.1);
    fs::remove_all(dir);
}

TEST_CASE("Chunk validity marks stored chunks valid and absent chunks invalid")
{
    using namespace vc::lasagna;
    const auto dir=tmpDir("chunk_validity");
    const DirectoryCleanup cleanup{dir};
    // Two spatial chunks along x; only the first is stored. Presence is zero
    // everywhere: with chunk validity it does not decide validity.
    auto packed=vcr::zarr::Writer::create(dir/"sd0/0",{
        .shape={6,2,2,4},.chunks={6,2,2,2},.compressor="",.fillValue=0.});
    std::vector<uint8_t> bytes(6*8,0);
    const std::array<uint8_t,6> constants{0,255,128,40,128,255};  // presence,nx,ny,width,sheet_nx,sheet_ny
    for(size_t c=0;c<6;++c)std::fill(bytes.begin()+8*c,bytes.begin()+8*(c+1),constants[c]);
    packed.writeChunk({0,0,0,0},bytes.data(),bytes.size());
    writeText(dir/".zattrs",R"({"lasagna":{"version":3,"base_shape_zyx":[2,2,4],
        "source_to_base":1.0,"validity_channel":"chunks","groups":{"sd0":{"scaledown":0,"zarr":"sd0/0",
        "channels":["presence","nx","ny","width","sheet_nx","sheet_ny"]}}}})");
    auto prediction=LasagnaDataset::open(dir);
    CHECK(prediction.manifest().validityByChunks());
    auto normals=fiberSheetNormalDataset(prediction);
    CHECK_NOTHROW(validateLasagnaNormalDatasetStructure(normals));
    LasagnaNormalSampler sampler(normals);
    const auto channels=sampler.regionChannels();
    CHECK(channels[0].chunkValidity);
    CHECK(channels[0].array==channels[1].array);
    CHECK(sampleLasagnaChannel(channels[0],cv::Vec3d{0.5,0.5,0.5}).value()==255);
    CHECK(sampleLasagnaChannel(channels[0],cv::Vec3d{2.5,0.5,0.5}).value()==0);
    // Inside the stored chunk the sheet normal (+Y) is valid despite presence 0.
    const auto inside=sampler.sampleNormal({0.5,0.5,0.5});
    REQUIRE(inside.valid);
    CHECK(inside.normal[1]==doctest::Approx(1));
    // Inside the absent chunk every corner is invalid.
    CHECK_FALSE(sampler.sampleNormal({2.5,0.5,0.5}).valid);
    // Straddling the chunk boundary: the absent chunk's corners are masked out,
    // the stored chunk's corners still give the normal.
    const auto edge=sampler.sampleNormal({1.5,0.5,0.5});
    REQUIRE(edge.valid);
    CHECK(edge.normal[1]==doctest::Approx(1));
    std::vector<LasagnaNormalSampler::FloatNormalSample> batch;
    (void)sampler.sampleNormalBatch(std::vector<cv::Vec3f>{{0.5f,0.5f,0.5f},{2.5f,0.5f,0.5f},{1.5f,0.5f,0.5f}},2,batch);
    REQUIRE(batch.size()==3);
    CHECK(batch[0].valid);CHECK_FALSE(batch[1].valid);CHECK(batch[2].valid);
    std::vector<NormalSampleWithDerivative> doubles;
    (void)sampler.sampleNormalBatch(std::vector<cv::Vec3d>{{0.5,0.5,0.5},{2.5,0.5,0.5}},false,2,doubles);
    REQUIRE(doubles.size()==2);
    CHECK(doubles[0].sample.valid);CHECK_FALSE(doubles[1].sample.valid);
    // Validity boxes: one byte per voxel from chunk existence, 0 outside the grid.
    std::vector<uint8_t> box;
    readLasagnaChunkValidityBox(channels[0],{0,0,0},{5,1,1},box);
    CHECK(box==std::vector<uint8_t>{255,255,0,0,0});
    std::vector<uint8_t> interleaved;
    readLasagnaChannelBox({&channels[0],&channels[1]},{1,0,0},{2,1,1},interleaved);
    CHECK(interleaved==std::vector<uint8_t>{255,128,0,0});
    // A channel named like the chunk marker is rejected.
    writeText(dir/"bad.json",R"({"lasagna":{"version":3,"base_shape_zyx":[2,2,4],
        "source_to_base":1.0,"validity_channel":"chunks","groups":{"sd0":{"scaledown":0,"zarr":"sd0/0",
        "channels":["presence","nx","ny","width","sheet_nx","chunks"]}}}})");
    CHECK_THROWS(LasagnaDatasetManifest::parseFile(dir/"bad.json"));
}

TEST_CASE("LasagnaNormalSampler requires a validity channel")
{
    const auto dir = tmpDir("missing_grad_mag_channel");
    std::vector<uint8_t> nx(2 * 2 * 2, 128);
    std::vector<uint8_t> ny(2 * 2 * 2, 128);
    createU8Zarr(dir / "nx.zarr", {2, 2, 2}, {2, 2, 2}, &nx);
    createU8Zarr(dir / "ny.zarr", {2, 2, 2}, {2, 2, 2}, &ny);
    const auto manifestPath = dir / "dataset.lasagna.json";
    writeText(manifestPath, R"({
        "version": 2,
        "groups": {
            "nx_group": {"zarr": "nx.zarr", "scaledown": 0, "channels": ["nx"]},
            "ny_group": {"zarr": "ny.zarr", "scaledown": 0, "channels": ["ny"]}
        }
    })");

    vc::lasagna::LasagnaDataset dataset = vc::lasagna::LasagnaDataset::open(manifestPath);
    CHECK_THROWS_AS(vc::lasagna::LasagnaNormalSampler(dataset), std::runtime_error);
    fs::remove_all(dir);
}

TEST_CASE("LasagnaNormalSampler requires explicit grad_mag scale metadata")
{
    const auto dir = tmpDir("missing_grad_mag_scale");
    std::vector<uint8_t> payload(2 * 2 * 2, 128);
    createU8Zarr(dir / "grad_mag.zarr", {2, 2, 2}, {2, 2, 2}, &payload);
    createU8Zarr(dir / "nx.zarr", {2, 2, 2}, {2, 2, 2}, &payload);
    createU8Zarr(dir / "ny.zarr", {2, 2, 2}, {2, 2, 2}, &payload);
    const auto manifestPath = dir / "dataset.lasagna.json";
    writeText(manifestPath, R"({
        "version": 2,
        "groups": {
            "grad_mag_group": {"zarr": "grad_mag.zarr", "scaledown": 0, "channels": ["grad_mag"]},
            "nx_group": {"zarr": "nx.zarr", "scaledown": 0, "channels": ["nx"]},
            "ny_group": {"zarr": "ny.zarr", "scaledown": 0, "channels": ["ny"]}
        }
    })");

    vc::lasagna::LasagnaDataset dataset = vc::lasagna::LasagnaDataset::open(manifestPath);
    CHECK_THROWS_AS(vc::lasagna::LasagnaNormalSampler(dataset), std::runtime_error);
    fs::remove_all(dir);
}

TEST_CASE("LasagnaNormalSampler reports invalid samples for missing chunks and zero grad_mag")
{
    const auto dir = tmpDir("invalid");
    std::vector<uint8_t> zeroGradMag(2 * 2 * 2, 0);
    std::vector<uint8_t> normals(2 * 2 * 2, 128);
    createU8Zarr(dir / "zero_grad_mag.zarr", {2, 2, 2}, {2, 2, 2}, &zeroGradMag);
    createU8Zarr(dir / "zero_nx.zarr", {2, 2, 2}, {2, 2, 2}, &normals);
    createU8Zarr(dir / "zero_ny.zarr", {2, 2, 2}, {2, 2, 2}, &normals);
    createU8Zarr(dir / "missing_grad_mag.zarr", {2, 2, 2}, {2, 2, 2}, nullptr);
    createU8Zarr(dir / "missing_nx.zarr", {2, 2, 2}, {2, 2, 2}, nullptr);
    createU8Zarr(dir / "missing_ny.zarr", {2, 2, 2}, {2, 2, 2}, nullptr);

    const auto zeroManifest = dir / "zero.lasagna.json";
    writeText(zeroManifest, R"({
        "version": 2,
        "grad_mag_encode_scale": 255.0,
        "grad_mag_factor": 1.0,
        "groups": {
            "grad_mag_group": {"zarr": "zero_grad_mag.zarr", "scaledown": 0, "channels": ["grad_mag"]},
            "nx_group": {"zarr": "zero_nx.zarr", "scaledown": 0, "channels": ["nx"]},
            "ny_group": {"zarr": "zero_ny.zarr", "scaledown": 0, "channels": ["ny"]}
        }
    })");
    vc::lasagna::LasagnaDataset zeroDataset = vc::lasagna::LasagnaDataset::open(zeroManifest);
    vc::lasagna::LasagnaNormalSampler zeroSampler(zeroDataset);
    CHECK_FALSE(zeroSampler.sampleNormal({1.0, 1.0, 1.0}).valid);

    const auto missingManifest = dir / "missing.lasagna.json";
    writeText(missingManifest, R"({
        "version": 2,
        "grad_mag_encode_scale": 255.0,
        "grad_mag_factor": 1.0,
        "groups": {
            "grad_mag_group": {"zarr": "missing_grad_mag.zarr", "scaledown": 0, "channels": ["grad_mag"]},
            "nx_group": {"zarr": "missing_nx.zarr", "scaledown": 0, "channels": ["nx"]},
            "ny_group": {"zarr": "missing_ny.zarr", "scaledown": 0, "channels": ["ny"]}
        }
    })");
    vc::lasagna::LasagnaDataset missingDataset = vc::lasagna::LasagnaDataset::open(missingManifest);
    vc::lasagna::LasagnaNormalSampler missingSampler(missingDataset);
    CHECK_FALSE(missingSampler.sampleNormal({1.0, 1.0, 1.0}).valid);

    fs::remove_all(dir);
}

TEST_CASE("LasagnaNormalSampler integrates with LineOptimizer")
{
    const auto dir = tmpDir("optimizer");
    std::vector<uint8_t> gradMag(4 * 4 * 4, 255);
    std::vector<uint8_t> normals(4 * 4 * 4, 128);
    createU8Zarr(dir / "grad_mag.zarr", {4, 4, 4}, {4, 4, 4}, &gradMag);
    createU8Zarr(dir / "nx.zarr", {4, 4, 4}, {4, 4, 4}, &normals);
    createU8Zarr(dir / "ny.zarr", {4, 4, 4}, {4, 4, 4}, &normals);
    const auto manifestPath = dir / "dataset.lasagna.json";
    writeText(manifestPath, R"({
        "version": 2,
        "source_to_base": 100.0,
        "grad_mag_encode_scale": 255.0,
        "grad_mag_factor": 1.0,
        "groups": {
            "grad_mag_group": {"zarr": "grad_mag.zarr", "scaledown": 0, "channels": ["grad_mag"]},
            "nx_group": {"zarr": "nx.zarr", "scaledown": 0, "channels": ["nx"]},
            "ny_group": {"zarr": "ny.zarr", "scaledown": 0, "channels": ["ny"]}
        }
    })");

    vc::lasagna::LasagnaDataset dataset = vc::lasagna::LasagnaDataset::open(manifestPath);
    vc::lasagna::LasagnaNormalSampler sampler(dataset);
    vc::lasagna::LineOptimizer optimizer(sampler);

    vc::lasagna::LineOptimizationConfig config;
    config.segmentsPerSide = 1;
    config.segmentLength = 50.0;
    config.maxIterations = 5;
    const auto result = optimizer.optimizeFromSeed({100.0, 100.0, 100.0}, config);

    CHECK(result.line.points.size() == 3);
    CHECK(result.report.validNormalSamples > 0);
    CHECK(result.line.points[1].sampledNormal.valid);
    CHECK(result.line.points[1].sampledNormal.normal[2] == doctest::Approx(1.0));
    fs::remove_all(dir);
}
