#include <cstring>
#include <iostream>
#include <random>

#include "TargetContext.hpp"
#include "vc/core/util/CudaSampling.hpp"
#include "vc/core/util/Surface.hpp"
#include "vc/core/util/QuadSurface.hpp"
#include "vc/core/util/Geometry.hpp"

#include <opencv2/imgproc.hpp>
#include <nlohmann/json.hpp>
#include "vc/core/types/Volume.hpp"
#include "vc_reader/tifxyz.hpp"
#include "vc_reader/zarr.hpp"
#include "vc_reader/array.hpp"
#include "vc/core/util/StreamOperators.hpp"
#include "vc/core/util/RemoteCacheSettings.hpp"
#include "vc/tracer/Tracer.hpp"
#include "vc/core/util/StoreToolOptions.hpp"

#include <boost/program_options.hpp>

#include <omp.h>

#ifndef _WIN32
#include <dlfcn.h>
#endif

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdlib>
#include <exception>
#include <fstream>
#include <limits>
#include <optional>
#include <utility>
#include <vector>
#include <vc_object_store/objects/StoreReader.hpp>
 
namespace po = boost::program_options;
using shape = std::vector<size_t>;


using Json = nlohmann::json;

// The tracer's Ceres solves go through CHOLMOD, whose BLAS calls land in the
// process-wide OpenBLAS pool. The pthreads build of OpenBLAS sizes that pool
// from the core count when the library is loaded and the idle workers
// spin-wait (sched_yield) between jobs; the tracer issues many small
// factorizations, so on an N-core machine the pool burns N-1 cores for
// nothing, and neither thread_limit nor omp_set_num_threads() reaches it.
// Measured on a 14C/28T Xeon: thread_limit=1 took 189 CPU-s for 16.6 s of
// wall with the pool and 13 CPU-s / 12.7 s with it capped. VC3D's
// "Create Segment (GrowPatch)" runs this tool with thread_limit 1 and does
// not set OMP_NUM_THREADS, so it gets the full pool too (40 generations on a
// remote volume: 1705 CPU-s uncapped, 226 capped).
// Only the thread count is capped. Retiring the workers as well
// (blas_shutdown(), which VCAppMain.cpp calls for VC3D itself) made this tool
// crash in the exit handlers after the surface had been saved, and saved no
// measurable CPU on top of the cap. An explicit OPENBLAS_NUM_THREADS /
// GOTO_NUM_THREADS in the environment wins: OpenBLAS already honoured it.
static void cap_blas_thread_pool()
{
#ifndef _WIN32
    if (std::getenv("OPENBLAS_NUM_THREADS") || std::getenv("GOTO_NUM_THREADS"))
        return;
    const int omp_threads = omp_get_max_threads();
    if (auto fn = reinterpret_cast<void (*)(int)>(dlsym(RTLD_DEFAULT, "openblas_set_num_threads")))
        fn(1);
    // OpenMP builds of OpenBLAS up to 0.3.0 forwarded the call above to
    // omp_set_num_threads(); the tracer's own thread count stays as it was.
    if (omp_get_max_threads() != omp_threads)
        omp_set_num_threads(omp_threads);
#endif
}

// Whether a uint8 chunk is stored and holds anything but the fill value.
static bool chunk_has_source_data(vcr::Array& volume, std::int64_t iz, std::int64_t iy, std::int64_t ix)
{
    const auto chunk = volume.chunk({iz, iy, ix});
    const std::uint8_t fill = volume.spec().fill[0];
    return chunk && std::any_of(chunk->begin(), chunk->end(), [fill](std::uint8_t v) { return v != fill; });
}

// Trilinear volume value at an XYZ location.
static double volume_value(vcr::Array& volume, const cv::Vec3d& xyz)
{
    const double zyx[3] = {xyz[2], xyz[1], xyz[0]};
    float value = 0.0f;
    vc::cuda::sampleLinear(volume, vcr::ElementType{'u', 1, false}, vc::cuda::toolReaderOf(volume), zyx, 1, &value);
    return value;
}

std::string time_str()
{
    using namespace std::chrono;
    auto now = system_clock::now();
    auto ms = duration_cast<milliseconds>(now.time_since_epoch()) % 1000;
    auto timer = system_clock::to_time_t(now);
    std::tm bt = *std::localtime(&timer);
    
    std::ostringstream oss;
    oss << std::put_time(&bt, "%Y%m%d%H%M%S");
    oss << std::setfill('0') << std::setw(3) << ms.count();

    return oss.str();
}

// The tifxyz surfaces in tgt_dir named with the prefix: vc_reader lists the directories
// holding one (a directory missing a coordinate file is not listed; one whose metadata
// cannot be read is skipped with a message). Only surfaces with a bbox can be compared.
bool check_existing_segments(const std::filesystem::path& tgt_dir, const cv::Vec3d& origin,
                           const std::string& name_prefix, int search_effort) {
    for (const auto& entry : vcr::tifxyz::list(tgt_dir.string(), false)) {
        const std::string name = std::filesystem::path(entry.location).filename().string();
        if (name.compare(0, name_prefix.size(), name_prefix)) {
            continue;
        }
        if (!entry.error.empty()) {
            std::cerr << "Skipping " << entry.location << ": " << entry.error << std::endl;
            continue;
        }
        if (!entry.metadata.bbox) {
            continue;
        }

        QuadSurface other(entry.location);
        if (contains(other, origin, search_effort)) {
            std::cout << "Found overlapping segment at location: " << entry.location << std::endl;
            return true;
        }
    }
    return false;
}

// A remote chunk fetch that fails after its retries ends in a std::runtime_error. run_main catches
// it only around tracer(), so elsewhere, as at the seed point, it would abort the process. Catch
// what reaches main here (a throw inside an OpenMP loop may not), report it and exit non-zero, as
// #1817 does for vc_render_tifxyz. run_main is main's old body, moved unchanged.
static int run_main(int argc, char *argv[]);

int main(int argc, char *argv[])
{
    // First, before anything can issue a BLAS call.
    cap_blas_thread_pool();
    vc::cuda::applyToolOptions(argc, argv);

    try {
        return run_main(argc, argv);
    } catch (const std::exception& e) {
        // An HTTP status error carries the server's response body in its message; for a 503 that is
        // a whole HTML page. Keep the first line, as #1817 does for vc_render_tifxyz.
        std::string what = e.what();
        if (auto nl = what.find('\n'); nl != std::string::npos) {
            what.erase(nl);
            while (!what.empty() && (what.back() == '\r' || what.back() == ' '))
                what.pop_back();
            what += " [...]";
        }
        std::cerr << "\nError: " << what << std::endl;
        return EXIT_FAILURE;
    }
}

static int run_main(int argc, char *argv[])
{
    std::filesystem::path vol_path, tgt_dir, params_path, resume_path, correct_path;
    cv::Vec3d origin;
    bool explicit_seed = false;
    Json params;
    PointCollections corrections;
    std::string segment_name;
    std::optional<unsigned int> rng_seed;
    // Store mode: surfaces come from and go to an object store instead of tifxyz directories.
    std::filesystem::path store_path;
    std::string surface_uuid;
    std::optional<vc::objects::VolumeVoxels> volume_voxels;
    std::vector<std::string> output_tags;

    bool use_old_args = (argc == 4 || argc == 7) && argv[1][0] != '-' && argv[2][0] != '-' && argv[3][0] != '-';

    if (use_old_args) {
        vol_path = argv[1];
        tgt_dir = argv[2];
        params_path = argv[3];
        if (argc == 7) {
            origin = {atof(argv[4]), atof(argv[5]), atof(argv[6])};
        }
    } else {
        po::options_description desc("Allowed options");
        desc.add_options()
            ("help,h", "produce help message")
            ("volume,v", po::value<std::string>()->required(), "OME-Zarr volume path")
            ("target-dir,t", po::value<std::string>(), "Target directory for output (tifxyz mode)")
            ("params,p", po::value<std::string>()->required(), "JSON parameters file")
            ("seed,s", po::value<std::vector<float>>()->multitoken(), "Seed coordinates (x y z)")
            ("resume", po::value<std::string>(), "Path to a tifxyz surface to resume from")
            ("rewind-gen", po::value<int>(), "Generation to rewind to")
            ("correct", po::value<std::string>(), "JSON file with point-based corrections for resume mode")
            ("inpaint", "perform automatic inpainting on all detected holes.")
            ("resume-opt", po::value<std::string>(), "Resume optimization option (skip, local, global)")
            ("segment-name", po::value<std::string>(), "Output segment name (uses target-dir directly instead of creating subfolder)")
            ("rng-seed", po::value<unsigned int>(), "Seed every random choice of the run (seed search, expansion order and the offsets GrowPatch "
                                                    "adds to new points), so the same inputs give the same surface. Without it the clock is used.");
        StoreToolOptions::add(desc, "Object store holding input and output surfaces; "
                                    "--surface is the stored surface to resume from or to project",
                              {.surfaces = true, .creates = true});

        po::variables_map vm;
        try {
            po::store(po::parse_command_line(argc, argv, desc), vm);

            if (vm.count("help")) {
                std::cout << desc << std::endl;
                return EXIT_SUCCESS;
            }

            po::notify(vm);
        } catch (const po::error &e) {
            std::cerr << "ERROR: " << e.what() << std::endl << std::endl;
            std::cerr << desc << std::endl;
            return EXIT_FAILURE;
        }

        vol_path = vm["volume"].as<std::string>();
        params_path = vm["params"].as<std::string>();
        std::optional<StoreToolOptions> store_options;
        try {
            store_options = StoreToolOptions::from(vm);
        } catch (const std::exception& e) {
            std::cerr << "ERROR: " << e.what() << std::endl;
            return EXIT_FAILURE;
        }
        if (store_options) {
            store_path = store_options->store;
            volume_voxels = store_options->volume;
            output_tags = store_options->tags;
        }
        if (vm.count("target-dir")) tgt_dir = vm["target-dir"].as<std::string>();
        if (store_path.empty() == tgt_dir.empty()) {
            std::cerr << "ERROR: specify exactly one of --store and --target-dir" << std::endl;
            return EXIT_FAILURE;
        }
        if (store_options && store_options->surfaces.size() > 1) {
            std::cerr << "ERROR: give at most one --surface" << std::endl;
            return EXIT_FAILURE;
        }
        if (store_options && !store_options->surfaces.empty()) surface_uuid = store_options->surfaces.front();
        if (!store_path.empty() && vm.count("resume")) {
            std::cerr << "ERROR: in store mode, resume from --surface UUID" << std::endl;
            return EXIT_FAILURE;
        }

        if (vm.count("seed")) {
            auto seed_coords = vm["seed"].as<std::vector<float>>();
            if (seed_coords.size() != 3) {
                std::cerr << "ERROR: --seed requires exactly 3 coordinates (x y z)" << std::endl;
                return EXIT_FAILURE;
            }
            origin = {seed_coords[0], seed_coords[1], seed_coords[2]};
            explicit_seed = true;
        }
        if (vm.count("resume")) {
            resume_path = vm["resume"].as<std::string>();
        }

        if (vm.count("correct")) {
            if (!vm.count("resume") && surface_uuid.empty()) {
                std::cerr << "ERROR: --correct can only be used with --resume or --surface" << std::endl;
                return EXIT_FAILURE;
            }
            correct_path = vm["correct"].as<std::string>();
            std::ifstream correct_f(correct_path.string());
            if (!corrections.loadFromJSON(correct_path.string())) {
                std::cerr << "ERROR: Could not load or parse corrections file: " << correct_path << std::endl;
                return EXIT_FAILURE;
            }
        }
        
        params = nlohmann::json::parse(std::ifstream(params_path));

        if (vm.count("rewind-gen")) {
            params["rewind_gen"] = vm["rewind-gen"].as<int>();
        }

        if (vm.count("inpaint")) {
            params["inpaint"] = true;
        }

        if (vm.count("resume-opt")) {
            std::string resume_opt = vm["resume-opt"].as<std::string>();
            if (resume_opt == "skip" || resume_opt == "local" || resume_opt == "global") {
                params["resume_opt"] = resume_opt;
            } else {
                std::cerr << "ERROR: --resume-opt must be one of 'skip', 'local', or 'global'" << std::endl;
                return EXIT_FAILURE;
            }
        }

        if (vm.count("segment-name")) {
            segment_name = vm["segment-name"].as<std::string>();
        }

        if (vm.count("rng-seed")) {
            rng_seed = vm["rng-seed"].as<unsigned int>();
            // GrowPatch reads this once, the first time it draws an offset.
#ifdef _WIN32
            _putenv_s("VC_GROWPATCH_RNG_SEED", std::to_string(*rng_seed).c_str());
#else
            setenv("VC_GROWPATCH_RNG_SEED", std::to_string(*rng_seed).c_str(), 1);
#endif
        }
    }

    if (params.empty()) {
        params = nlohmann::json::parse(std::ifstream(params_path));
    }


    const std::string volume_arg = vol_path.string();
    const bool remote_volume = vcr::zarr::isRemote(volume_arg);
    const double requested_voxelsize = params.value("voxelsize", 0.0);
    nlohmann::json remote_metadata;
    if (std::isfinite(requested_voxelsize) && requested_voxelsize > 0.0)
        remote_metadata["voxelsize"] = requested_voxelsize;
    // cache_size is the decoded-chunk budget of the process caches the volume
    // is read through.
    vcr::cache::configureProcessCaches({.memoryBytes = size_t(params.value("cache_size", 1e9))});
    auto volume = remote_volume
        ? Volume::NewFromUrl(volume_arg, remote_metadata)
        : Volume::New(vol_path);
    // The tracer reads this level only: a sparse pyramid without it fails here.
    std::shared_ptr<vcr::zarr::OpenedArray> level0;
    try {
        level0 = std::make_shared<vcr::zarr::OpenedArray>(volume->openLevel(0));
    } catch (const std::out_of_range& e) {
        std::cerr << "ERROR: the tracer needs the volume's full-resolution level: " << e.what() << std::endl;
        return EXIT_FAILURE;
    }
    if (level0->meta.type.kind != 'u' || level0->meta.itemsize() != 1) {
        std::cerr << "ERROR: the tracer reads uint8 volumes, not " << level0->meta.dtype << std::endl;
        return EXIT_FAILURE;
    }
    (void)vc::cuda::toolReader(*level0);
    vcr::Array& tracing_volume = *level0->array;
    const std::array<int, 3> volume_shape_zyx{
        int(level0->meta.shape[0]), int(level0->meta.shape[1]), int(level0->meta.shape[2])};
    const std::array<int, 3> chunk_shape_zyx{
        int(level0->meta.chunks[0]), int(level0->meta.chunks[1]), int(level0->meta.chunks[2])};

    std::cout << "zarr dataset size for scale group 0 "
              << "[" << volume_shape_zyx[0] << ", " << volume_shape_zyx[1] << ", " << volume_shape_zyx[2] << "]"
              << std::endl;
    std::cout << "chunk shape shape "
              << "[" << chunk_shape_zyx[0] << ", " << chunk_shape_zyx[1] << ", " << chunk_shape_zyx[2] << "]"
              << std::endl;

    auto chunk_size = chunk_shape_zyx;

    srand(rng_seed ? *rng_seed : static_cast<unsigned int>(clock()));

    std::optional<StoreSurfaces> store;
    if (!store_path.empty()) store.emplace(store_path, "vc_grow_seg_from_seed");
    // Stored surfaces are read in volume_voxels, the units of the
    // selection, proximity queries and the output binding below.

    const bool resuming = !resume_path.empty() || !surface_uuid.empty();
    // Stored surfaces within `tolerance` of a point (in the bound volume's voxels when given).
    auto stored_surfaces_near = [&](const cv::Vec3d& p, double tolerance) {
        vc::objects::SurfaceProximityQuery query;
        query.point = {p[0], p[1], p[2]};
        query.tolerance = tolerance;
        if (volume_voxels) {
            query.volume = volume_voxels->volume;
            query.targetScale = volume_voxels->scale;
        }
        std::vector<vc::objects::SurfaceProximityHit> hits;
        for (auto& hit : store->objects().session()->nearestSurfaces({store->objects().attachment()}, query))
            hits.push_back(std::move(hit.hit));
        return hits;
    };

    std::string name_prefix = "auto_grown_";
    int tgt_overlap_count = params.value("tgt_overlap_count", 20);
    float min_area_cm = params.value("min_area_cm", 0.3);
    // A trace stopped by time_limit_s keeps its partial surface under the default
    // cutoff; only a min_area_cm the params file sets can reject it.
    const bool min_area_explicit = params.contains("min_area_cm");
    int search_effort = params.value("search_effort", 10);
    int thread_limit = params.value("thread_limit", 0);

    float voxelsize = static_cast<float>(volume->voxelSize());
    const double params_voxelsize = params.value("voxelsize", 0.0);
    if (std::isfinite(params_voxelsize) && params_voxelsize > 0.0) {
        voxelsize = static_cast<float>(params_voxelsize);
    }
    
    std::string mode = params.value("mode", std::string("seed"));
    
    // resume_freeze_old (opt-in, off by default): only the tifxyz resume path re-reads and checks its
    // output, so refuse the option everywhere else instead of ignoring it.
    bool freeze_old = false;
    {
        auto requested = [](const Json& p) {
            const auto it = p.find("resume_freeze_old");
            if (it == p.end()) return false;
            if (!it->is_boolean()) throw std::invalid_argument("resume_freeze_old must be true or false");
            return it->get<bool>();
        };
        std::string why;
        try {
            freeze_old = requested(params);
            const auto refine = params.find("refine");
            if (refine != params.end() && refine->is_object() && requested(*refine))
                why = "it is not supported in gen_neighbor \"refine\"";
        } catch (const std::exception& e) {
            why = e.what();
        }
        if (why.empty() && freeze_old) {
            if (!resuming || mode == "expansion" || mode == "gen_neighbor") why = "it needs a plain --resume run";
            else if (store) why = "it is not supported with --store (the stored surface is not re-read)";
        }
        if (!why.empty()) {
            std::cerr << "ERROR: resume_freeze_old: " << why << std::endl;
            return EXIT_FAILURE;
        }
    }

    std::cout << "mode: " << mode << std::endl;
    std::cout << "step size: " << params.value("step_size", 20.0f) << std::endl;
    std::cout << "min_area_cm: " << min_area_cm << std::endl;
    std::cout << "voxelsize: " << voxelsize << std::endl;
    std::cout << "tgt_overlap_count: " << tgt_overlap_count << std::endl;

    // min_area_cm is a physical threshold, so it cannot be evaluated without a
    // voxel size. Refuse here rather than after tracing: with voxelsize 0 every
    // area_cm2 is 0, so the check below would discard every surface however
    // large it really is, and the run would still look like a success.
    // gen_neighbor is exempt: it returns before that check and never consults
    // min_area_cm, so refusing it here would block a mode the threshold does
    // not apply to.
    if (mode != "gen_neighbor" && min_area_cm > 0.0f &&
        !(std::isfinite(voxelsize) && voxelsize > 0.0f)) {
        std::cerr << "ERROR: volume reports no usable voxel size (" << voxelsize
                  << " um/voxel), so min_area_cm " << min_area_cm
                  << " cannot be evaluated." << std::endl
                  << "       Set \"voxelsize\" (um per voxel) in "
                  << params_path.string()
                  << ", or set \"min_area_cm\" to 0 to grow without an area threshold."
                  << std::endl;
        return EXIT_FAILURE;
    }

    std::unordered_map<std::string,QuadSurface*> surfs;
    std::vector<QuadSurface*> surfs_v;
    QuadSurface *src;

    //expansion mode
    int count_overlap = 0;
    std::unique_ptr<QuadSurface> stored_src;
    if (mode == "expansion") {
        //got trough all exising segments (that match filter/start with auto ...)
        //list which ones do not yet less N overlapping (in symlink dir)
        //shuffle
        //iterate and for every one
            //select a random point (close to edge?)
            //check against list if other surf in bbox if we can find the point
            //if yes add symlinkg between the two segs
            //if both still have less than N then grow a seg from the seed
            //after growing, check locations on the new seg agains all existing segs

        if (!store)
        for (const auto& entry : vcr::tifxyz::list(tgt_dir.string(), false)) {
            const std::filesystem::path location(entry.location);
            std::string name = location.filename().string();
            if (name.compare(0, name_prefix.size(), name_prefix))
                continue;
            if (!entry.error.empty()) {
                std::cerr << "Skipping " << entry.location << ": " << entry.error << std::endl;
                continue;
            }

            std::cout << location << location.filename() << std::endl;

            if (!entry.metadata.bbox)
                continue;
            if (entry.metadata.extra.value("format", std::string{"NONE"}) != "tifxyz")
                continue;

            QuadSurface *sm = new QuadSurface(location, entry.metadata.document());

            surfs[name] = sm;
            surfs_v.push_back(sm);
        }

        if (!store && !surfs.size()) {
            std::cerr << "ERROR: no seed surfaces found in expansion mode" << std::endl; 
            return EXIT_FAILURE;
        }


        // A seed on `src`: a random vertex, or one walked in from an edge, over dense voxels.
        auto sample_seed = [&](QuadSurface& seed_surface) {
            QuadSurface* src = &seed_surface;
            cv::Mat_<cv::Vec3f> points = src->rawPoints();
            int w = points.cols;
            int h = points.rows;

            bool found = false;
            for (int r=0;r<10;r++) {
                if ((rand() % 2) == 0)
                {
                    cv::Vec2i p = {rand() % h, rand() % w};
                    
                    if (points(p)[0] != -1 && volume_value(tracing_volume, points(p)) >= 128) {
                        found = true;
                        origin = points(p);
                        break;
                    }
                }
                else {
                    cv::Vec2f p;
                    int side = rand() % 4;
                    if (side == 0)
                        p = {static_cast<float>(rand() % h), 0};
                    else if (side == 1)
                        p = {0, static_cast<float>(rand() % w)};
                    else if (side == 2)
                        p = {static_cast<float>(rand() % h), static_cast<float>(w-1)};
                    else if (side == 3)
                        p = {static_cast<float>(h-1), static_cast<float>(rand() % w)};

                    cv::Vec2f searchdir = cv::Vec2f(h/2,w/2) - p;
                    cv::normalize(searchdir, searchdir);
                    found = false;
                    for(int i=0;i<std::min(w/2/abs(searchdir[1]),h/2/abs(searchdir[0]));i++,p+=searchdir) {
                        found = true;
                        cv::Vec2i p_eval = p;
                        for(int r=0;r<5;r++) {
                            cv::Vec2i p_eval = p+r*searchdir;
                            if (points(p_eval)[0] == -1 || volume_value(tracing_volume, points(p_eval)) < 128) {
                                found = false;
                                break;
                            }
                        }
                        if (found) {
                            cv::Vec2i p_eval = p+2*searchdir;
                            origin = points(p_eval);
                            break;
                        }
                    }
                }
            }

            return found;
        };
        if (store) {
            // One candidate loaded at a time; overlaps are counted with the store's proximity query.
            std::vector<std::string> candidates;
            store->objects().session()->readStore(store->objects().attachment(),
                                                  [&](const vc::objects::StoreReader& reader, const auto&) {
                vc::objects::ObjectSelection selection;
                selection.kind = "surface";
                if (volume_voxels) {
                    selection.volume = volume_voxels->volume;
                    selection.targetScale = volume_voxels->scale;
                }
                for (const auto& object : reader.selectObjects(selection, std::vector<std::string>{}))
                    candidates.push_back(object.uuid);
            });
            if (candidates.empty()) {
                std::cerr << "ERROR: no seed surfaces found in expansion mode" << std::endl;
                return EXIT_FAILURE;
            }
            std::default_random_engine rng(rng_seed ? *rng_seed : static_cast<unsigned int>(clock()));
            std::shuffle(candidates.begin(), candidates.end(), rng);
            for (const auto& uuid : candidates) {
                auto candidate = store->load(uuid, true, volume_voxels);
                if (!sample_seed(*candidate))
                    continue;
                count_overlap = 0;
                for (const auto& hit : stored_surfaces_near(origin, 2.0))
                    if (hit.objectUuid != uuid) ++count_overlap;
                stored_src = std::move(candidate);
                src = stored_src.get();
                if (count_overlap < tgt_overlap_count-1)
                    break;
            }
        } else {
        std::default_random_engine rng(rng_seed ? *rng_seed : static_cast<unsigned int>(clock()));
        std::shuffle(std::begin(surfs_v), std::end(surfs_v), rng);
        for(auto &it : surfs_v) {
            src = it;
            if (!sample_seed(*src))
                continue;

            count_overlap = 0;
            for(auto comp : surfs_v) {
                if (comp == src)
                    continue;
                if (contains(*comp, origin, search_effort))
                    count_overlap++;
                if (count_overlap >= tgt_overlap_count-1)
                    break;
            }
            if (count_overlap < tgt_overlap_count-1)
                break;
        }
        }
        std::cout << "found potential overlapping starting seed " << origin << " with overlap " << count_overlap << std::endl;
    }
    else if (mode != "gen_neighbor") {
        if (resuming) {
            mode = "resume";
        } else if ((use_old_args && argc == 7) || (!use_old_args && explicit_seed)) {
            mode = "explicit_seed";
            // Outside the volume every read is 0, yet growth still runs and saves a surface that
            // lies wholly outside the scan, with exit status 0. The usual cause is z y x order.
            if (!(origin[0] >= 0 && origin[0] < volume_shape_zyx[2] &&
                  origin[1] >= 0 && origin[1] < volume_shape_zyx[1] &&
                  origin[2] >= 0 && origin[2] < volume_shape_zyx[0])) {
                std::cerr << "ERROR: seed " << origin << " is outside the volume (x < " << volume_shape_zyx[2]
                          << ", y < " << volume_shape_zyx[1] << ", z < " << volume_shape_zyx[0]
                          << "); --seed takes x y z" << std::endl;
                return EXIT_FAILURE;
            }
            const double v = volume_value(tracing_volume, origin);
            std::cout << "seed location " << origin << " value is " << v << std::endl;
        }
        else {
            mode = "random_seed";
            int count = 0;
            bool succ = false;
            int max_attempts = 1000;
            
            while(count < max_attempts && !succ) {
                origin[0] = static_cast<double>(128 + (rand() % (volume_shape_zyx[2]-384)));
                origin[1] = static_cast<double>(128 + (rand() % (volume_shape_zyx[1]-384)));
                origin[2] = static_cast<double>(128 + (rand() % (volume_shape_zyx[0]-384)));

                count++;
                auto chunk_id = chunk_size;
                chunk_id[0] = origin[2]/chunk_id[0];
                chunk_id[1] = origin[1]/chunk_id[1];
                chunk_id[2] = origin[0]/chunk_id[2];

                if (!chunk_has_source_data(tracing_volume, chunk_id[0], chunk_id[1], chunk_id[2]))
                    continue;

                cv::Vec3d dir = {static_cast<double>((rand() % 1024) - 512),
                                static_cast<double>((rand() % 1024) - 512),
                                static_cast<double>((rand() % 1024) - 512)};
                cv::normalize(dir, dir);

                for(int i=0;i<128;i++) {
                    cv::Vec3d p = origin + i*dir;
                    const double v = volume_value(tracing_volume, p);
                    if (v >= 128) {
                        if (store ? !stored_surfaces_near(p, 2.0).empty()
                                  : check_existing_segments(tgt_dir, p, name_prefix, search_effort))
                            continue;
                        succ = true;
                        origin = p;
                        std::cout << "Found seed location " << origin << " value: " << v << std::endl;
                        break;
                    }
                }
            }

            if (!succ) {
                std::cout << "ERROR: Could not find valid non-overlapping seed location after " 
                        << max_attempts << " attempts" << std::endl;
                return EXIT_SUCCESS;
            }
        }
    }

    if (thread_limit) {
        omp_set_num_threads(thread_limit);
    }
    else if (omp_get_max_threads() > 8) {
        // Tracing throughput peaks at a small thread count and degrades well
        // past it: measured on an i7-10700F (8C/16T) and a Ryzen 9 8940HX
        // (16C/32T), wall time per cm2 traced is lowest at 4 threads on both,
        // and running unbounded costs 2.2x and 3.5x respectively. The penalty
        // grows with core count, so the default is worst exactly on the large
        // machines used for batch tracing. VC3D already passes thread_limit=1
        // when it launches this tool (SegmentationCommandHandler.cpp).
        std::cout << "NOTE: running with " << omp_get_max_threads()
                  << " OpenMP threads; tracing does not scale past a few threads. "
                  << "Set \"thread_limit\" in the params JSON (VC3D uses 1) or "
                  << "OMP_NUM_THREADS to cap it." << std::endl;
    }
    if (rng_seed && omp_get_max_threads() > 1)
        std::cout << "WARNING: --rng-seed is only repeatable single-threaded, but running with " << omp_get_max_threads()
                  << " threads; set \"thread_limit\": 1 or OMP_NUM_THREADS=1." << std::endl;

    std::unique_ptr<QuadSurface> resume_surf;
    if (mode == "resume") {
        if (store)
            resume_surf = store->load(surface_uuid, corrections.getAllCollections().empty(), volume_voxels);
        else if (corrections.getAllCollections().empty())
           resume_surf = load_quad_from_tifxyz(resume_path);
        else
            resume_surf = load_quad_from_tifxyz(resume_path, SURF_LOAD_IGNORE_MASK);

        origin = {0,0,0}; // Not used in resume mode, but needs to be initialized
    }

    Json meta_params;
    meta_params["source"] = "vc_grow_seg_from_seed";
    meta_params["vc_gsfs_params"] = params;
    meta_params["vc_gsfs_mode"] = mode;
    meta_params["vc_gsfs_version"] = "dev";
    add_target_context(meta_params, vol_path);
    if (mode == "expansion")
        meta_params["seed_overlap"] = count_overlap;

    std::string seg_name;
    std::filesystem::path seg_dir;
    if (store) {
        // Store outputs are objects; the tracer writes no file snapshots.
        seg_name = segment_name.empty() ? name_prefix + time_str() : segment_name;
    } else if (!segment_name.empty()) {
        // Use target-dir directly with custom segment name
        seg_name = segment_name;
        seg_dir = tgt_dir;
    } else {
        // Default: create timestamped subfolder
        seg_name = name_prefix + time_str();
        seg_dir = tgt_dir / seg_name;
    }

    // Store mode output: a new surface object recording how it was made.
    auto publish = [&](QuadSurface& output, const std::string& name, const Json& meta, const std::vector<std::string>& sources) {
        const auto uuid = store->create(output, name, meta, sources, output_tags,
                                        volume_voxels);
        store->objects().finish();
        std::cout << "surface_uuid: " << uuid << std::endl;
    };

    //
    // gen_neighbor mode: project a source tifxyz surface "in" or "out" along its vertex normals
    // to the first nonzero voxel within a max distance, producing a new tifxyz surface.
    //
    if (mode == "gen_neighbor") {
        if (!resuming) {
            std::cerr << "ERROR: gen_neighbor mode requires --resume <tifxyz_dir> or --surface UUID for the source surface" << std::endl;
            return EXIT_FAILURE;
        }

        // Load source surface
        std::unique_ptr<QuadSurface> src_surface;
        try {
            src_surface = store ? store->load(surface_uuid, true, volume_voxels) : load_quad_from_tifxyz(resume_path);
        } catch (const std::exception& ex) {
            std::cerr << "ERROR: failed to load resume surface: " << ex.what() << std::endl;
            return EXIT_FAILURE;
        }

        const cv::Mat_<cv::Vec3f> src_points = src_surface->rawPoints();
        const int rows = src_points.rows;
        const int cols = src_points.cols;

        const cv::Vec3f invalid_marker(-1.f, -1.f, -1.f);
        cv::Mat_<cv::Vec3f> dst_points(src_points.size());
        dst_points.setTo(invalid_marker);
        cv::Mat_<cv::Vec3f> new_points(src_points.size());
        new_points.setTo(invalid_marker);
        cv::Mat_<float> hit_dist(rows, cols);
        hit_dist.setTo(-1.0f);

        cv::Mat_<uchar> src_valid(rows, cols);
        for (int r = 0; r < rows; ++r) {
            for (int c = 0; c < cols; ++c) {
                src_valid(r, c) = vc::geometry::validSurfacePoint(src_points(r, c)) ? 1 : 0;
            }
        }

        // Parameters controlling neighbor generation
        const std::string neighbor_dir = params.value("neighbor_dir", std::string("out")); // "in" or "out"
        const double neighbor_step = std::max(1e-3, params.value("neighbor_step", 1.0));   // in voxels
        const double neighbor_max_distance = std::max(0.0, params.value("neighbor_max_distance", 250.0));
        const double neighbor_threshold = params.value("neighbor_threshold", 1.0);          // nonzero by default
        const double neighbor_exit_threshold = std::min(
            params.value("neighbor_exit_threshold", neighbor_threshold * 0.5),
            neighbor_threshold);
        const int neighbor_exit_count = std::max(1, params.value("neighbor_exit_count", 1));
        const double neighbor_min_clearance = std::max(0.0, params.value("neighbor_min_clearance", 0.0));
        const int neighbor_min_clearance_steps =
            std::max(0, params.value("neighbor_min_clearance_steps", 0));

        const int required_clearance_steps = std::max(
            neighbor_min_clearance_steps,
            (neighbor_min_clearance > 0.0)
                ? static_cast<int>(std::ceil(neighbor_min_clearance / neighbor_step))
                : 0);
        const bool neighbor_fill = params.value("neighbor_fill", true);
        const int neighbor_spike_window = std::max(1, params.value("neighbor_spike_window", 2));

        const bool cast_out = (neighbor_dir == "out");
        if (!(cast_out || neighbor_dir == "in")) {
            std::cerr << "WARNING: neighbor_dir must be 'in' or 'out'; defaulting to 'out'" << std::endl;
        }

        auto tri_orientation_ok = [&](const cv::Vec3f& a0, const cv::Vec3f& b0, const cv::Vec3f& c0,
                                      const cv::Vec3f& a1, const cv::Vec3f& b1, const cv::Vec3f& c1) -> bool {
            const cv::Vec3f ref = (b0 - a0).cross(c0 - a0);
            const float ref_len = cv::norm(ref);
            if (ref_len <= 1e-6f) {
                return true; // Degenerate in source: no reliable orientation
            }

            const cv::Vec3f cand = (b1 - a1).cross(c1 - a1);
            const float cand_len = cv::norm(cand);
            if (cand_len <= 1e-8f) {
                return false;
            }

            const float dot = ref.dot(cand);
            const float tol = 1e-6f * ref_len * cand_len;
            return dot >= -tol;
        };

        cv::Mat_<cv::Vec3f> ray_dirs(rows, cols);
        ray_dirs.setTo(invalid_marker);
        cv::Mat_<uchar> ray_dir_valid(rows, cols);
        ray_dir_valid.setTo(0);

        // Precompute one normalized cast direction per vertex.
        #pragma omp parallel for schedule(static)
        for (int r = 0; r < rows; ++r) {
            for (int c = 0; c < cols; ++c) {
                if (!src_valid(r, c)) {
                    continue;
                }

                cv::Vec3f n;
                const float nGrid[]{float(c),float(r)};
                src_surface->pointSurface()->pointsAt(nGrid,1,nullptr,n.val);
                if (!std::isfinite(n[0]) || !std::isfinite(n[1]) || !std::isfinite(n[2])) {
                    continue;
                }
                if (!cast_out) {
                    n *= -1.f; // cast "in"
                }
                const float nlen = cv::norm(n);
                if (!std::isfinite(nlen) || nlen <= 1e-6f) {
                    continue;
                }
                ray_dirs(r, c) = n * (1.0f / nlen);
                ray_dir_valid(r, c) = 1;
            }
        }

        auto has_ray_dir = [&](int rr, int cc) -> bool {
            return ray_dir_valid(rr, cc) != 0;
        };

        // Cast a ray per valid vertex
        const int max_steps = (neighbor_max_distance > 0.0)
                                ? static_cast<int>(std::ceil(neighbor_max_distance / neighbor_step))
                                : 0;

        // Traverse grid
        // An exception cannot leave the OpenMP loop: keep the first and rethrow it after.
        std::atomic<bool> ray_failed{false};
        std::exception_ptr ray_error;
        #pragma omp parallel for schedule(static)
        for (int r = 0; r < rows; ++r) {
            if (ray_failed.load(std::memory_order_relaxed)) continue;
            try {
                for (int c = 0; c < cols; ++c) {
                    const cv::Vec3f start = src_points(r, c);
                    if (!vc::geometry::validSurfacePoint(start)) {
                        continue;
                    }

                    const cv::Vec3f n = ray_dirs(r, c);
                    if (!has_ray_dir(r, c)) {
                        continue; // leave invalid
                    }

                    // March along the ray until threshold is hit or max distance reached
                    bool clearance_met = (required_clearance_steps == 0);
                    bool left_surface = false;
                    int below_counter = 0;

                    for (int k = 1; k <= max_steps; ++k) {
                        const double t = neighbor_step * static_cast<double>(k);
                        if (!clearance_met && k >= required_clearance_steps) {
                            clearance_met = true;
                        }

                        const cv::Vec3d pos = cv::Vec3d(start[0], start[1], start[2]) + cv::Vec3d(n[0], n[1], n[2]) * t;
                        const float v = volume_value(tracing_volume, pos);
                        if (!std::isfinite(v)) {
                            continue;
                        }

                        if (!clearance_met) {
                            continue;
                        }

                        if (!left_surface) {
                            if (v <= neighbor_exit_threshold) {
                                below_counter += 1;
                                if (below_counter >= neighbor_exit_count) {
                                    left_surface = true;
                                }
                            } else {
                                below_counter = 0;
                            }
                            continue;
                        }

                        if (v >= neighbor_threshold) {
                            hit_dist(r, c) = static_cast<float>(t);
                            break;
                        }
                    }
                }
            } catch (...) {
                #pragma omp critical(neighbor_ray_error)
                {
                    if (!ray_error) ray_error = std::current_exception();
                }
                ray_failed = true;
            }
        }
        if (ray_error) {
            std::rethrow_exception(ray_error);
        }

        auto endpoint_from_dist = [&](const cv::Mat_<float>& dist_map,
                                      int rr,
                                      int cc,
                                      cv::Vec3f& out,
                                      int override_r = -1,
                                      int override_c = -1,
                                      float override_t = -1.0f) -> bool {
            if (!src_valid(rr, cc)) {
                return false;
            }
            const float t = (rr == override_r && cc == override_c) ? override_t : dist_map(rr, cc);
            if (!(t > 0.0f) || !std::isfinite(t)) {
                return false;
            }
            if (!has_ray_dir(rr, cc)) {
                return false;
            }
            const cv::Vec3f& dir = ray_dirs(rr, cc);
            const cv::Vec3f start = src_points(rr, cc);
            out = start + dir * t;
            return std::isfinite(out[0]) && std::isfinite(out[1]) && std::isfinite(out[2]);
        };

        auto quad_folded = [&](const cv::Mat_<float>& dist_map,
                               int tl_r,
                               int tl_c,
                               int override_r = -1,
                               int override_c = -1,
                               float override_t = -1.0f) -> bool {
            if (tl_r < 0 || tl_c < 0 || tl_r + 1 >= rows || tl_c + 1 >= cols) {
                return false;
            }
            if (!src_valid(tl_r, tl_c) || !src_valid(tl_r + 1, tl_c) ||
                !src_valid(tl_r, tl_c + 1) || !src_valid(tl_r + 1, tl_c + 1)) {
                return false;
            }

            cv::Vec3f p00, p10, p01, p11;
            if (!endpoint_from_dist(dist_map, tl_r, tl_c, p00, override_r, override_c, override_t) ||
                !endpoint_from_dist(dist_map, tl_r + 1, tl_c, p10, override_r, override_c, override_t) ||
                !endpoint_from_dist(dist_map, tl_r, tl_c + 1, p01, override_r, override_c, override_t) ||
                !endpoint_from_dist(dist_map, tl_r + 1, tl_c + 1, p11, override_r, override_c, override_t)) {
                return false;
            }

            const cv::Vec3f s00 = src_points(tl_r, tl_c);
            const cv::Vec3f s10 = src_points(tl_r + 1, tl_c);
            const cv::Vec3f s01 = src_points(tl_r, tl_c + 1);
            const cv::Vec3f s11 = src_points(tl_r + 1, tl_c + 1);

            if (!tri_orientation_ok(s00, s10, s01, p00, p10, p01)) {
                return true;
            }
            if (!tri_orientation_ok(s10, s11, s01, p10, p11, p01)) {
                return true;
            }
            return false;
        };

        auto vertex_folded = [&](const cv::Mat_<float>& dist_map, int rr, int cc, float test_dist) -> bool {
            if (!src_valid(rr, cc)) {
                return false;
            }
            if (!(test_dist > 0.0f) || !std::isfinite(test_dist)) {
                return true;
            }

            if (quad_folded(dist_map, rr - 1, cc - 1, rr, cc, test_dist)) return true;
            if (quad_folded(dist_map, rr - 1, cc    , rr, cc, test_dist)) return true;
            if (quad_folded(dist_map, rr,     cc - 1, rr, cc, test_dist)) return true;
            if (quad_folded(dist_map, rr,     cc    , rr, cc, test_dist)) return true;
            return false;
        };

        // Ray-space fold prevention:
        // iteratively shorten ray distances that would invert local quad orientation.
        // This keeps rays from crossing before mesh reconstruction.
        int fold_corrections = 0;
        const int max_fold_iters = std::max(1, neighbor_spike_window * 4);
        for (int iter = 0; iter < max_fold_iters; ++iter) {
            bool changed = false;
            cv::Mat_<float> next_dist = hit_dist.clone();
            for (int r = 0; r < rows; ++r) {
                for (int c = 0; c < cols; ++c) {
                    const float curr = hit_dist(r, c);
                    if (!(curr > 0.0f) || !std::isfinite(curr)) {
                        continue;
                    }
                    if (!vertex_folded(hit_dist, r, c, curr)) {
                        continue;
                    }

                    float lo = 0.0f;
                    float hi = curr;
                    for (int step = 0; step < 16; ++step) {
                        const float mid = 0.5f * (lo + hi);
                        if (mid <= 0.0f) {
                            hi = mid;
                            continue;
                        }
                        if (vertex_folded(hit_dist, r, c, mid)) {
                            hi = mid;
                        } else {
                            lo = mid;
                        }
                    }

                    const float min_keep_dist = static_cast<float>(neighbor_step * 0.5);
                    if (lo > min_keep_dist && !vertex_folded(hit_dist, r, c, lo)) {
                        if (std::abs(lo - curr) > 1e-4f) {
                            next_dist(r, c) = lo;
                            changed = true;
                            ++fold_corrections;
                        }
                    } else {
                        next_dist(r, c) = -1.0f;
                        changed = true;
                        ++fold_corrections;
                    }
                }
            }

            hit_dist = std::move(next_dist);
            if (!changed) {
                break;
            }
        }

        if (fold_corrections > 0) {
            std::cout << "gen_neighbor: adjusted " << fold_corrections
                      << " ray hits to prevent ray intersections" << std::endl;
        }

        // Smooth hit distances with a 9x9 sliding window (median of valid distances).
        const int window_radius = 4;
        cv::Mat_<float> smooth_dist(rows, cols);
        smooth_dist.setTo(-1.0f);

        #pragma omp parallel for schedule(static)
        for (int r = 0; r < rows; ++r) {
            for (int c = 0; c < cols; ++c) {
                if (!src_valid(r, c)) {
                    continue;
                }

                float samples[81];
                int count = 0;
                const int r0 = std::max(0, r - window_radius);
                const int r1 = std::min(rows - 1, r + window_radius);
                const int c0 = std::max(0, c - window_radius);
                const int c1 = std::min(cols - 1, c + window_radius);

                for (int rr = r0; rr <= r1; ++rr) {
                    for (int cc = c0; cc <= c1; ++cc) {
                        const float d = hit_dist(rr, cc);
                        if (d > 0.0f) {
                            samples[count++] = d;
                        }
                    }
                }

                if (count == 0) {
                    continue;
                }

                const int mid = count / 2;
                std::nth_element(samples, samples + mid, samples + count);
                float median = samples[mid];
                if ((count % 2) == 0) {
                    std::nth_element(samples, samples + mid - 1, samples + count);
                    median = 0.5f * (median + samples[mid - 1]);
                }
                smooth_dist(r, c) = median;
            }
        }

        // Reconstruct points along each vertex normal using the smoothed distances.
        auto compute_candidate = [&](int rr, int cc, cv::Vec3f& out) -> bool {
            if (!src_valid(rr, cc)) {
                return false;
            }
            const float t = smooth_dist(rr, cc);
            if (!(t > 0.0f) || !std::isfinite(t)) {
                return false;
            }

            if (!has_ray_dir(rr, cc)) {
                return false;
            }
            const cv::Vec3f& n = ray_dirs(rr, cc);

            const cv::Vec3f start = src_points(rr, cc);
            out = start + n * t;
            return std::isfinite(out[0]) && std::isfinite(out[1]) && std::isfinite(out[2]);
        };

        auto quad_orientation_ok = [&](int tl_r, int tl_c, int cr, int cc, const cv::Vec3f& cp) -> bool {
            if (tl_r < 0 || tl_c < 0 || tl_r + 1 >= rows || tl_c + 1 >= cols) {
                return true;
            }

            if (!src_valid(tl_r, tl_c) || !src_valid(tl_r + 1, tl_c) ||
                !src_valid(tl_r, tl_c + 1) || !src_valid(tl_r + 1, tl_c + 1)) {
                return true;
            }

            cv::Vec3f p00, p10, p01, p11;
            bool v00 = compute_candidate(tl_r, tl_c, p00);
            bool v10 = compute_candidate(tl_r + 1, tl_c, p10);
            bool v01 = compute_candidate(tl_r, tl_c + 1, p01);
            bool v11 = compute_candidate(tl_r + 1, tl_c + 1, p11);

            if (cr == tl_r && cc == tl_c) {
                p00 = cp;
                v00 = true;
            } else if (cr == tl_r + 1 && cc == tl_c) {
                p10 = cp;
                v10 = true;
            } else if (cr == tl_r && cc == tl_c + 1) {
                p01 = cp;
                v01 = true;
            } else if (cr == tl_r + 1 && cc == tl_c + 1) {
                p11 = cp;
                v11 = true;
            }

            if (!(v00 && v10 && v01 && v11)) {
                return true;
            }

            const cv::Vec3f s00 = src_points(tl_r, tl_c);
            const cv::Vec3f s10 = src_points(tl_r + 1, tl_c);
            const cv::Vec3f s01 = src_points(tl_r, tl_c + 1);
            const cv::Vec3f s11 = src_points(tl_r + 1, tl_c + 1);

            if (!tri_orientation_ok(s00, s10, s01, p00, p10, p01)) {
                return false;
            }
            if (!tri_orientation_ok(s10, s11, s01, p10, p11, p01)) {
                return false;
            }
            return true;
        };

        #pragma omp parallel for schedule(static)
        for (int r = 0; r < rows; ++r) {
            for (int c = 0; c < cols; ++c) {
                cv::Vec3f cand;
                if (!compute_candidate(r, c, cand)) {
                    continue;
                }

                bool ok = true;
                ok = ok && quad_orientation_ok(r - 1, c - 1, r, c, cand);
                ok = ok && quad_orientation_ok(r - 1, c, r, c, cand);
                ok = ok && quad_orientation_ok(r, c - 1, r, c, cand);
                ok = ok && quad_orientation_ok(r, c, r, c, cand);

                if (!ok) {
                    continue;
                }

                new_points(r, c) = cand;
            }
        }

        // Calculate scale factor from world extent change, not point spacing.
        // Point spacing can increase even when extent decreases (due to grid distortion),
        // but what we care about is the actual world area covered.
        auto calc_extent = [&](const cv::Mat_<cv::Vec3f>& pts) -> cv::Vec2d {
            cv::Vec3f min_pos(FLT_MAX, FLT_MAX, FLT_MAX);
            cv::Vec3f max_pos(-FLT_MAX, -FLT_MAX, -FLT_MAX);
            for (int r = 0; r < pts.rows; ++r) {
                for (int c = 0; c < pts.cols; ++c) {
                    if (vc::geometry::validSurfacePoint(pts(r, c))) {
                        for (int i = 0; i < 3; ++i) {
                            min_pos[i] = std::min(min_pos[i], pts(r, c)[i]);
                            max_pos[i] = std::max(max_pos[i], pts(r, c)[i]);
                        }
                    }
                }
            }
            // Return 2D extent (X and Y dimensions)
            return cv::Vec2d(max_pos[0] - min_pos[0], max_pos[1] - min_pos[1]);
        };

        cv::Vec2d src_extent = calc_extent(src_points);
        cv::Vec2d dst_extent = calc_extent(new_points);

        // Use geometric mean of X and Y scale changes
        double x_scale = (src_extent[0] > 0.1) ? (dst_extent[0] / src_extent[0]) : 1.0;
        double y_scale = (src_extent[1] > 0.1) ? (dst_extent[1] / src_extent[1]) : 1.0;
        double measured_scale_factor = std::sqrt(x_scale * y_scale);

        cv::Mat_<cv::Vec3f> row_interp;
        cv::Mat_<cv::Vec3f> col_interp;
        if (neighbor_fill) {
            row_interp = cv::Mat_<cv::Vec3f>(src_points.size());
            row_interp.setTo(invalid_marker);
            col_interp = cv::Mat_<cv::Vec3f>(src_points.size());
            col_interp.setTo(invalid_marker);

            struct Anchor {
                double idx;
                cv::Vec3f pos;
            };

            const int window = std::max(1, params.value("neighbor_interp_window", 5));

            auto avg_from_cols = [&](const std::vector<int>& cols_list, int row) -> std::optional<Anchor> {
                if (cols_list.empty()) {
                    return std::nullopt;
                }
                cv::Vec3f acc(0.f, 0.f, 0.f);
                double idx_acc = 0.0;
                int count = 0;
                for (int col : cols_list) {
                    const cv::Vec3f& p = new_points(row, col);
                    if (!vc::geometry::validSurfacePoint(p)) {
                        continue;
                    }
                    acc += p;
                    idx_acc += col;
                    ++count;
                }
                if (count == 0) {
                    return std::nullopt;
                }
                Anchor anchor;
                anchor.idx = idx_acc / static_cast<double>(count);
                anchor.pos = acc * (1.0f / static_cast<float>(count));
                return anchor;
            };

            std::vector<int> valid_cols;
            valid_cols.reserve(cols);

            for (int r = 0; r < rows; ++r) {
                valid_cols.clear();
                for (int c = 0; c < cols; ++c) {
                    if (vc::geometry::validSurfacePoint(new_points(r, c))) {
                        valid_cols.push_back(c);
                    }
                }
                if (valid_cols.size() < 2) {
                    continue;
                }

                std::vector<int> left_cols;
                std::vector<int> right_cols;
                left_cols.reserve(window);
                right_cols.reserve(window);

                for (int c = 0; c < cols; ++c) {
                    if (!src_valid(r, c) || vc::geometry::validSurfacePoint(new_points(r, c))) {
                        continue;
                    }

                    left_cols.clear();
                    right_cols.clear();

                    auto it = std::lower_bound(valid_cols.begin(), valid_cols.end(), c);

                    for (auto lit = it; lit != valid_cols.begin() && static_cast<int>(left_cols.size()) < window;) {
                        --lit;
                        left_cols.push_back(*lit);
                    }
                    for (auto rit = it; rit != valid_cols.end() && static_cast<int>(right_cols.size()) < window; ++rit) {
                        right_cols.push_back(*rit);
                    }

                    auto left_anchor = avg_from_cols(left_cols, r);
                    auto right_anchor = avg_from_cols(right_cols, r);
                    if (left_anchor && right_anchor) {
                        double span = right_anchor->idx - left_anchor->idx;
                        cv::Vec3f estimate;
                        if (std::abs(span) > 1e-3) {
                            double t = (static_cast<double>(c) - left_anchor->idx) / span;
                            t = std::clamp(t, 0.0, 1.0);
                            float tf = static_cast<float>(t);
                            estimate = left_anchor->pos * (1.0f - tf) + right_anchor->pos * tf;
                        } else {
                            estimate = 0.5f * (left_anchor->pos + right_anchor->pos);
                        }
                        row_interp(r, c) = estimate;
                    }
                }
            }

            auto avg_from_rows = [&](const std::vector<int>& rows_list, int col) -> std::optional<Anchor> {
                if (rows_list.empty()) {
                    return std::nullopt;
                }
                cv::Vec3f acc(0.f, 0.f, 0.f);
                double idx_acc = 0.0;
                int count = 0;
                for (int row : rows_list) {
                    const cv::Vec3f& p = new_points(row, col);
                    if (!vc::geometry::validSurfacePoint(p)) {
                        continue;
                    }
                    acc += p;
                    idx_acc += row;
                    ++count;
                }
                if (count == 0) {
                    return std::nullopt;
                }
                Anchor anchor;
                anchor.idx = idx_acc / static_cast<double>(count);
                anchor.pos = acc * (1.0f / static_cast<float>(count));
                return anchor;
            };

            std::vector<int> valid_rows;
            valid_rows.reserve(rows);

            for (int c = 0; c < cols; ++c) {
                valid_rows.clear();
                for (int r = 0; r < rows; ++r) {
                    if (vc::geometry::validSurfacePoint(new_points(r, c))) {
                        valid_rows.push_back(r);
                    }
                }
                if (valid_rows.size() < 2) {
                    continue;
                }

                std::vector<int> upper_rows;
                std::vector<int> lower_rows;
                upper_rows.reserve(window);
                lower_rows.reserve(window);

                for (int r = 0; r < rows; ++r) {
                    if (!src_valid(r, c) || vc::geometry::validSurfacePoint(new_points(r, c))) {
                        continue;
                    }

                    upper_rows.clear();
                    lower_rows.clear();

                    auto it = std::lower_bound(valid_rows.begin(), valid_rows.end(), r);

                    for (auto uit = it; uit != valid_rows.begin() && static_cast<int>(upper_rows.size()) < window;) {
                        --uit;
                        upper_rows.push_back(*uit);
                    }
                    for (auto lit = it; lit != valid_rows.end() && static_cast<int>(lower_rows.size()) < window; ++lit) {
                        lower_rows.push_back(*lit);
                    }

                    auto upper_anchor = avg_from_rows(upper_rows, c);
                    auto lower_anchor = avg_from_rows(lower_rows, c);
                    if (upper_anchor && lower_anchor) {
                        double span = lower_anchor->idx - upper_anchor->idx;
                        cv::Vec3f estimate;
                        if (std::abs(span) > 1e-3) {
                            double t = (static_cast<double>(r) - upper_anchor->idx) / span;
                            t = std::clamp(t, 0.0, 1.0);
                            float tf = static_cast<float>(t);
                            estimate = upper_anchor->pos * (1.0f - tf) + lower_anchor->pos * tf;
                        } else {
                            estimate = 0.5f * (upper_anchor->pos + lower_anchor->pos);
                        }
                        col_interp(r, c) = estimate;
                    }
                }
            }
        }

        for (int r = 0; r < rows; ++r) {
            for (int c = 0; c < cols; ++c) {
                if (!src_valid(r, c)) {
                    continue;
                }
                if (vc::geometry::validSurfacePoint(new_points(r, c))) {
                    dst_points(r, c) = new_points(r, c);
                    continue;
                }
                if (!neighbor_fill) {
                    continue;
                }
                cv::Vec3f acc(0.f, 0.f, 0.f);
                int count = 0;
                if (!row_interp.empty()) {
                    const cv::Vec3f& row_est = row_interp(r, c);
                    if (vc::geometry::validSurfacePoint(row_est)) {
                        acc += row_est;
                        ++count;
                    }
                }
                if (!col_interp.empty()) {
                    const cv::Vec3f& col_est = col_interp(r, c);
                    if (vc::geometry::validSurfacePoint(col_est)) {
                        acc += col_est;
                        ++count;
                    }
                }
                if (count > 0) {
                    dst_points(r, c) = acc * (1.0f / static_cast<float>(count));
                }
            }
        }

        // Apply measured scale factor (clamped to reasonable range)
        const bool neighbor_auto_scale = params.value("neighbor_auto_scale", true);
        double scale_factor = 1.0;
        if (neighbor_auto_scale && src_extent[0] > 0.1 && src_extent[1] > 0.1) {
            scale_factor = std::clamp(measured_scale_factor, 0.5, 2.0);
        }

        // Debug: Calculate bounding box of dst_points before any resize
        auto calc_bbox = [&](const cv::Mat_<cv::Vec3f>& pts) -> std::pair<cv::Vec3f, cv::Vec3f> {
            cv::Vec3f min_pos(FLT_MAX, FLT_MAX, FLT_MAX);
            cv::Vec3f max_pos(-FLT_MAX, -FLT_MAX, -FLT_MAX);
            for (int r = 0; r < pts.rows; ++r) {
                for (int c = 0; c < pts.cols; ++c) {
                    if (vc::geometry::validSurfacePoint(pts(r, c))) {
                        for (int i = 0; i < 3; ++i) {
                            min_pos[i] = std::min(min_pos[i], pts(r, c)[i]);
                            max_pos[i] = std::max(max_pos[i], pts(r, c)[i]);
                        }
                    }
                }
            }
            return {min_pos, max_pos};
        };

        auto [src_min, src_max] = calc_bbox(src_points);
        auto [dst_min, dst_max] = calc_bbox(dst_points);
        std::cout << "DEBUG gen_neighbor:" << std::endl;
        std::cout << "  Source grid: " << cols << "x" << rows << ", scale: " << src_surface->scale() << std::endl;
        std::cout << "  Source extent: [" << src_extent[0] << ", " << src_extent[1] << "]" << std::endl;
        std::cout << "  Dst extent: [" << dst_extent[0] << ", " << dst_extent[1] << "]" << std::endl;
        std::cout << "  x_scale: " << x_scale << ", y_scale: " << y_scale << std::endl;
        std::cout << "  measured_scale_factor: " << measured_scale_factor << " (from extent ratio)" << std::endl;
        std::cout << "  scale_factor (after clamp): " << scale_factor << std::endl;

        // Resize grid if scale factor is significantly different from 1.0
        cv::Mat_<cv::Vec3f> final_points = dst_points;
        if (std::abs(scale_factor - 1.0) > 0.01) {
            int new_cols = static_cast<int>(std::round(cols * scale_factor));
            int new_rows = static_cast<int>(std::round(rows * scale_factor));

            std::cout << "  Resizing grid from " << cols << "x" << rows
                      << " to " << new_cols << "x" << new_rows << std::endl;

            // Resize with the reader's masked interpolation and half-pixel coordinates.
            // cv::resize doesn't work because it interpolates invalid (-1,-1,-1) markers
            // as if they were real coordinates, corrupting the result
            cv::Mat_<cv::Vec3f> resized_points(new_rows, new_cols);
            resized_points.setTo(invalid_marker);

            const auto surface = QuadSurface(dst_points, {1, 1}).pointSurface();
            #pragma omp parallel for schedule(static)
            for (int new_r = 0; new_r < new_rows; ++new_r) {
                for (int new_c = 0; new_c < new_cols; ++new_c) {
                    // Map back to original grid position (floating point)
                    // Using (new_idx + 0.5) / scale - 0.5 for proper pixel-center alignment
                    float orig_r = (static_cast<float>(new_r) + 0.5f) / static_cast<float>(scale_factor) - 0.5f;
                    float orig_c = (static_cast<float>(new_c) + 0.5f) / static_cast<float>(scale_factor) - 0.5f;

                    const float xy[]{std::clamp(orig_c, 0.f, float(cols-1)), std::clamp(orig_r, 0.f, float(rows-1))};
                    cv::Vec3f point;
                    surface->pointsAt(xy, 1, point.val, nullptr);
                    if (std::isfinite(point[0])) resized_points(new_r, new_c) = point;
                }
            }

            final_points = resized_points;

            // Debug: Show bbox after resize
            auto [final_min, final_max] = calc_bbox(final_points);
            std::cout << "  Final bbox (after resize): [" << final_min << "] to [" << final_max << "]" << std::endl;
        }

        // Debug: Final output info
        std::cout << "  Output grid: " << final_points.cols << "x" << final_points.rows << std::endl;

        // Prepare output surface and save
        std::unique_ptr<QuadSurface> out_surf(new QuadSurface(final_points, src_surface->scale()));
        // Prepare naming
        std::string neighbor_prefix = std::string("neighbor_") + (cast_out ? "out_" : "in_");
        std::string uuid_local = neighbor_prefix + time_str();
        std::filesystem::path out_dir = tgt_dir / uuid_local;

        // Meta
        Json neighbor_meta;
        neighbor_meta["source"] = "vc_grow_seg_from_seed";
        neighbor_meta["vc_gsfs_params"] = params;
        neighbor_meta["vc_gsfs_mode"] = mode;
        neighbor_meta["vc_gsfs_version"] = "dev";
        add_target_context(neighbor_meta, vol_path);

        out_surf->meta = neighbor_meta;
        if (!params.contains("refine")) {
            if (store) publish(*out_surf, uuid_local, neighbor_meta, {surface_uuid});
            else out_surf->saveAsNew(out_dir, true);
            return EXIT_SUCCESS;
        }

        // "refine": tracer parameters for a local resume of the projected
        // surface in this run, so the copy is one output surface.
        Json refine = params["refine"];
        if (!refine.is_object()) {
            std::cerr << "ERROR: gen_neighbor \"refine\" must be an object of tracer parameters" << std::endl;
            return EXIT_FAILURE;
        }
        if (!refine.contains("resume_opt")) refine["resume_opt"] = "local";
        for (auto& p : *out_surf->rawPointsPtr())
            if (!vc::geometry::validSurfacePoint(p)) p = invalid_marker;
        if (const int threads = refine.value("thread_limit", 0); threads > 0) omp_set_num_threads(threads);

        Json refine_meta;
        refine_meta["source"] = "vc_grow_seg_from_seed";
        refine_meta["vc_gsfs_params"] = refine;
        refine_meta["vc_gsfs_mode"] = std::string("resume");
        refine_meta["vc_gsfs_version"] = "dev";
        add_target_context(refine_meta, vol_path);
        std::unique_ptr<QuadSurface> refined;
        try {
            refined.reset(tracer(tracing_volume, 1.0, {0, 0, 0}, refine, voxelsize,
                                 out_surf.get(),
                                 store ? std::filesystem::path() : out_dir, refine_meta, corrections, nullptr));
        } catch (const std::exception& e) {
            std::cerr << "ERROR: vc_grow_seg_from_seed: neighbor refinement failed: " << e.what() << std::endl;
            return EXIT_FAILURE;
        }
        if (store) publish(*refined, uuid_local, refined->meta, {surface_uuid});
        else refined->saveAsNew(out_dir, true);
        return EXIT_SUCCESS;
    }

    // Never lose a surface this run did not make. When the output directory already
    // exists (--segment-name names an existing surface), snapshots go to a staging
    // directory beside it, and a result the area cutoff rejects leaves it untouched.
    const bool target_preexisting = !store && !seg_dir.empty() && std::filesystem::exists(seg_dir);
    std::filesystem::path staging_dir;
    if (target_preexisting && params.value("snapshot-interval", 0) > 0) {
        std::filesystem::path base = seg_dir.lexically_normal();
        if (base.filename().empty()) {
            base = base.parent_path();
        }
        // Claim a new directory so siblings and other runs' snapshots are never overwritten or removed.
        std::random_device rd;
        do {
            staging_dir = base;
            staging_dir += ".tracing-" + std::to_string(rd());
        } while (!std::filesystem::create_directory(staging_dir));
        std::cout << "snapshots go to " << staging_dir << " until the trace is accepted" << std::endl;
    }
    auto remove_staging = [&] {
        if (!staging_dir.empty()) {
            std::error_code ec;
            std::filesystem::remove_all(staging_dir, ec);
        }
    };

    QuadSurface *surf = nullptr;
    try {
        surf = tracer(tracing_volume, 1.0, origin, params, voxelsize, resume_surf.get(),
                      staging_dir.empty() ? seg_dir : staging_dir, meta_params, corrections, nullptr);
    } catch (const std::exception& e) {
        // A growth failure (e.g. a remote normal-grid store whose metadata
        // could not be fetched) must exit as a normal tool failure, not crash
        // the process with an uncaught exception (SIGABRT). The bridge and the
        // GUI runner report a non-zero exit + this stderr line cleanly.
        std::cerr << "ERROR: vc_grow_seg_from_seed: segment growth failed: "
                  << e.what() << std::endl;
        if (!staging_dir.empty()) {
            std::cerr << "snapshots of the failed trace are in " << staging_dir.string() << std::endl;
        }
        return EXIT_FAILURE;
    }

    const bool timed_stop = surf->meta.value("stop_reason", std::string()) == "time_limit";
    if (min_area_cm > 0.0f) {
        // area_cm2 is guaranteed present here: the startup check rejects an
        // unusable voxel size, and storeAreaMeta() omits the key only then.
        const double area_cm2 = surf->meta["area_cm2"].get<double>();
        if (area_cm2 < min_area_cm && timed_stop && !min_area_explicit) {
            std::cout << "keeping the surface stopped by time_limit_s although area_cm2 " << area_cm2
                      << " is below the default min_area_cm " << min_area_cm
                      << " (set min_area_cm to apply a cutoff to timed stops)" << std::endl;
        } else if (area_cm2 < min_area_cm) {
            std::cout << "discarding generated surface because area_cm2 " << area_cm2
                      << " is below min_area_cm " << min_area_cm << std::endl;
            remove_staging();
            if (target_preexisting) {
                std::cout << "kept the existing surface in " << seg_dir.string() << std::endl;
            } else if (!store && !seg_dir.empty() && std::filesystem::exists(seg_dir)) {
                std::filesystem::remove_all(seg_dir);
            }
#if defined(_WIN32)
            // See end of main(): skip CRT teardown, worker threads deadlock it.
            std::cout.flush();
            std::cerr.flush();
            std::_Exit(EXIT_SUCCESS);
#else
            return EXIT_SUCCESS;
#endif
        }
    }

    if (store) {
        // Overlap relationships between stored surfaces are discovered by vc_object_links.
        std::vector<std::string> sources;
        if (mode == "resume") sources.push_back(surface_uuid);
        else if (mode == "expansion" && src) sources.push_back(src->id);
        publish(*surf, seg_name, surf->meta, sources);
        delete surf;
        return EXIT_SUCCESS;
    }

    std::cout << "saving " << seg_dir.string() << std::endl;
    surf->saveAsNew(seg_dir, true);
    surf->path = seg_dir;
    if (freeze_old) {
        // resume_freeze_old: read the saved surface back. Every point must come back as the format stores it:
        // unchanged when valid, (-1,-1,-1) otherwise. The loader drops what validSurfacePoint rejects and what
        // tifxyz does not keep (vertexValid: any negative or non-finite coordinate), which new points
        // extrapolated past the volume edge may be.
        std::string problem;
        int n = 0;
        try {
            auto reread = load_quad_from_tifxyz(seg_dir);
            const cv::Mat_<cv::Vec3f> saved = surf->rawPoints();
            const cv::Mat_<cv::Vec3f> back = reread->rawPoints();
            if (saved.size() != back.size()) {
                problem = "size differs: " + std::to_string(saved.cols) + "x" + std::to_string(saved.rows) +
                          " traced vs " + std::to_string(back.cols) + "x" + std::to_string(back.rows) + " re-read";
            } else {
                const cv::Vec3f invalid(-1, -1, -1);
                int bad = 0;
                for (int r = 0; r < saved.rows; ++r)
                    for (int c = 0; c < saved.cols; ++c) {
                        if (saved(r, c)[0] == -1) continue;
                        const bool valid = vc::geometry::validSurfacePoint(saved(r, c)) && vcr::tifxyz::vertexValid(saved(r, c).val);
                        n += valid;
                        const cv::Vec3f& expect = valid ? saved(r, c) : invalid;
                        if (std::memcmp(&expect, &back(r, c), sizeof(cv::Vec3f)) != 0) ++bad;
                    }
                if (bad) problem = std::to_string(bad) + " points differ";
            }
        } catch (const std::exception& e) {
            problem = std::string("could not re-read it: ") + e.what();
        }
        if (!problem.empty()) {
            // Do not leave a surface that looks valid: move it aside, and clean the staging directory.
            std::filesystem::path failed = seg_dir.lexically_normal();
            if (failed.filename().empty()) failed = failed.parent_path();
            failed += ".freeze_failed";
            std::error_code ec;
            if (std::filesystem::exists(failed, ec)) ec = std::make_error_code(std::errc::file_exists);
            else std::filesystem::rename(seg_dir, failed, ec);
            std::cerr << "ERROR: resume_freeze_old: the saved surface differs from the traced one after re-reading ("
                      << problem << "); " << (ec ? "left in " + seg_dir.string() : "moved to " + failed.string())
                      << std::endl;
            remove_staging();
            delete surf;
            for (auto sm : surfs_v) {
                delete sm;
            }
#if defined(_WIN32)
            // See end of main(): skip CRT teardown, worker threads deadlock it.
            std::cout.flush();
            std::cerr.flush();
            std::_Exit(EXIT_FAILURE);
#else
            return EXIT_FAILURE;
#endif
        }
        std::cout << "resume_freeze_old: re-read check OK, " << n << " valid points identical" << std::endl;
    }
    remove_staging();

    delete surf;
    for (auto sm : surfs_v) {
        delete sm;
    }

#if defined(_WIN32)
    // Skip CRT shutdown: live worker threads (vc_reader pools, OpenMP)
    // deadlock Windows DLL-detach/static-destructor teardown, leaving the
    // process alive after main() returns — VC3D then never sees the tool
    // finish. Same approach as VC3D's own main().
    std::cout.flush();
    std::cerr.flush();
    std::_Exit(EXIT_SUCCESS);
#else
    return EXIT_SUCCESS;
#endif
}
