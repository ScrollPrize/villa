#pragma once
// The measurement of one pair of blocks that, according to the record, hold the same lines: cut from raw frames
// at whole frames, rows and columns (view_plan.hpp), converted to line integrals with the scan's own dark and
// mean flat (frames.hpp), and registered (registration.hpp), cutting B again by whole samples until less than a
// sample is left. check_views (check_overlapping_views.cpp) and Session::measure (session.hpp) both measure through this.
#include <chrono>
#include <cstdint>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

#include "calibration/view_plan.hpp"
#include "vc_tomography/calibration/registration.hpp"
#include "vc_tomography/calibration/record_checks.hpp"
#include "vc_tomography/calibration/session.hpp"

namespace vc_tomography::calibration {

struct ViewScan {
    const Record* rec;
    Frames* frames;
    const FlatField* ff;
};

// A block of n samples cut with a margin of m on both sides
struct Size {
    int n = 0, m = 0;
    int total() const { return n + 2 * m; }
};
// the largest n <= max_inner with a margin m >= min_margin for which n and n + 2 m are quick transform sizes and
// n + 2 m <= max_total
Size pick_size(int max_total, int max_inner, int min_margin);
Size diagnostic_columns(const Size& full, const ViewOptions& opt);

struct Pairing {
    ViewScan A, B;
    int sa = 0, sb = 0;  // stretches
    const Trajectory* ta = nullptr;
    const Trajectory* tb = nullptr;
    double angle_offset = 0;
    bool mirror = false;
    // a model to be tested, applied to the blocks before they are registered (none in the view checks):
    const DetectorMap* map = nullptr;  // A's block is cut on the map's ideal grid, and B's too unless map_b is set
    const DetectorMap* map_b = nullptr;  // B's own map: what differs between two scans is tested on one of them
    double frame_shear = 0;            // B's frames are read at an angle that changes by this many frames per column
    double sway_px = 0, sway_phase_deg = 0;  // B's frames are read sway_px cos(angle - phase) columns further on (session.hpp)
    double sway_row_deg = 0;                 // ... each row at its own angle, this many degrees per row from the frame's
    bool sway_rows_from_middle = false;      // ... the rows counted from the middle row to both ends
};

struct Cut {
    int row_a = 0, col_a = 0, col_b = 0;  // first row and column of A's block; first column of B's block (before reversal)
    Size rows, cols;
};

struct Measured {
    BlockPlan plan;   // as finally cut
    Cut cut;
    double d[3] = {0, 0, 0};  // registration: frames against the plan; rows and columns including whole re-cuts
    double correlation = 0;
    // of the correlation at the registration (registration.hpp): frames^2, frames rows, frames columns, rows^2,
    // rows columns, columns^2
    double curvature[6] = {0, 0, 0, 0, 0, 0};
    int evaluations = 0, function_evaluations = 0;
    FitSummary solver;
    bool ok = false;
};

// first row of A's block so that it and B's block, N rows higher and with its margins, lie centred in the detector
bool place_rows(int rows, int N, const Size& size, int& row_a);

// Registrars of the block sizes in use, most recent first: their plans, weights and work memory serve every block
// of the same size.
struct Registrars {
    Device device = Device::CPU;
    std::vector<std::unique_ptr<Registrar>> items;
    Registrar& get(const int n[3], const int margin[3], const RegistrationOptions& opt);
};
Registrars& registrars();

// where the time of the view checks goes [s]
struct ViewTiming {
    double read = 0, integrals = 0, registration = 0;
    int blocks = 0, registrations = 0;
    int attempted_views = 0, rejected_views = 0;
};
ViewTiming& view_timing();

void keep_registration(const Registration& r, Measured& m);

// Small LRU cache of contiguous full-width raw row strips shared across consecutive column windows
// (exact numerics: returns the exact same uint16 pixels without re-reading the same rows 3-6x).
struct RawStripCache {
    struct Entry {
        const Frames* frames = nullptr;
        int stretch = -1;
        std::int64_t f0 = 0;
        int count = 0, row0 = 0, nrows = 0, cols = 0;
        std::vector<std::uint16_t> raw;
    };
    static constexpr std::size_t kMaxEntries = 8;
    std::vector<Entry> entries;  // most recent first

    const std::uint16_t* read(Frames& frames, int stretch, std::int64_t f0, int count, int row0, int nrows,
                              std::vector<std::uint16_t>& scratch, double& read_seconds) {
        const int cols = frames.cols();
        for (std::size_t i = 0; i < entries.size(); ++i) {
            const Entry& e = entries[i];
            if (e.frames == &frames && e.stretch == stretch && e.cols == cols &&
                f0 >= e.f0 && f0 + count <= e.f0 + e.count &&
                row0 >= e.row0 && row0 + nrows <= e.row0 + e.nrows) {
                if (i) std::rotate(entries.begin(), entries.begin() + static_cast<std::ptrdiff_t>(i),
                                   entries.begin() + static_cast<std::ptrdiff_t>(i) + 1);
                const Entry& hit = entries.front();
                if (f0 == hit.f0 && count == hit.count && row0 == hit.row0 && nrows == hit.nrows)
                    return hit.raw.data();
                scratch.resize(static_cast<std::size_t>(count) * static_cast<std::size_t>(nrows) * static_cast<std::size_t>(cols));
                for (int q = 0; q < count; ++q) {
                    const std::size_t src_off = (static_cast<std::size_t>(f0 - hit.f0 + q) * static_cast<std::size_t>(hit.nrows) +
                                                 static_cast<std::size_t>(row0 - hit.row0)) * static_cast<std::size_t>(cols);
                    const std::size_t dst_off = static_cast<std::size_t>(q) * static_cast<std::size_t>(nrows) * static_cast<std::size_t>(cols);
                    std::memcpy(scratch.data() + dst_off, hit.raw.data() + src_off,
                                static_cast<std::size_t>(nrows) * static_cast<std::size_t>(cols) * sizeof(std::uint16_t));
                }
                return scratch.data();
            }
        }
        Entry fresh;
        if (entries.size() >= kMaxEntries) {
            fresh = std::move(entries.back());
            entries.pop_back();
        }
        fresh.frames = &frames;
        fresh.stretch = stretch;
        fresh.f0 = f0;
        fresh.count = count;
        fresh.row0 = row0;
        fresh.nrows = nrows;
        fresh.cols = cols;
        fresh.raw.resize(static_cast<std::size_t>(count) * static_cast<std::size_t>(nrows) * static_cast<std::size_t>(cols));
        std::vector<std::int64_t> fr(static_cast<std::size_t>(count));
        std::vector<std::int32_t> r0(static_cast<std::size_t>(count), row0);
        for (int q = 0; q < count; ++q) fr[static_cast<std::size_t>(q)] = f0 + q;
        const auto t0 = std::chrono::steady_clock::now();
        frames.read_rows(stretch, fr.data(), r0.data(), static_cast<std::size_t>(count), nrows, fresh.raw.data());
        read_seconds += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        entries.insert(entries.begin(), std::move(fresh));
        return entries.front().raw.data();
    }
};

// cut both blocks, register, and cut B again by whole samples until less than a sample is left
bool measure(const Pairing& P, const BlockPlan& first_plan, Cut cut, const RegistrationOptions& ropt, const ViewOptions& opt, Measured& m,
             RawStripCache* strip_cache = nullptr);

// Many small blocks (patches) of one pair of views, all of one size and on one plan: each is measured as measure()
// measures it (the same cut, the same registration, the same re-cuts), but the frames are read once for all of
// them, and the patches are registered side by side (one registrar per thread on the CPU, the device's own on
// CUDA). A patch that needs frames or rows beyond what was read is measured by measure() itself. out: one per cut.
// whole: the block as one cut; it is registered first and the patches start where it ends (see the function).
void measure_patches(const Pairing& P, const BlockPlan& plan, const std::vector<Cut>& cuts, const RegistrationOptions& ropt, Device device, std::vector<Measured>& out,
                     const Cut* whole = nullptr, RawStripCache* strip_cache = nullptr);

}  // namespace vc_tomography::calibration
