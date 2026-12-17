#pragma once
// Fast reader for raw detector frames stored one HDF5 chunk per frame
// (Lima files: dataset (n, rows, cols) uint16, chunks (1, rows, cols), no
// filters) or as a contiguous dataset. HDF5 is only used to locate each frame's
// bytes; the data is then read with pread(), in parallel over files.
//
// Also read: frames stored as JPEG 2000, one codestream per chunk of (1, r, cols)
// through the blosc2 filter (id 32026), as ESRF BM18 writes projections. Only the
// chunks a request touches are decoded, in parallel over chunks. This needs vc_tomography
// built with OpenJPEG; the values of an irreversible codestream are that decoder's
// (src/io/j2k_chunk.hpp). Any other compression is refused.
//
// At a reduced resolution (reduce = 1, 2 or 3: a half, a quarter, an eighth) the reader gives frames of
// (rows, cols) / 2^reduce values, from the lower resolutions a JPEG 2000 codestream holds: everything below
// (rows(), cols(), every row index and count, the cache) is then in reduced values. Value (j, k) of a reduced
// frame is the wavelet's low band at the stored pixel (j, k) 2^reduce (src/io/j2k_chunk.hpp): a geometry in
// stored pixels holds for the reduced frame with every position divided by 2^reduce, nothing added. Only
// compressed frames have such resolutions (plain ones are refused), and internal chunk boundaries must align with the
// reduced grid. Partial last rows and columns are rounded up.
//
// Also read: a scan group of a projection store (vc_tomography/projection_store.hpp: a multiscale Zarr of frames made
// from such files) given in place of a file. Its frame indices count the group's frames, reduce = 0 .. 3 selects
// the level (one the store does not hold is refused), and the values are those the files give at that reduce
// with decoder="openjph".
// storage() of a group reports codec "projection store (Zarr)", compressed false and the chunk_rows of the files
// the store was made from.
//
// A bin of b x b (bin = b > 1, with reduce 0): frames of (rows / b, cols / b) values (rounded down: the stored rows and
// columns beyond the last whole bin are left out), value (j, k) the mean of the stored pixels (j b .. j b + b - 1,
// k b .. k b + b - 1), as a detector's mean binning (Lima Bin_Mean) gives it. uint16 values are rounded to the
// nearest count (halves up), float32 ones are the mean as it is. Everything below (rows(), cols(), every row index
// and count) is then in binned values; the stored frames may be of any kind (plain, JPEG 2000 read whole, a
// projection store's level 0), all of their rows of a bin are read. The binned pixel (j, k) is centred on the
// stored position (j, k) b + (b - 1) / 2 (FrameGrid, below), not on (j, k) b as a reduced one is.
//
// dtype="float32": also reads reconstructed B2JPF32 HTJ2K volumes using OpenJPH
// (fetched by CMake). Odd frame dimensions round up at lower resolutions. Whole
// frame chunks may be odd; internal chunk boundaries must align with 2^reduce.
// selective=true seeks over unused resolution packets; the bytes saved depend on
// packet order. selective=false preloads the codestream before the same decoding.
// This reduces X/Y only: frames along Z remain independently addressable.
// decoder="openjph" also enables selective HTJ2K reads for uint16 projections.
// "auto" preserves OpenJPEG for uint16 and uses OpenJPH for float32.
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "vc_tomography/common.hpp"

namespace vc_tomography {

// How the frames read relate to the frames stored: pixel q of a frame read sits at the stored position
// factor q + origin, the same along rows and columns. A geometry in stored pixels holds for the frames read with
// every position p taken to (p - origin) / factor and every length (a difference of positions) to length / factor.
//   reduce r (a JPEG 2000 codestream's lower resolution, a projection store's level): factor 2^r, origin 0 (the
//            wavelet's low band at the stored pixel factor q)
//   bin b    (the mean of b x b stored pixels, RawReader's bin): factor b, origin (b - 1) / 2 (the middle of the bin)
struct FrameGrid {
    int factor = 1;
    double origin = 0;
    // reduce 0 .. 3 and bin >= 1, not both above their first value (an Error otherwise)
    static FrameGrid of(int reduce, int bin);
    bool binned() const { return factor > 1 && origin != 0; }
    double read(double stored) const { return (stored - origin) / factor; }    // a position
    double stored(double read) const { return factor * read + origin; }
    // the frames read of frames of n stored rows (or columns): whole bins, or a reduced resolution's (rounded up)
    int size(int n) const;
    std::string text() const;  // "1/2^r (reduce r)", "bin b x b", "as stored"
};

class RawReader {
  public:
    // rows, cols: of a frame as stored
    RawReader(std::vector<std::string> files, std::string dataset, int rows, int cols, int reduce = 0,
              std::string dtype = "uint16", bool selective = true, std::string decoder = "auto", int bin = 1);
    ~RawReader();

    int rows() const { return bin_ > 1 ? binned_rows_ : rows_; }  // of a frame as it is read (reduced or binned)
    int cols() const { return bin_ > 1 ? binned_cols_ : cols_; }
    int reduce() const { return reduce_; }
    int bin() const { return bin_; }
    FrameGrid grid() const { return FrameGrid::of(reduce_, bin_); }
    const std::string& dtype() const { return dtype_; }
    // Payload bytes requested through pread, including compressed headers. Excludes
    // HDF5 metadata and any read-ahead/caching performed by the filesystem.
    std::uint64_t bytes_read() const;
    std::size_t n_files() const { return files_.size(); }
    const std::string& file(std::size_t i) const { return files_[i]; }

    // File `file` is a partial local copy of a remote source: only the byte ranges [offsets[i], offsets[i] +
    // lengths[i]) hold the source's bytes, the rest reads as zeros. A read of compressed chunk bytes outside
    // them then throws ("not fetched") instead of decoding zeros, so the caller can fetch more and retry.
    // HDF5 metadata is read by libhdf5 and is not checked. Set before reading; not thread safe with reads.
    void set_fetched(int file, const std::vector<std::int64_t>& offsets, const std::vector<std::int64_t>& lengths);

    // Remote files (vc_tomography/remote.hpp: the names are https URLs). Plain frames are read by byte ranges, one
    // request for each frame's rows, and nothing is kept; where a file's frames are is found from its first bytes.
    // keep_whole: these files will be read again and again (a reconstruction walking through their frames): each is
    // fetched whole into the stream directory when it is next read, and read from there like a file on disk.
    // release: no more reads of these files are expected; the copies are deleted, and a later read is by byte ranges
    // again. The reader's end releases every file. Frames stored compressed are always fetched whole.
    // Both are for files of this reader's list by their index; local files are left alone.
    void keep_whole(const std::vector<int>& files);
    void release(const std::vector<int>& files);
    // Where the frames of these remote files are, found for all of them at once (the requests for their metadata
    // go out together) instead of file by file at each one's first read. For a reader that will come to most of
    // its files in no particular order (a calibration); local files are left alone.
    void locate(const std::vector<int>& files);
    bool remote(int file) const { return file >= 0 && static_cast<std::size_t>(file) < remote_.size() && remote_[file]; }
    std::int64_t stored_bytes(int file) const;  // the file's size

    // How a file stores its frames (only headers of the first compressed chunk are read).
    struct Storage {
        bool compressed = false;
        int chunk_rows = 0;         // rows per chunk of a compressed file
        std::string codec;          // "" for plain values
        bool reversible = true;     // false: the stored values are not the detector's
        int bit_depth = 16;
        std::int64_t frames = 0;
        double bytes_per_frame = 0;  // as stored
    };
    Storage storage(int file);

    // For i in [0, n): rows [row0[i], row0[i] + nrows) of frame (file_index[i], frame_index[i])
    // -> out[i] (nrows, cols) uint16. Rows outside [0, rows) are filled with 0.
    // out_stride: elements between consecutive outputs (0: nrows * cols)
    void read_rows(const int32_t* file_index, const int32_t* frame_index, const int32_t* row0, std::size_t n,
                   int nrows, uint16_t* out, int n_threads = 0, std::size_t out_stride = 0);

    void read_rows(const int32_t* file_index, const int32_t* frame_index, const int32_t* row0, std::size_t n,
                   int nrows, float* out, int n_threads = 0, std::size_t out_stride = 0);

    // Decoded chunks of compressed frames kept between calls, up to `bytes` (0, the default: none), the least
    // recently used dropped first. For readers that come back to the same frames (blocks of a calibration that
    // overlap); a reader that takes every frame once should leave it off. Plain frames are never kept.
    void set_cache_bytes(std::size_t bytes);
    // chunks taken from the cache and chunks decoded, since the reader was made
    void cache_counts(std::uint64_t& hits, std::uint64_t& decoded) const;

    // Decoding ahead: `threads` workers of the reader's own (0, the default: none) that decode the chunks of
    // rows announced with prefetch_rows into the cache while the caller does something else; a later read_rows
    // takes them from there, waiting for one that is being decoded. Nothing is announced twice. Needs the cache.
    void set_prefetch_threads(int threads);
    // the rows of a coming read_rows (same arguments); returns at once. Errors are left to the read itself.
    // Plain frames of remote files read by byte ranges need neither the cache nor the workers: their rows are
    // requested at once in the background, all of a call together, and a read of rows within an announced window
    // takes them from there (up to 4 GiB of announced rows are held, the oldest dropped first).
    void prefetch_rows(const int32_t* file_index, const int32_t* frame_index, const int32_t* row0, std::size_t n, int nrows);

    // Whole frames: out (n, rows, cols)
    void read_frames(const int32_t* file_index, const int32_t* frame_index, std::size_t n, uint16_t* out,
                     int n_threads = 0);
    void read_frames(const int32_t* file_index, const int32_t* frame_index, std::size_t n, float* out,
                     int n_threads = 0);
    // Whole frames in pieces of `nrows` rows: visit(i, r0, nr, data) with data = rows [r0, r0 + nr) of frame i, in
    // row order for each frame, from the reading threads (frames in parallel, any order). `data` is that thread's
    // buffer, valid during the call (small pieces stay in its cache: the frame is traversed once).
    void visit_frames(const int32_t* file_index, const int32_t* frame_index, std::size_t n, int nrows,
                      const std::function<void(std::size_t, int, int, const uint16_t*)>& visit, int n_threads = 0);

  private:
    struct FileInfo;
    const FileInfo& info(int file);  // lazily inspects the file (thread safe)
    void validate_info(const FileInfo& fi, const std::string& path) const;
    int chunk_rows_of(const FileInfo& fi) const;
    std::shared_ptr<FileInfo> inspect(const std::string& local, const std::string& path);  // the HDF5 file `local`, named `path`
    std::shared_ptr<FileInfo> inspect(std::int64_t file_id, const std::string& path);      // an open HDF5 file (hid_t)
    std::shared_ptr<FileInfo> inspect_remote(int file);
    void prepare(const std::vector<int>& files);  // remote files of a coming read, fetched concurrently
    bool ranged(int file);                        // a remote file read by byte ranges (inspected)
    bool is_whole(int file);                      // a remote file explicitly held whole (keep_whole)
    std::vector<std::uint8_t> remote_, whole_;    // per file: remote; to be held whole (under Sync::modes)
    bool any_remote(const int32_t* files, std::size_t n) const;   // a request reads a remote file

    void decode_chunk(int fd, int file, const FileInfo& fi, std::size_t at,
                      std::vector<std::uint8_t>& raw, void* tile,
                      const std::uint8_t* preloaded = nullptr, std::size_t preloaded_bytes = 0);
    void read_rows_impl(const int32_t*, const int32_t*, const int32_t*, std::size_t, int, void*, int, std::size_t);
    // read_rows of a reader with a bin: the stored rows of the bins read through read_rows_impl, a batch of frames at a
    // time, and averaged
    template <class T>
    void read_binned(const int32_t*, const int32_t*, const int32_t*, std::size_t, int, T*, int, std::size_t);
    // read_rows of a reader without a bin: batches of frames read through read_rows_impl by several streams at once
    // (remote files; local ones in one call)
    void read_streamed(const int32_t*, const int32_t*, const int32_t*, std::size_t, int, void*, int, std::size_t);
    int bin_ = 1, binned_rows_ = 0, binned_cols_ = 0;
    std::string dtype_;
    int sample_bytes_;
    bool selective_, use_openjph_;
    std::vector<std::string> files_;
    std::string dataset_;
    int rows_, cols_;  // as read
    int stored_rows_, stored_cols_, reduce_;
    std::vector<std::shared_ptr<const FileInfo>> infos_;
    std::vector<std::vector<std::pair<std::int64_t, std::int64_t>>> fetched_;  // per file: sorted, merged [begin, end)
    void require_fetched(int file, std::int64_t offset, std::size_t n) const;
    struct Sync;
    std::unique_ptr<Sync> sync_;
    struct Cache;
    std::unique_ptr<Cache> cache_;
    struct Ahead;
    std::unique_ptr<Ahead> ahead_;
};

// Frames stored as JPEG 2000 (above): whether this build reads them, and the bytes of one HDF5 chunk for
// (rows, cols) values as the blosc2 filter stores them, with a reversible (exact) codestream. The second is for
// tests and synthetic records; real ones are written by the detector software.
bool jpeg2000_frames_supported();
bool htj2k_float_frames_supported();
std::vector<std::uint8_t> jpeg2000_chunk(const std::uint16_t* values, int rows, int cols);

}  // namespace vc_tomography
