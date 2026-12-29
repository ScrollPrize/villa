#pragma once
// A projection entry of a BLISS master that is still being recorded. Until the entry ends, the master holds its
// latched values (angles, heights, times: lists that grow as the scan goes) and no frame dataset: the virtual
// dataset that maps the detector's files is written when the entry ends. The frames are then taken from the files
// themselves: Lima writes scanNNNN/<prefix>XXXX.h5 (NNNN the entry's number) with a fixed number of frames each, as
// the finished entries of the same master show.
//
// Frames counted: those of the files in the entry's folder numbered from 0 without a gap, leaving out the last
// (it may be the one being written), and no more than the shortest of the entry's latched lists (the lists are
// flushed at different moments). The scan readers cut every per-frame list to that count.
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

#include <hdf5.h>

namespace vc_tomography::calibration {

struct Recording {
    std::vector<std::string> files;  // whole files, in order
    std::string dataset;             // of the frames in each
    std::int64_t per_file = 0;
    std::int64_t frames = 0;         // described by the record and held by `files`
    int rows = 0, cols = 0;
    std::string dtype;
};

// whether the entry has started and not ended (a start_time and no end_time)
bool being_recorded(hid_t master, const std::string& entry);

// The frames so far of such an entry; none when the entry has ended, holds no latched list yet, no finished entry
// of the master shows how the detector's files are named, or no whole file is there.
std::optional<Recording> frames_being_recorded(hid_t master, const std::string& master_dir, const std::string& entry, const std::string& detector);

}  // namespace vc_tomography::calibration
