#include "io/h5.hpp"

#include <algorithm>
#include <cstring>
#include <new>

namespace vc_tomography::h5 {

std::recursive_mutex& mutex() {
    static std::recursive_mutex m;
    return m;
}

namespace {

struct FaplConfig {
    std::shared_ptr<RemoteVfdState> state;
};

struct VfdFile {
    H5FD_t pub;
    std::shared_ptr<RemoteVfdState> state;
    haddr_t eoa = 0;
};

void* vfd_fapl_get(H5FD_t* file) {
    const auto* f = reinterpret_cast<const VfdFile*>(file);
    try {
        return new FaplConfig{f->state};
    } catch (...) {
        return nullptr;
    }
}

void* vfd_fapl_copy(const void* fapl) {
    if (!fapl) return nullptr;
    const auto* src = static_cast<const FaplConfig*>(fapl);
    try {
        return new FaplConfig{src->state};
    } catch (...) {
        return nullptr;
    }
}

herr_t vfd_fapl_free(void* fapl) {
    delete static_cast<FaplConfig*>(fapl);
    return 0;
}

H5FD_t* vfd_open(const char*, unsigned flags, hid_t fapl_id, haddr_t) {
    if (flags & (H5F_ACC_RDWR | H5F_ACC_CREAT | H5F_ACC_TRUNC | H5F_ACC_EXCL)) return nullptr;
    const auto* cfg = static_cast<const FaplConfig*>(H5Pget_driver_info(fapl_id));
    if (!cfg || !cfg->state) return nullptr;
    auto* f = new (std::nothrow) VfdFile{};
    if (!f) return nullptr;
    std::memset(&f->pub, 0, sizeof(f->pub));
    f->state = cfg->state;
    f->eoa = 0;
    return &f->pub;
}

herr_t vfd_close(H5FD_t* file) {
    delete reinterpret_cast<VfdFile*>(file);
    return 0;
}

int vfd_cmp(const H5FD_t* f1, const H5FD_t* f2) {
    const auto* a = reinterpret_cast<const VfdFile*>(f1);
    const auto* b = reinterpret_cast<const VfdFile*>(f2);
    if (a->state->url < b->state->url) return -1;
    if (a->state->url > b->state->url) return 1;
    return 0;
}

herr_t vfd_query(const H5FD_t*, unsigned long* flags) {
    if (flags) *flags = 0;
    return 0;
}

haddr_t vfd_get_eoa(const H5FD_t* file, H5FD_mem_t) {
    return reinterpret_cast<const VfdFile*>(file)->eoa;
}

herr_t vfd_set_eoa(H5FD_t* file, H5FD_mem_t, haddr_t addr) {
    reinterpret_cast<VfdFile*>(file)->eoa = addr;
    return 0;
}

haddr_t vfd_get_eof(const H5FD_t* file, H5FD_mem_t) {
    return static_cast<haddr_t>(reinterpret_cast<const VfdFile*>(file)->state->size);
}

herr_t vfd_read(H5FD_t* file, H5FD_mem_t, hid_t, haddr_t addr, size_t size, void* buffer) {
    if (size == 0) return 0;
    auto* f = reinterpret_cast<VfdFile*>(file);
    RemoteVfdState& st = *f->state;
    auto* dst = static_cast<std::uint8_t*>(buffer);
    if (st.size <= 0 || addr >= static_cast<haddr_t>(st.size)) {
        std::memset(dst, 0, size);
        return 0;
    }
    const std::int64_t start = static_cast<std::int64_t>(addr);
    const std::int64_t valid_end = std::min<std::int64_t>(st.size, start + static_cast<std::int64_t>(size));
    const std::int64_t first_block = (start / kVfdBlockSize) * kVfdBlockSize;
    const std::int64_t last_block = ((valid_end - 1) / kVfdBlockSize) * kVfdBlockSize;
    try {
        std::vector<std::int64_t> missing;
        for (std::int64_t b = first_block; b <= last_block; b += kVfdBlockSize) {
            st.accessed.insert(b);
            if (st.blocks.find(b) == st.blocks.end()) missing.push_back(b);
        }
        if (!missing.empty()) {
            std::vector<std::vector<std::uint8_t>> fetched(missing.size());
            std::vector<io::source::Range> ranges;
            ranges.reserve(missing.size());
            std::uint64_t nbytes = 0;
            for (std::size_t i = 0; i < missing.size(); ++i) {
                const std::int64_t b = missing[i];
                const std::size_t len = static_cast<std::size_t>(std::min<std::int64_t>(kVfdBlockSize, st.size - b));
                fetched[i].resize(len);
                ranges.push_back({&st.url, b, len, fetched[i].data()});
                nbytes += len;
            }
            if (st.read_fn) st.read_fn(ranges);
            else io::source::read(ranges);
            st.bytes_fetched += nbytes;
            for (std::size_t i = 0; i < missing.size(); ++i) st.blocks.emplace(missing[i], std::move(fetched[i]));
        }
        std::int64_t pos = start;
        std::size_t out_off = 0;
        while (pos < valid_end) {
            const std::int64_t b = (pos / kVfdBlockSize) * kVfdBlockSize;
            const std::size_t in_block = static_cast<std::size_t>(pos - b);
            const auto& blk = st.blocks.at(b);
            const std::size_t take = static_cast<std::size_t>(std::min<std::int64_t>(valid_end - pos, static_cast<std::int64_t>(blk.size() - in_block)));
            std::memcpy(dst + out_off, blk.data() + in_block, take);
            pos += static_cast<std::int64_t>(take);
            out_off += take;
        }
        if (out_off < size) std::memset(dst + out_off, 0, size - out_off);
        return 0;
    } catch (const std::exception& e) {
        if (st.error.empty()) st.error = e.what();
        return -1;
    } catch (...) {
        if (st.error.empty()) st.error = "unknown error reading remote HDF5 block";
        return -1;
    }
}

herr_t vfd_write(H5FD_t*, H5FD_mem_t, hid_t, haddr_t, size_t, const void*) {
    return -1;
}

hid_t remote_vfd_id() {
    // Caller holds h5::mutex()
    static hid_t id = H5I_INVALID_HID;
    if (id != H5I_INVALID_HID && H5Iis_valid(id) > 0) return id;
    H5FD_class_t cls{};
#if H5_VERSION_GE(1, 14, 0)
    cls.version = H5FD_CLASS_VERSION;
    cls.value = static_cast<H5FD_class_value_t>(H5_VFD_RESERVED + 42);
#endif
    cls.name = "vc_tomography_remote";
    cls.maxaddr = HADDR_MAX - 1;
    cls.fc_degree = H5F_CLOSE_WEAK;
    cls.fapl_size = sizeof(FaplConfig);
    cls.fapl_get = vfd_fapl_get;
    cls.fapl_copy = vfd_fapl_copy;
    cls.fapl_free = vfd_fapl_free;
    cls.open = vfd_open;
    cls.close = vfd_close;
    cls.cmp = vfd_cmp;
    cls.query = vfd_query;
    cls.get_eoa = vfd_get_eoa;
    cls.set_eoa = vfd_set_eoa;
    cls.get_eof = vfd_get_eof;
    cls.read = vfd_read;
    cls.write = vfd_write;
    for (int i = 0; i < H5FD_MEM_NTYPES; ++i) cls.fl_map[i] = H5FD_MEM_DEFAULT;
    id = H5FDregister(&cls);
    if (id < 0) throw IoError("cannot register remote HDF5 file driver");
    return id;
}

}  // namespace

Id open_remote(const std::shared_ptr<RemoteVfdState>& state) {
    if (!state) throw IoError("open_remote: null state");
    std::lock_guard<std::recursive_mutex> lock(mutex());
    quiet();
    const hid_t driver = remote_vfd_id();
    Id fapl(H5Pcreate(H5P_FILE_ACCESS), H5Pclose);
    if (!fapl) throw IoError("cannot create HDF5 file access property list for " + state->url);
    FaplConfig cfg{state};
    if (H5Pset_driver(fapl.id, driver, &cfg) < 0)
        throw IoError("cannot attach remote HDF5 driver for " + state->url);
    Id f(H5Fopen(state->url.c_str(), H5F_ACC_RDONLY, fapl.id), H5Fclose);
    if (!f) {
        if (!state->error.empty()) throw IoError("cannot open HDF5 file " + state->url + ": " + state->error);
        throw IoError("cannot open HDF5 file " + state->url);
    }
    return f;
}

}  // namespace vc_tomography::h5
