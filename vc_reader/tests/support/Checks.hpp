#pragma once
// What the native tests check with and build their fixtures from.

#include "vc_reader/zarr_write.hpp"

#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>

namespace vcr::test {

inline void require(bool value, const std::string& message)
{
    if (!value)
        throw std::runtime_error(message);
}

template <class Error, class F>
bool raises(F&& call)
{
    try {
        call();
    } catch (const Error&) {
        return true;
    }
    return false;
}

// A text file, replacing what was there, in folders made as needed.
inline void write(const std::filesystem::path& path, const std::string& text)
{
    std::filesystem::create_directories(path.parent_path());
    std::ofstream(path, std::ios::trunc) << text;
}

// A small uncompressed 2x2x2 array.
inline void array(const std::filesystem::path& path)
{
    zarr::CreateOptions create;
    create.shape = create.chunks = {2, 2, 2};
    create.compressor = "";
    zarr::Writer::create(path, create);
}

}  // namespace vcr::test
