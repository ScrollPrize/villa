#pragma once
// A directory of its own for one test, removed with it.

#include <filesystem>
#include <random>
#include <string>
#include <system_error>

namespace vc::test {

struct TempDir {
    std::filesystem::path path;
    explicit TempDir(const std::string& tag)
    {
        std::mt19937_64 rng(std::random_device{}());
        path = std::filesystem::temp_directory_path() / ("vc_" + tag + "_" + std::to_string(rng()));
        std::filesystem::create_directories(path);
    }
    ~TempDir()
    {
        std::error_code ec;
        std::filesystem::remove_all(path, ec);
    }
    TempDir(const TempDir&) = delete;
    TempDir& operator=(const TempDir&) = delete;
};

}  // namespace vc::test
