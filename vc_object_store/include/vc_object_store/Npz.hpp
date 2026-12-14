#pragma once
// NumPy .npz files: a zip archive (stored, not compressed) of .npy arrays, one per name, as numpy.load reads them.
// C order, little endian. Archives of at most 4 GiB (no zip64).

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <map>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

namespace vc::objects {

struct NpyArray {
    std::string dtype;            // numpy's descr: <f8, <f4, <i8, <i4, |u1
    std::vector<int64_t> shape;   // empty: a scalar
    std::vector<std::byte> data;

    template<class T> std::vector<T> values() const;  // the elements as T (dtype must match T)
    template<class T> T scalar() const;               // the one element
};

template<class T> const char* npyDtype();
template<> inline const char* npyDtype<double>() { return "<f8"; }
template<> inline const char* npyDtype<float>() { return "<f4"; }
template<> inline const char* npyDtype<int64_t>() { return "<i8"; }
template<> inline const char* npyDtype<int32_t>() { return "<i4"; }
template<> inline const char* npyDtype<uint8_t>() { return "|u1"; }

template<class T> NpyArray npyArray(std::span<const T> values, std::vector<int64_t> shape)
{
    NpyArray a{npyDtype<T>(), std::move(shape), std::vector<std::byte>(values.size_bytes())};
    if (!values.empty()) std::memcpy(a.data.data(), values.data(), values.size_bytes());
    return a;
}
template<class T> NpyArray npyArray(const std::vector<T>& values) { return npyArray(std::span<const T>(values), {int64_t(values.size())}); }
template<class T> NpyArray npyScalar(T value) { return npyArray(std::span<const T>(&value, 1), {}); }

template<class T> std::vector<T> NpyArray::values() const
{
    if (dtype != npyDtype<T>() || data.size() % sizeof(T)) throw std::runtime_error("npz: an array of " + dtype + " read as " + npyDtype<T>());
    std::vector<T> out(data.size() / sizeof(T));
    if (!out.empty()) std::memcpy(out.data(), data.data(), data.size());
    return out;
}
template<class T> T NpyArray::scalar() const
{
    const auto v = values<T>();
    if (v.size() != 1) throw std::runtime_error("npz: not a single value");
    return v[0];
}

// Writes atomically (a temporary file renamed into place).
void writeNpz(const std::filesystem::path& path, const std::map<std::string, NpyArray>& arrays);
std::map<std::string, NpyArray> readNpz(const std::filesystem::path& path);

}  // namespace vc::objects
