#include "vc_object_store/Npz.hpp"

#include <zlib.h>

#include <cstring>
#include <fstream>
#include <iterator>
#include <limits>
#include <stdexcept>

namespace vc::objects {

namespace {

void put(std::string& out, uint64_t value, int bytes)
{
    for (int b = 0; b < bytes; ++b) out.push_back(char(value >> (8 * b) & 0xff));
}
uint64_t get(const std::string& in, std::size_t at, int bytes)
{
    if (at + std::size_t(bytes) > in.size()) throw std::runtime_error("npz: truncated archive");
    uint64_t v = 0;
    for (int b = 0; b < bytes; ++b) v |= uint64_t(uint8_t(in[at + std::size_t(b)])) << (8 * b);
    return v;
}

// The .npy bytes: version 1.0 header (padded to 64 bytes), then the data.
std::string npy(const NpyArray& a)
{
    std::string shape = "(";
    for (std::size_t i = 0; i < a.shape.size(); ++i) shape += (i ? ", " : "") + std::to_string(a.shape[i]);
    shape += a.shape.size() == 1 ? ",)" : ")";
    std::string dict = "{'descr': '" + a.dtype + "', 'fortran_order': False, 'shape': " + shape + ", }";
    const std::size_t lead = 10;
    while ((lead + dict.size() + 1) % 64) dict += ' ';
    dict += '\n';
    std::string out = "\x93NUMPY";
    out += char(1); out += char(0);
    put(out, dict.size(), 2);
    out += dict;
    out.append(reinterpret_cast<const char*>(a.data.data()), a.data.size());
    return out;
}

NpyArray parseNpy(const std::string& bytes, const std::string& name)
{
    if (bytes.size() < 10 || bytes.compare(0, 6, "\x93NUMPY") != 0) throw std::runtime_error("npz: " + name + " is not a .npy array");
    const int major = uint8_t(bytes[6]);
    const std::size_t headerBytes = major == 1 ? get(bytes, 8, 2) : get(bytes, 8, 4), start = (major == 1 ? 10 : 12) + headerBytes;
    const std::string header = bytes.substr(major == 1 ? 10 : 12, headerBytes);
    const auto field = [&](const std::string& key) {
        const auto at = header.find("'" + key + "'");
        if (at == std::string::npos) throw std::runtime_error("npz: " + name + " has no " + key);
        return header.find(':', at) + 1;
    };
    NpyArray a;
    {
        const auto q0 = header.find('\'', field("descr")), q1 = header.find('\'', q0 + 1);
        a.dtype = header.substr(q0 + 1, q1 - q0 - 1);
    }
    if (header.find("True", field("fortran_order")) < header.find(',', field("fortran_order")))
        throw std::runtime_error("npz: " + name + " is in Fortran order");
    {
        const auto open = header.find('(', field("shape")), close = header.find(')', open);
        std::string inner = header.substr(open + 1, close - open - 1);
        std::size_t at = 0;
        while (at < inner.size()) {
            const auto comma = inner.find(',', at);
            const auto part = inner.substr(at, comma == std::string::npos ? std::string::npos : comma - at);
            if (part.find_first_of("0123456789") != std::string::npos) a.shape.push_back(std::stoll(part));
            if (comma == std::string::npos) break;
            at = comma + 1;
        }
    }
    a.data.resize(bytes.size() - start);
    if (!a.data.empty()) std::memcpy(a.data.data(), bytes.data() + start, a.data.size());
    return a;
}

}  // namespace

void writeNpz(const std::filesystem::path& path, const std::map<std::string, NpyArray>& arrays)
{
    const auto temporary = path.string() + ".partial";
    std::ofstream file(temporary, std::ios::binary | std::ios::trunc);
    if (!file) throw std::runtime_error("npz: cannot write " + temporary);
    std::string central;
    uint64_t offset = 0;
    for (const auto& [key, array] : arrays) {
        const std::string name = key + ".npy", body = npy(array);
        const uint32_t crc = uint32_t(crc32(0L, reinterpret_cast<const Bytef*>(body.data()), uInt(body.size())));
        if (offset + body.size() + 30 + name.size() > std::numeric_limits<uint32_t>::max())
            throw std::runtime_error("npz: " + path.string() + " would exceed 4 GiB");
        std::string local;
        put(local, 0x04034b50, 4); put(local, 20, 2); put(local, 0, 2); put(local, 0, 2); put(local, 0, 2); put(local, 0x21, 2);
        put(local, crc, 4); put(local, body.size(), 4); put(local, body.size(), 4); put(local, name.size(), 2); put(local, 0, 2);
        local += name;
        put(central, 0x02014b50, 4); put(central, 20, 2); put(central, 20, 2); put(central, 0, 2); put(central, 0, 2); put(central, 0, 2);
        put(central, 0x21, 2); put(central, crc, 4); put(central, body.size(), 4); put(central, body.size(), 4); put(central, name.size(), 2);
        put(central, 0, 2); put(central, 0, 2); put(central, 0, 2); put(central, 0, 2); put(central, 0, 4); put(central, offset, 4);
        central += name;
        file.write(local.data(), std::streamsize(local.size()));
        file.write(body.data(), std::streamsize(body.size()));
        offset += local.size() + body.size();
    }
    std::string end;
    put(end, 0x06054b50, 4); put(end, 0, 2); put(end, 0, 2); put(end, arrays.size(), 2); put(end, arrays.size(), 2);
    put(end, central.size(), 4); put(end, offset, 4); put(end, 0, 2);
    file.write(central.data(), std::streamsize(central.size()));
    file.write(end.data(), std::streamsize(end.size()));
    file.close();
    if (!file) throw std::runtime_error("npz: cannot write " + temporary);
    std::filesystem::rename(temporary, path);
}

std::map<std::string, NpyArray> readNpz(const std::filesystem::path& path)
{
    std::ifstream file(path, std::ios::binary);
    if (!file) throw std::runtime_error("npz: cannot open " + path.string());
    const std::string bytes((std::istreambuf_iterator<char>(file)), std::istreambuf_iterator<char>());
    const auto endAt = bytes.rfind(std::string("PK\x05\x06", 4));
    if (endAt == std::string::npos) throw std::runtime_error("npz: " + path.string() + " is not a zip archive");
    const auto entries = get(bytes, endAt + 10, 2);
    std::size_t at = get(bytes, endAt + 16, 4);
    std::map<std::string, NpyArray> out;
    for (uint64_t e = 0; e < entries; ++e) {
        if (get(bytes, at, 4) != 0x02014b50) throw std::runtime_error("npz: " + path.string() + ": bad central directory");
        const auto method = get(bytes, at + 10, 2), size = get(bytes, at + 20, 4), nameBytes = get(bytes, at + 28, 2),
                   extra = get(bytes, at + 30, 2), comment = get(bytes, at + 32, 2), local = get(bytes, at + 42, 4);
        std::string name = bytes.substr(at + 46, nameBytes);
        at += 46 + nameBytes + extra + comment;
        if (method != 0) throw std::runtime_error("npz: " + path.string() + ": " + name + " is compressed (only stored arrays are read)");
        const std::size_t data = local + 30 + get(bytes, local + 26, 2) + get(bytes, local + 28, 2);
        if (name.size() > 4 && name.compare(name.size() - 4, 4, ".npy") == 0) name.resize(name.size() - 4);
        out[name] = parseNpy(bytes.substr(data, size), name);
    }
    return out;
}

}  // namespace vc::objects
