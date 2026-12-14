// FieldCrossingStore: rows written by the sharded importer come back as the same columns, in any shard count.
#include "vc_object_store/objects/FieldCrossingStore.hpp"
#include "vc_object_store/objects/ObjectCollection.hpp"
#include "vc_object_store/Uuid.hpp"

#include <cmath>
#include <filesystem>
#include <iostream>
#include <map>
#include <stdexcept>

namespace fs = std::filesystem;
using namespace vc::objects;

#define CHECK(x) do { if (!(x)) throw std::runtime_error(std::string("check failed: ") + #x + " at line " + std::to_string(__LINE__)); } while (0)

int main()
{
    const auto root = fs::temp_directory_path() / ("field-crossings-" + util::newUuid());
    fs::create_directories(root);
    try {
        std::vector<FieldCrossingRow> rows(1000);
        for (size_t i = 0; i < rows.size(); ++i) {
            auto& r = rows[i];
            r.crossing = util::newUuid(); r.scaffoldFiber = util::newUuid(); r.tracedFiber = util::newUuid();
            r.scaffoldVersion = int64_t(i % 7 + 1); r.scaffoldFamily = int64_t(i % 2); r.tracedFamily = int64_t(1 - i % 2);
            r.arcScaffold = 0.5 * double(i); r.arcTraced = 2.0 * double(i);
            r.pointScaffold = {double(i), 1.0, 2.0}; r.pointTraced = {3.0, double(i), 4.0};
            r.sign = int64_t(i % 3) - 1; r.hasTransport = i % 5 != 0; r.transport = int64_t(i % 11) - 5;
            r.filtered = i % 13 == 0; r.parallel = i % 17 == 0;
            r.distance = i % 19 == 0 ? std::nan("") : 0.25 * double(i); r.closestDistance = 1.5;
        }
        for (const size_t workers : {size_t(1), size_t(4)}) {
            const auto path = root / ("store-" + std::to_string(workers) + ".vcobj");
            FieldCrossingStoreInfo info;
            info.inputs = R"({"scaffold":"s","search":1})";
            writeFieldCrossingStore(path, rows, info, workers);
            bool refused = false;
            try { writeFieldCrossingStore(path, rows, info, workers); } catch (const std::exception&) { refused = true; }
            CHECK(refused);
            OpenOptions options; options.readOnly = true;
            auto store = ObjectCollection::open(path, options);
            const auto txn = store.read();
            const auto stored = fieldCrossingStoreInfo(store, txn);
            CHECK(stored.crossings == int64_t(rows.size()));
            CHECK(stored.inputs == R"({"scaffold":"s","search":1})");
            const auto c = readFieldCrossingColumns(store, txn, 3);
            CHECK(c.rows == rows.size());
            std::map<std::string, size_t> at;
            for (size_t i = 0; i < rows.size(); ++i) at[rows[i].crossing] = i;
            const auto text = [](const std::vector<uint8_t>& bytes, size_t row) {
                static const char* digits = "0123456789abcdef";
                std::string out;
                for (size_t k = 0; k < 16; ++k) {
                    if (k == 4 || k == 6 || k == 8 || k == 10) out += '-';
                    out += digits[bytes[16 * row + k] >> 4]; out += digits[bytes[16 * row + k] & 15];
                }
                return out;
            };
            for (size_t j = 0; j < c.rows; ++j) {
                const auto& r = rows.at(at.at(text(c.crossing, j)));
                CHECK(text(c.scaffoldFiber, j) == r.scaffoldFiber && text(c.tracedFiber, j) == r.tracedFiber);
                CHECK(c.scaffoldVersion[j] == r.scaffoldVersion && c.scaffoldFamily[j] == r.scaffoldFamily && c.tracedFamily[j] == r.tracedFamily);
                CHECK(c.arcScaffold[j] == r.arcScaffold && c.arcTraced[j] == r.arcTraced);
                CHECK(c.pointScaffold[3 * j] == r.pointScaffold[0] && c.pointTraced[3 * j + 1] == r.pointTraced[1]);
                CHECK(c.sign[j] == r.sign && bool(c.hasTransport[j]) == r.hasTransport);
                CHECK(!r.hasTransport || c.transport[j] == r.transport);
                CHECK(bool(c.filtered[j]) == r.filtered && bool(c.parallel[j]) == r.parallel);
                CHECK(std::isnan(r.distance) ? std::isnan(c.distance[j]) : c.distance[j] == r.distance);
            }
        }
        std::cout << "field crossing store: ok" << std::endl;
    } catch (const std::exception& error) {
        std::cerr << error.what() << std::endl;
        fs::remove_all(root);
        return 1;
    }
    fs::remove_all(root);
    return 0;
}
