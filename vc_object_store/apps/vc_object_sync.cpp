// Bring a source store's fibres or point collections, with their relationships,
// into a destination store under the same UUIDs (docs/sync.md).
#include "vc_object_store/objects/ObjectSync.hpp"

#include <charconv>
#include <iostream>
#include <string>

namespace {
int usage()
{
    std::cerr << "usage: vc_object_sync SOURCE.vcobj DEST.vcobj --kind fiber|point_collection [--kind ...]\n"
                 "                      --author NAME [--source-tag TAG] [--add-tag TAG ...] [--batch N] [--dry-run]\n"
                 "                      [--keep-added-control-points]\n"
                 "Makes the destination's copies of the source's objects equal to the source's: absent ones are\n"
                 "created, changed ones become new versions, ones the source retired or deleted are retired.\n"
                 "Objects whose change would lose destination data are refused and listed. Exit 1 when anything\n"
                 "was refused or failed. Both stores are local files that reference no other store.\n";
    return 2;
}
}

int main(int argc, char** argv)
{
    try {
        std::vector<std::string> positional;
        std::string author;
        vc::objects::ObjectSyncOptions options;
        for (int i = 1; i < argc; ++i) {
            const std::string flag = argv[i];
            if (flag == "--help" || flag == "-h") return usage();
            if (flag == "--dry-run") { options.dryRun = true; continue; }
            if (flag == "--keep-added-control-points") { options.keepAddedControlPoints = true; continue; }
            if (!flag.starts_with("--")) { positional.push_back(flag); continue; }
            if (i + 1 >= argc) throw std::invalid_argument(flag + " needs a value");
            const std::string value = argv[++i];
            if (value.starts_with("--")) throw std::invalid_argument(flag + " needs a value, not " + value);
            if (flag == "--kind") options.kinds.push_back(value);
            else if (flag == "--author") author = value;
            else if (flag == "--source-tag") options.sourceTag = value;
            else if (flag == "--add-tag") options.addTags.push_back(value);
            else if (flag == "--batch") {
                std::size_t batch = 0;
                const auto end = value.data() + value.size();
                const auto [next, error] = std::from_chars(value.data(), end, batch);
                if (error != std::errc{} || next != end || batch == 0)
                    throw std::invalid_argument("--batch must be a positive whole number");
                options.batch = batch;
            } else throw std::invalid_argument("unknown option: " + flag);
        }
        if (positional.size() != 2 || options.kinds.empty() || author.empty()) return usage();
        const auto report = vc::objects::syncObjects(positional[0], positional[1], author, options);
        std::cout << (options.dryRun ? "planned" : "synced") << " from " << report.sourceStore << " into "
                  << report.destinationStore << '\n';
        for (const auto& [key, count] : report.counts) std::cout << "  " << key << ": " << count << '\n';
        // Every refusal and failure; skips (which the next run may resolve) up to a limit.
        constexpr int kSkipsListed = 50;
        int skips = 0;
        for (const auto& entry : report.entries) {
            const bool skip = entry.action == "skipped";
            if (!skip && entry.action != "refused" && entry.action != "failed") continue;
            if (skip && ++skips > kSkipsListed) continue;
            std::cout << entry.action << ' ' << entry.kind << ' ' << entry.uuid << ": " << entry.detail << '\n';
        }
        if (skips > kSkipsListed) std::cout << "(" << skips - kSkipsListed << " more skipped)\n";
        return report.clean() ? 0 : 1;
    } catch (const std::exception& error) {
        std::cerr << "vc_object_sync: " << error.what() << '\n';
        return 1;
    }
}
