// How vc_objrefine puts its offset report folder in place, and how a refine
// retires an earlier report. Header-only so the tool and
// core/test/test_objrefine_report_publish.cpp run the same code; see
// ObjAlphaCompRefinement.cpp for the callers.
//
// The rules: a report folder holds only offset.tif, opacity.tif and
// report.json as regular files, and its report.json says vc_objrefine wrote
// it ("tool": "vc_objrefine"); files named like a report that vc_objrefine
// did not write are someone else's and are never replaced or deleted, with
// or without overwrite. Anything else in a report folder, or beside it, is
// never deleted. An earlier report is replaced only with overwrite, checked
// when the new report is published (not only when the run starts), and it
// stays whole at its path until the new one is complete, so a failed
// replacement leaves the old report, never a mix. Missing parent folders of
// the report folder are created.
#pragma once

#include <nlohmann/json.hpp>

#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <functional>
#include <optional>
#include <random>
#include <stdexcept>
#include <string>
#include <system_error>
#include <vector>

namespace vc_objrefine {

namespace report_fs = std::filesystem;

inline const char* const kReportFileNames[] = {"offset.tif", "opacity.tif", "report.json"};

inline bool isReportFileName(const report_fs::path& name)
{
    return name == "offset.tif" || name == "opacity.tif" || name == "report.json";
}

// Largest report.json read when checking who wrote it; a real one is a few KiB.
inline constexpr std::uintmax_t kMaxReportJsonBytes = 1024 * 1024;

// True when `dir`/report.json is a regular file (not a link) holding a JSON
// object whose "tool" is "vc_objrefine": a report this tool wrote.
inline bool holdsOwnReport(const report_fs::path& dir)
{
    const report_fs::path json = dir / "report.json";
    std::error_code ec;
    if (report_fs::symlink_status(json, ec).type() != report_fs::file_type::regular || ec) {
        return false;
    }
    const auto size = report_fs::file_size(json, ec);
    if (ec || size > kMaxReportJsonBytes) {
        return false;
    }
    std::ifstream in(json, std::ios::binary);
    if (!in) {
        return false;
    }
    const nlohmann::json parsed = nlohmann::json::parse(in, nullptr, /*allow_exceptions=*/false);
    if (!parsed.is_object()) {
        return false;
    }
    const auto tool = parsed.find("tool");
    return tool != parsed.end() && tool->is_string() && tool->get<std::string>() == "vc_objrefine";
}

// Why `dir` may not receive a report, or empty when it may: it must be
// missing, or a real folder (not a link) holding only report files as
// regular files; holding any of them, they must be a report vc_objrefine
// wrote (holdsOwnReport), and replacing it needs overwrite. `shown` names
// the folder in the message.
inline std::string reportFolderRefusal(const report_fs::path& dir, bool overwrite,
                                       const report_fs::path& shown)
{
    std::error_code ec;
    const auto status = report_fs::symlink_status(dir, ec);
    if (ec && ec != std::errc::no_such_file_or_directory) {
        return "cannot read " + shown.string() + ": " + ec.message();
    }
    if (!report_fs::exists(status)) {
        return {};
    }
    if (report_fs::is_symlink(status)) {
        return shown.string() + " is a link; write the report to a new or empty folder";
    }
    if (!report_fs::is_directory(status)) {
        return shown.string() + " exists and is not a folder";
    }
    bool hasReport = false;
    report_fs::directory_iterator it(dir, ec);
    for (; !ec && it != report_fs::directory_iterator(); it.increment(ec)) {
        const report_fs::path name = it->path().filename();
        std::error_code typeEc;
        const bool regular = it->symlink_status(typeEc).type() == report_fs::file_type::regular;
        if (typeEc || !regular || !isReportFileName(name)) {
            return shown.string() + " holds " + name.string() +
                   "; write the report to a new or empty folder, not into a segment";
        }
        hasReport = true;
    }
    if (ec) {
        return "cannot read " + shown.string() + ": " + ec.message();
    }
    if (hasReport && !holdsOwnReport(dir)) {
        return shown.string() + " holds files named like a report that vc_objrefine did not write"
               " (its report.json is missing or does not say \"tool\": \"vc_objrefine\"); they were kept;"
               " write the report to a new or empty folder";
    }
    if (hasReport && !overwrite) {
        return shown.string() + " already holds a report and overwrite is false";
    }
    return {};
}

inline bool pathExists(const report_fs::path& p)
{
    std::error_code ec;
    return report_fs::exists(report_fs::symlink_status(p, ec));
}

// A free hidden name beside `path`: ".<name>.<tag>-<random>". Nothing is
// created, so the caller claims it (create_directory or rename).
inline report_fs::path freeSibling(const report_fs::path& path, const std::string& tag)
{
    static thread_local std::mt19937_64 rng{std::random_device{}()};
    const report_fs::path parent = path.parent_path();
    const std::string base = "." + path.filename().string() + "." + tag + "-";
    for (int attempt = 0; attempt < 100; ++attempt) {
        char suffix[17];
        std::snprintf(suffix, sizeof suffix, "%016llx", static_cast<unsigned long long>(rng()));
        report_fs::path candidate = parent / (base + suffix);
        if (!pathExists(candidate)) {
            return candidate;
        }
    }
    throw std::runtime_error("cannot find a free name beside " + path.string());
}

// Creates the missing parent folders of `dir`, so a report can go to a fresh
// path such as reports/my_segment. Empty when they exist or were made;
// otherwise why not, before anything is measured.
inline std::string makeReportParents(const report_fs::path& dir)
{
    const report_fs::path parent = dir.parent_path();
    if (parent.empty()) {
        return {};
    }
    std::error_code ec;
    report_fs::create_directories(parent, ec);
    if (ec || !report_fs::is_directory(parent, ec)) {
        return "cannot create the folder " + parent.string() + " that holds " + dir.filename().string() +
               (ec ? ": " + ec.message() : std::string(": a file is in the way"));
    }
    return {};
}

using RenameFn = std::function<void(const report_fs::path&, const report_fs::path&)>;

inline void plainRename(const report_fs::path& from, const report_fs::path& to)
{
    report_fs::rename(from, to);
}

// Writes a report into `dir` through `write`, which fills the staging folder
// it is given. The staging folder has a fresh name beside `dir`, so no other
// file is ever removed or overwritten. The folder at `dir`, if any, is moved
// aside whole, checked (reportFolderRefusal), and either deleted once the new
// report is in place or moved back if anything fails. Throws on failure with
// the earlier state at `dir`; returns a warning (empty when none) when the
// new report is in place but the moved-aside old one could not be deleted.
// `rename` lets tests make a step fail. With `keptAt`, a report that was
// written but cannot be published is kept in its staging folder, whose path
// is stored there and named in the error, instead of being deleted (a refine
// that already saved its surface keeps its measurement that way).
inline std::string publishReport(const report_fs::path& dir, bool overwrite,
                                 const std::function<void(const report_fs::path&)>& write,
                                 const RenameFn& rename = plainRename,
                                 report_fs::path* keptAt = nullptr)
{
    // Refuse early without touching anything; checked again on what is
    // actually there when the report is published.
    if (std::string why = reportFolderRefusal(dir, overwrite, dir); !why.empty()) {
        throw std::runtime_error(why);
    }
    if (std::string why = makeReportParents(dir); !why.empty()) {
        throw std::runtime_error(why);
    }

    report_fs::path staged;
    for (int attempt = 0; staged.empty(); ++attempt) {
        const report_fs::path candidate = freeSibling(dir, "new");
        if (report_fs::create_directory(candidate)) {
            staged = candidate;
        } else if (attempt >= 10) {
            throw std::runtime_error("cannot create a staging folder beside " + dir.string());
        }
    }
    bool written = false;
    std::string keptNote;
    const auto dropStaged = [&] {
        if (written && keptAt) {
            *keptAt = staged;
            keptNote = "; the new report was kept in " + staged.string();
            return;
        }
        std::error_code ec;
        report_fs::remove_all(staged, ec);
    };
    try {
        write(staged);
    } catch (...) {
        dropStaged();
        throw;
    }
    written = true;

    report_fs::path aside;
    if (pathExists(dir)) {
        aside = freeSibling(dir, "old");
        try {
            rename(dir, aside);
        } catch (const std::exception& e) {
            dropStaged();
            throw std::runtime_error("cannot move the earlier report in " + dir.string() +
                                     " aside, so it was kept: " + e.what() + keptNote);
        }
    }
    const auto putBack = [&]() -> std::string {
        if (aside.empty()) {
            return {};
        }
        try {
            rename(aside, dir);
            return {};
        } catch (const std::exception& e) {
            return "; the earlier report could not be moved back and is in " + aside.string() +
                   " (" + e.what() + ")";
        }
    };
    if (!aside.empty()) {
        // Whatever arrived since the run started (another file, a report
        // with overwrite false) is refused here, and put back untouched.
        if (std::string why = reportFolderRefusal(aside, overwrite, dir); !why.empty()) {
            const std::string where = putBack();
            dropStaged();
            throw std::runtime_error(why + where + keptNote);
        }
    }
    try {
        rename(staged, dir);
    } catch (const std::exception& e) {
        const std::string where = putBack();
        dropStaged();
        throw std::runtime_error("cannot move the new report into " + dir.string() + ": " + e.what() +
                                 (aside.empty() || !where.empty() ? where : "; the earlier report was kept") +
                                 keptNote);
    }
    if (!aside.empty()) {
        std::error_code ec;
        report_fs::remove_all(aside, ec);
        if (ec) {
            return "the earlier report was replaced, but its old copy in " + aside.string() +
                   " could not be deleted: " + ec.message();
        }
    }
    return {};
}

// An earlier report moved out of the way of a refine; see retireReport.
struct RetiredReport {
    report_fs::path dir;    // where the report was
    report_fs::path aside;  // hidden sibling of `dir` that now holds it
    bool wholeFolder = false;           // `dir` itself was moved (it held only the report)
    std::vector<report_fs::path> files;  // otherwise, the report files moved out of `dir`
};

// A refine replaces the geometry an earlier report in `dir` describes, so
// that report must not survive the new surface; but it must survive a save
// that fails. retireReport moves the earlier report to a hidden sibling of
// `dir`; restoreRetiredReport puts it back after a failed save, and
// dropRetiredReport deletes it after a successful one. Only a report
// vc_objrefine wrote (holdsOwnReport) is moved, and only its three files:
// anything else in `dir` (an analyst's note, say) stays where it is, and a
// `dir` that holds only the report moves whole. Nothing to retire (no
// folder, a link, or not our report) gives std::nullopt and touches nothing.
// Throws, with everything put back, when a move fails.
inline std::optional<RetiredReport> retireReport(const report_fs::path& dir,
                                                 const RenameFn& rename = plainRename)
{
    std::error_code ec;
    const auto status = report_fs::symlink_status(dir, ec);
    if (ec || !report_fs::is_directory(status) || !holdsOwnReport(dir)) {
        return std::nullopt;
    }
    RetiredReport retired;
    retired.dir = dir;
    std::vector<report_fs::path> reportFiles;
    bool onlyReport = true;
    report_fs::directory_iterator it(dir, ec);
    for (; !ec && it != report_fs::directory_iterator(); it.increment(ec)) {
        std::error_code typeEc;
        const bool regular = it->symlink_status(typeEc).type() == report_fs::file_type::regular;
        if (!typeEc && regular && isReportFileName(it->path().filename())) {
            reportFiles.push_back(it->path().filename());
        } else {
            onlyReport = false;
        }
    }
    if (ec) {
        throw std::runtime_error("cannot read " + dir.string() + ": " + ec.message());
    }

    retired.aside = freeSibling(dir, "stale");
    if (onlyReport) {
        rename(dir, retired.aside);
        retired.wholeFolder = true;
        return retired;
    }
    if (!report_fs::create_directory(retired.aside)) {
        throw std::runtime_error("cannot create " + retired.aside.string());
    }
    for (const auto& name : reportFiles) {
        try {
            rename(dir / name, retired.aside / name);
        } catch (const std::exception& e) {
            std::string notes;
            for (const auto& moved : retired.files) {
                try {
                    rename(retired.aside / moved, dir / moved);
                } catch (const std::exception& back) {
                    notes += "; " + moved.string() + " stays in " + retired.aside.string() + " (" + back.what() + ")";
                }
            }
            if (notes.empty()) {
                std::error_code rmEc;
                report_fs::remove(retired.aside, rmEc);
            }
            throw std::runtime_error("cannot move " + (dir / name).string() + " aside: " + e.what() + notes);
        }
        retired.files.push_back(name);
    }
    return retired;
}

// Puts a retired report back where it was. Empty on success; otherwise
// where it is now.
inline std::string restoreRetiredReport(const RetiredReport& retired,
                                        const RenameFn& rename = plainRename)
{
    std::string notes;
    if (retired.wholeFolder) {
        try {
            rename(retired.aside, retired.dir);
        } catch (const std::exception& e) {
            notes = "the earlier offset report could not be put back and is in " + retired.aside.string() +
                    " (" + e.what() + ")";
        }
        return notes;
    }
    for (const auto& name : retired.files) {
        try {
            rename(retired.aside / name, retired.dir / name);
        } catch (const std::exception& e) {
            notes += (notes.empty() ? "" : "; ") + std::string("the earlier ") + name.string() +
                     " could not be put back and is in " + retired.aside.string() + " (" + e.what() + ")";
        }
    }
    if (notes.empty()) {
        std::error_code ec;
        report_fs::remove(retired.aside, ec);
    }
    return notes;
}

// Deletes a retired report. Empty on success; otherwise a warning.
inline std::string dropRetiredReport(const RetiredReport& retired)
{
    std::error_code ec;
    report_fs::remove_all(retired.aside, ec);
    if (ec) {
        return "the earlier offset report no longer matches the surface; it was moved out of the way to " +
               retired.aside.string() + " but could not be deleted: " + ec.message();
    }
    return {};
}

}  // namespace vc_objrefine
