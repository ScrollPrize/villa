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

#include <algorithm>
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

// Who wrote the report files in a folder, judged by its report.json.
enum class ReportOwner {
    Own,      // a regular file (not a link) holding a JSON object whose "tool" is "vc_objrefine"
    Foreign,  // missing, not a regular file, too large, or readable and not ours
    Unknown,  // it could not be read, so nobody can tell
};

// Who wrote `dir`/report.json. A read that fails (no permission, an I/O
// error) is Unknown, never Foreign: callers must stop rather than treat a
// report they cannot read as someone else's and leave it stale.
inline ReportOwner reportOwner(const report_fs::path& dir)
{
    const report_fs::path json = dir / "report.json";
    std::error_code ec;
    const auto status = report_fs::symlink_status(json, ec);
    if (ec) {
        return ec == std::errc::no_such_file_or_directory ? ReportOwner::Foreign : ReportOwner::Unknown;
    }
    if (status.type() != report_fs::file_type::regular) {
        return ReportOwner::Foreign;
    }
    const auto size = report_fs::file_size(json, ec);
    if (ec) {
        return ReportOwner::Unknown;
    }
    if (size > kMaxReportJsonBytes) {
        return ReportOwner::Foreign;
    }
    std::ifstream in(json, std::ios::binary);
    if (!in) {
        return ReportOwner::Unknown;
    }
    std::string text(static_cast<std::size_t>(size), '\0');
    in.read(text.data(), static_cast<std::streamsize>(text.size()));
    if (in.bad() || static_cast<std::uintmax_t>(in.gcount()) != size) {
        return ReportOwner::Unknown;
    }
    const nlohmann::json parsed = nlohmann::json::parse(text, nullptr, /*allow_exceptions=*/false);
    if (!parsed.is_object()) {
        return ReportOwner::Foreign;
    }
    const auto tool = parsed.find("tool");
    const bool own = tool != parsed.end() && tool->is_string() && tool->get<std::string>() == "vc_objrefine";
    return own ? ReportOwner::Own : ReportOwner::Foreign;
}

// True when `dir` holds a report vc_objrefine wrote (reportOwner is Own).
inline bool holdsOwnReport(const report_fs::path& dir)
{
    return reportOwner(dir) == ReportOwner::Own;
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
    const ReportOwner owner = hasReport ? reportOwner(dir) : ReportOwner::Foreign;
    if (hasReport && owner == ReportOwner::Unknown) {
        return "cannot read " + (shown / "report.json").string() +
               " to tell whether vc_objrefine wrote it; nothing was changed";
    }
    if (hasReport && owner != ReportOwner::Own) {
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

// Deletes a moved-aside report folder `aside`: only its regular files named
// like a report, then the folder itself, never recursively, so a file that
// reached it some other way is kept. Empty on success; otherwise why, and
// where what is left now is.
inline std::string removeReportFolder(const report_fs::path& aside)
{
    std::string why;
    for (const char* name : kReportFileNames) {
        const report_fs::path file = aside / name;
        std::error_code ec;
        if (report_fs::symlink_status(file, ec).type() != report_fs::file_type::regular) {
            continue;
        }
        report_fs::remove(file, ec);
        if (ec && why.empty()) {
            why = ec.message();
        }
    }
    std::error_code ec;
    report_fs::remove(aside, ec);
    if (ec && why.empty()) {
        why = ec.message();
    }
    return why.empty() ? std::string() : aside.string() + " could not be deleted: " + why;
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
        if (std::string why = removeReportFolder(aside); !why.empty()) {
            return "the earlier report was replaced, but its old copy in " + why;
        }
    }
    return {};
}

// An earlier report moved out of the way of a refine; see retireReport.
struct RetiredReport {
    report_fs::path dir;                 // where the report was
    report_fs::path aside;               // hidden sibling of `dir` that now holds its files
    std::vector<report_fs::path> files;  // the report files moved out of `dir`
    bool onlyReport = false;             // `dir` held nothing but the report when it was retired
    bool wholeFolder = false;            // `dir` itself was moved to `aside` (see retireReport)
};

// A refine replaces the geometry an earlier report in `dir` describes, so
// that report must not survive the new surface; but it must survive a save
// that fails. retireReport moves the earlier report's files, one by one, to
// a hidden sibling of `dir`; restoreRetiredReport puts them back after a
// failed save, and dropRetiredReport deletes them after a successful one.
// Only a report vc_objrefine wrote (reportOwner is Own) is moved, and only
// the report files listed when it is retired: `dir` itself never moves, so
// anything else in it, including a file that arrives while the report is
// being moved, stays where it is and is never deleted. Nothing to retire (no
// folder, a link, or not our report) gives std::nullopt and touches
// nothing. A folder whose files cannot be moved one by one (it is
// read-only) and that held only the report moves whole instead, and only if
// it still holds nothing else once moved; otherwise it is moved back. Throws, with everything put back, when a move fails, and,
// touching nothing, when `dir` or its report.json cannot be read: a report
// that may be ours must not be left to describe a surface it no longer
// matches.
inline std::optional<RetiredReport> retireReport(const report_fs::path& dir,
                                                 const RenameFn& rename = plainRename)
{
    std::error_code ec;
    const auto status = report_fs::symlink_status(dir, ec);
    if (ec) {
        if (ec == std::errc::no_such_file_or_directory) {
            return std::nullopt;
        }
        throw std::runtime_error("cannot read " + dir.string() + ": " + ec.message());
    }
    if (!report_fs::is_directory(status)) {
        return std::nullopt;
    }
    switch (reportOwner(dir)) {
    case ReportOwner::Own:
        break;
    case ReportOwner::Foreign:
        return std::nullopt;
    case ReportOwner::Unknown:
        throw std::runtime_error("cannot read " + (dir / "report.json").string() +
                                 " to tell whether it is an earlier vc_objrefine report");
    }
    RetiredReport retired;
    retired.dir = dir;
    retired.onlyReport = true;
    std::vector<report_fs::path> reportFiles;
    report_fs::directory_iterator it(dir, ec);
    for (; !ec && it != report_fs::directory_iterator(); it.increment(ec)) {
        std::error_code typeEc;
        const bool regular = it->symlink_status(typeEc).type() == report_fs::file_type::regular;
        if (!typeEc && regular && isReportFileName(it->path().filename())) {
            reportFiles.push_back(it->path().filename());
        } else {
            retired.onlyReport = false;
        }
    }
    if (ec) {
        throw std::runtime_error("cannot read " + dir.string() + ": " + ec.message());
    }

    retired.aside = freeSibling(dir, "stale");
    if (!report_fs::create_directory(retired.aside)) {
        throw std::runtime_error("cannot create " + retired.aside.string());
    }
    for (const auto& name : reportFiles) {
        try {
            rename(dir / name, retired.aside / name);
        } catch (const std::exception& e) {
            if (retired.files.empty() && retired.onlyReport) {
                // Read-only: try the folder whole. Nothing can be added to
                // a folder its owner cannot write, but check anyway.
                std::error_code rmEc;
                report_fs::remove(retired.aside, rmEc);
                try {
                    rename(dir, retired.aside);
                } catch (const std::exception& whole) {
                    throw std::runtime_error("cannot move " + (dir / name).string() + " aside: " + e.what() +
                                             "; nor the folder whole: " + whole.what());
                }
                std::vector<report_fs::path> now;
                std::error_code listEc;
                for (report_fs::directory_iterator moved(retired.aside, listEc);
                     !listEc && moved != report_fs::directory_iterator(); moved.increment(listEc)) {
                    now.push_back(moved->path().filename());
                }
                std::sort(now.begin(), now.end());
                std::vector<report_fs::path> expected = reportFiles;
                std::sort(expected.begin(), expected.end());
                if (listEc || now != expected) {
                    std::string where;
                    try {
                        rename(retired.aside, dir);
                    } catch (const std::exception& back) {
                        where = "; it is in " + retired.aside.string() + " (" + back.what() + ")";
                    }
                    throw std::runtime_error(dir.string() + " changed while its earlier report was moved"
                                             " aside, so it was left as it was" + where);
                }
                retired.wholeFolder = true;
                retired.files = reportFiles;
                return retired;
            }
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

// Puts a retired report back where it was, making its folder again if it
// was removed meanwhile. Empty on success; otherwise where it is now.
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
    if (!retired.files.empty()) {
        std::error_code ec;
        report_fs::create_directory(retired.dir, ec);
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

// Deletes a retired report: only the files retireReport moved, then its
// hidden folder, never recursively. A report folder that held nothing else
// is removed too, but only while it is still empty. Empty on success;
// otherwise a warning.
inline std::string dropRetiredReport(const RetiredReport& retired)
{
    std::string why;
    for (const auto& name : retired.files) {
        std::error_code ec;
        report_fs::remove(retired.aside / name, ec);
        if (ec && why.empty()) {
            why = ec.message();
        }
    }
    std::error_code ec;
    report_fs::remove(retired.aside, ec);
    if (ec && why.empty()) {
        why = ec.message();
    }
    if (!why.empty()) {
        return "the earlier offset report no longer matches the surface; it was moved out of the way to " +
               retired.aside.string() + " but could not be deleted: " + why;
    }
    if (retired.onlyReport && !retired.wholeFolder) {
        // Fails, harmlessly, when the folder is not empty (a new report or
        // a file that arrived meanwhile).
        std::error_code rmEc;
        report_fs::remove(retired.dir, rmEc);
    }
    return {};
}

}  // namespace vc_objrefine
