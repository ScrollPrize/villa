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
#include <vc_reader/publication.hpp>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <functional>
#include <memory>
#include <optional>
#include <random>
#include <stdexcept>
#include <string>
#include <system_error>
#include <vector>

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#else
#include <cerrno>
#include <cstring>
#include <fcntl.h>
#include <sys/file.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace vc_objrefine {

namespace report_fs = std::filesystem;

inline const char* const kReportFileNames[] = {"offset.tif", "opacity.tif", "report.json"};

// Orders report file names so report.json comes last: while any report file
// is still in a folder, its report.json is too, and the folder reads as
// ours. Used by every step that moves or removes a report file by file.
inline void sortReportJsonLast(std::vector<report_fs::path>& names)
{
    std::stable_sort(names.begin(), names.end(), [](const report_fs::path& a, const report_fs::path& b) {
        return (a.filename() == "report.json") < (b.filename() == "report.json");
    });
}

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
    std::vector<report_fs::path> names;
    for (const char* name : kReportFileNames) {
        names.emplace_back(name);
    }
    sortReportJsonLast(names);
    for (const auto& name : names) {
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

// Moves `from` to `to`, which must be free: a file or folder that is already
// at `to` (one that arrived meanwhile) is never replaced, and the move throws
// instead (vcr::files::publishPath without overwrite).
inline void plainRename(const report_fs::path& from, const report_fs::path& to)
{
    vcr::files::publishPath(from, to, /*overwrite=*/false);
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

#if !defined(_WIN32)
    // Where the system can swap two folders in one step, the earlier folder
    // never leaves `dir`: a run stopped at any point leaves either it or the
    // new report there, whole. Tests that make a rename fail take the
    // two-step path below instead.
    using PlainRenameFn = void (*)(const report_fs::path&, const report_fs::path&);
    const PlainRenameFn* plain = rename.target<PlainRenameFn>();
    if (plain && *plain == &plainRename && pathExists(dir)) {
        if (std::string why = reportFolderRefusal(dir, overwrite, dir); !why.empty()) {
            dropStaged();
            throw std::runtime_error(why + keptNote);
        }
        bool swapped = false;
        try {
            vcr::files::publishPath(staged, dir, /*overwrite=*/true);
            swapped = true;
        } catch (const std::exception&) {
            // Not supported here (some file systems): use the two steps.
        }
        if (swapped) {
            // `staged` now holds the earlier folder. Anything that arrived in
            // it just before the swap is refused, and the swap undone.
            if (std::string why = reportFolderRefusal(staged, overwrite, dir); !why.empty()) {
                try {
                    vcr::files::publishPath(staged, dir, /*overwrite=*/true);
                } catch (const std::exception& e) {
                    throw std::runtime_error(why + "; the new report is in " + dir.string() +
                                             " and the earlier folder in " + staged.string() +
                                             " (it could not be swapped back: " + e.what() + ")");
                }
                dropStaged();
                throw std::runtime_error(why + keptNote);
            }
            // Name the earlier copy as such before deleting it, so a copy
            // that cannot be deleted is not mistaken for a new report.
            report_fs::path old = staged;
            const report_fs::path oldName = freeSibling(dir, "old");
            std::error_code renameEc;
            report_fs::rename(staged, oldName, renameEc);
            if (!renameEc) {
                old = oldName;
            }
            if (std::string why = removeReportFolder(old); !why.empty()) {
                return "the earlier report was replaced, but its old copy in " + why;
            }
            return {};
        }
    }
#endif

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

// Inspect the directory entry itself before acting on the files below it. A
// replacement link can point to another perfectly valid vc_objrefine report.
inline bool reportDirectoryExists(const report_fs::path& dir)
{
    const auto status = report_fs::symlink_status(dir);
    if (!report_fs::exists(status)) {
        return false;
    }
    if (!report_fs::is_directory(status)) {
        throw std::runtime_error(dir.string() + " is not a report directory (or is a link); it was kept");
    }
    return true;
}

// Removes, in place, the report files vc_objrefine wrote in `dir` (report.json
// last, so a removal stopped partway can be finished), then `dir` if that
// leaves it empty. Nothing else in `dir` is touched, and nothing happens when
// the report there is not ours. Empty on success; otherwise a warning.
inline std::string removeOwnReport(const report_fs::path& dir)
{
    if (!reportDirectoryExists(dir)) {
        return {};
    }
    switch (reportOwner(dir)) {
    case ReportOwner::Own:
        break;
    case ReportOwner::Foreign:
        return {};
    case ReportOwner::Unknown:
        throw std::runtime_error("cannot read " + (dir / "report.json").string() +
                                 " to tell whether it is a vc_objrefine report");
    }
    std::vector<report_fs::path> names;
    for (const char* name : kReportFileNames) {
        names.emplace_back(name);
    }
    sortReportJsonLast(names);
    for (const auto& name : names) {
        std::error_code ec;
        if (report_fs::symlink_status(dir / name, ec).type() != report_fs::file_type::regular) {
            continue;
        }
        report_fs::remove(dir / name, ec);
        if (ec) {
            throw std::runtime_error("cannot remove " + (dir / name).string() + ": " + ec.message());
        }
    }
    std::error_code ec;
    report_fs::remove(dir, ec);  // fails, harmlessly, when something else is there
    return {};
}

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
// With `aside`, the hidden sibling is that path (it must be free), so a
// caller can record it before anything moves (see RefineJournal).
inline std::optional<RetiredReport> retireReport(const report_fs::path& dir,
                                                 const RenameFn& rename = plainRename,
                                                 const report_fs::path* aside = nullptr)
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
    // report.json moves last, so a retire stopped partway still leaves a
    // folder that reads as ours (reportOwner) and can be finished.
    sortReportJsonLast(reportFiles);

    retired.aside = aside ? *aside : freeSibling(dir, "stale");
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
// was removed meanwhile. Nothing that is now at a report file's path (a
// hand-written report.json that arrived meanwhile) is replaced: if any name
// is taken, or a move fails, the earlier report stays together in its hidden
// folder, which the message names. Empty on success; otherwise where the
// earlier report is now and why.
inline std::string restoreRetiredReport(const RetiredReport& retired,
                                        const RenameFn& rename = plainRename)
{
    const auto keptTogether = [&](const std::string& why) {
        return "the earlier offset report could not be put back in " + retired.dir.string() + " (" + why +
               "), so it was kept together in " + retired.aside.string() +
               "; nothing at " + retired.dir.string() + " was replaced";
    };
    bool destinationExists;
    try {
        destinationExists = reportDirectoryExists(retired.dir);
        if (!reportDirectoryExists(retired.aside)) {
            return keptTogether(retired.aside.string() + " is missing");
        }
    } catch (const std::exception& e) {
        return keptTogether(e.what());
    }
    if (retired.wholeFolder) {
        if (destinationExists) {
            return keptTogether(retired.dir.string() + " exists again");
        }
        try {
            rename(retired.aside, retired.dir);
        } catch (const std::exception& e) {
            return keptTogether(e.what());
        }
        return {};
    }
    for (const auto& name : retired.files) {
        if (pathExists(retired.dir / name)) {
            return keptTogether((retired.dir / name).string() + " arrived meanwhile");
        }
    }
    if (!retired.files.empty()) {
        std::error_code ec;
        report_fs::create_directory(retired.dir, ec);
    }
    std::vector<report_fs::path> order = retired.files;
    sortReportJsonLast(order);
    std::vector<report_fs::path> restored;
    for (const auto& name : order) {
        try {
            rename(retired.aside / name, retired.dir / name);
        } catch (const std::exception& e) {
            // Keep the report whole: take back what was already restored.
            std::string stuck;
            for (const auto& back : restored) {
                try {
                    rename(retired.dir / back, retired.aside / back);
                } catch (const std::exception& again) {
                    stuck += "; " + back.string() + " is back in " + retired.dir.string() + " (" + again.what() + ")";
                }
            }
            return keptTogether(e.what()) + stuck;
        }
        restored.push_back(name);
    }
    std::error_code ec;
    report_fs::remove(retired.aside, ec);
    return {};
}

// Deletes a retired report: only the files retireReport moved, then its
// hidden folder, never recursively. A report folder that held nothing else
// is removed too, but only while it is still empty. Empty on success;
// otherwise a warning.
inline std::string dropRetiredReport(const RetiredReport& retired)
{
    std::string why;
    std::vector<report_fs::path> order = retired.files;
    sortReportJsonLast(order);
    for (const auto& name : order) {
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

// One run at a time per output: an exclusive lock on a hidden file beside
// the path a run changes, ".<name>.vc_objrefine.lock". A second run that
// would change the same surface or report folder is refused while the first
// holds it, so two overlapping runs cannot pair one run's surface with the
// other's report. The lock is released, and its file removed, when the
// holder exits, also when it is killed (the system drops the lock; a file
// left behind by a killed run is locked again by the next one).
inline report_fs::path lockPathFor(const report_fs::path& target)
{
    return target.parent_path() / ("." + target.filename().string() + ".vc_objrefine.lock");
}

class RunLock {
public:
    // Locks `lockFile`, or returns nullptr with `why` set: another run holds
    // it, or it cannot be created.
    static std::unique_ptr<RunLock> acquire(const report_fs::path& lockFile, std::string& why)
    {
#if defined(_WIN32)
        // No sharing: a second open fails while the first is held, and the
        // file is deleted when the last handle closes.
        HANDLE h = ::CreateFileW(lockFile.c_str(), GENERIC_READ | GENERIC_WRITE, 0, nullptr, OPEN_ALWAYS,
                                 FILE_ATTRIBUTE_HIDDEN | FILE_FLAG_DELETE_ON_CLOSE, nullptr);
        if (h == INVALID_HANDLE_VALUE) {
            const DWORD err = ::GetLastError();
            why = err == ERROR_SHARING_VIOLATION
                      ? heldMessage(lockFile)
                      : "cannot create the lock file " + lockFile.string() + ": " +
                            std::system_category().message(static_cast<int>(err));
            return nullptr;
        }
        return std::unique_ptr<RunLock>(new RunLock(lockFile, h));
#else
        for (int attempt = 0; attempt < 10; ++attempt) {
            const int fd = ::open(lockFile.c_str(), O_RDWR | O_CREAT | O_CLOEXEC, 0644);
            if (fd < 0) {
                why = "cannot create the lock file " + lockFile.string() + ": " + std::strerror(errno);
                return nullptr;
            }
            if (::flock(fd, LOCK_EX | LOCK_NB) != 0) {
                const int err = errno;
                ::close(fd);
                why = err == EWOULDBLOCK ? heldMessage(lockFile)
                                         : "cannot lock " + lockFile.string() + ": " + std::strerror(err);
                return nullptr;
            }
            // The holder before us may have removed the file after we opened
            // it; then our lock is on a file nobody else will find. Retry.
            struct stat held{}, named{};
            if (::fstat(fd, &held) == 0 && ::stat(lockFile.c_str(), &named) == 0 &&
                held.st_dev == named.st_dev && held.st_ino == named.st_ino) {
                return std::unique_ptr<RunLock>(new RunLock(lockFile, fd));
            }
            ::close(fd);
        }
        why = "cannot lock " + lockFile.string() + ": it keeps being replaced";
        return nullptr;
#endif
    }

    ~RunLock()
    {
#if defined(_WIN32)
        ::CloseHandle(handle_);
#else
        // Remove while still holding it, so no one locks the old file.
        ::unlink(path_.c_str());
        ::close(fd_);
#endif
    }
    RunLock(const RunLock&) = delete;
    RunLock& operator=(const RunLock&) = delete;

private:
    static std::string heldMessage(const report_fs::path& lockFile)
    {
        return "another vc_objrefine run is changing this output (it holds " + lockFile.string() +
               "); try again when it has finished";
    }
#if defined(_WIN32)
    RunLock(report_fs::path path, HANDLE h) : path_(std::move(path)), handle_(h) {}
    report_fs::path path_;
    HANDLE handle_;
#else
    RunLock(report_fs::path path, int fd) : path_(std::move(path)), fd_(fd) {}
    report_fs::path path_;
    int fd_;
#endif
};

// The coordinate files that identify a surface's geometry.
inline const char* const kSurfaceFileNames[] = {"x.tif", "y.tif", "z.tif"};

// Whether `dir` holds a surface a save would replace: any coordinate file or
// meta.json. An existing folder without them (one made ready for the output)
// is written like a new one.
inline bool holdsSurface(const report_fs::path& dir)
{
    for (const char* name : kSurfaceFileNames) {
        if (pathExists(dir / name)) {
            return true;
        }
    }
    return pathExists(dir / "meta.json");
}

// The meta.json key a refine that replaces a surface sets to an id of its
// own, so the next run can tell whether that save committed even when the
// new coordinates are byte-identical to the old ones. The surface writer
// publishes meta.json last and its recovery rolls a save back whole, so the
// id is there exactly when the new surface is.
inline constexpr const char* kSaveIdKey = "vc_objrefine_save";

// A new random save id (128 bits, hex).
inline std::string newSaveId()
{
    static thread_local std::mt19937_64 rng{std::random_device{}()};
    char out[33];
    std::snprintf(out, sizeof out, "%016llx%016llx", static_cast<unsigned long long>(rng()),
                  static_cast<unsigned long long>(rng()));
    return out;
}

// The save id in the surface's meta.json: empty when there is no meta.json
// or no id, std::nullopt when meta.json cannot be read or parsed.
inline std::optional<std::string> surfaceSaveId(const report_fs::path& dir)
{
    const report_fs::path meta = dir / "meta.json";
    if (!pathExists(meta)) {
        return std::string();
    }
    std::ifstream in(meta, std::ios::binary);
    if (!in) {
        return std::nullopt;
    }
    const nlohmann::json parsed = nlohmann::json::parse(in, nullptr, /*allow_exceptions=*/false);
    if (!parsed.is_object()) {
        return std::nullopt;
    }
    const auto it = parsed.find(kSaveIdKey);
    if (it == parsed.end() || !it->is_string()) {
        return std::string();
    }
    return it->get<std::string>();
}

// What a refine that replaces an existing surface is doing, kept in a hidden
// file beside the surface, ".<name>.vc_objrefine-journal.json", from before
// the earlier report moves until the run ends. A run that is killed leaves
// it, and the next vc_objrefine run on that surface reads it
// (recoverInterruptedRefine) and pairs the surface with its report again.
struct RefineJournal {
    report_fs::path surface;      // the segment being replaced
    report_fs::path reportDir;    // its alphacomp_offset folder
    report_fs::path aside;        // where the earlier report moves (may never exist)
    std::string saveId;           // the kSaveIdKey this run's save writes to meta.json
    bool retired = false;         // the earlier report has moved: a report of ours in reportDir is the new one
};

inline report_fs::path journalPathFor(const report_fs::path& surface)
{
    return surface.parent_path() / ("." + surface.filename().string() + ".vc_objrefine-journal.json");
}

// Writes the journal whole (a temporary file renamed over it). Throws.
inline void writeJournal(const RefineJournal& j)
{
    nlohmann::json out = nlohmann::json::object();
    out["tool"] = "vc_objrefine";
    out["surface"] = j.surface.string();
    out["report_dir"] = j.reportDir.string();
    out["earlier_report_aside"] = j.aside.string();
    out["save_id"] = j.saveId;
    out["earlier_report_moved"] = j.retired;
    const report_fs::path path = journalPathFor(j.surface);
    const report_fs::path tmp = freeSibling(path, "tmp");
    {
        std::ofstream f(tmp, std::ios::binary);
        f << out.dump(2) << "\n";
        f.flush();
        if (!f) {
            std::error_code ec;
            report_fs::remove(tmp, ec);
            throw std::runtime_error("cannot write " + tmp.string());
        }
    }
    try {
        vcr::files::replaceFile(tmp, path);
    } catch (...) {
        std::error_code ec;
        report_fs::remove(tmp, ec);
        throw;
    }
}

inline void removeJournal(const report_fs::path& surface)
{
    std::error_code ec;
    report_fs::remove(journalPathFor(surface), ec);
}

// Finishes a refine of `surface` that was killed while it replaced the
// surface, so the surface and its report come from the same run again:
// the surface writer's own recovery runs first; if the surface is still the
// earlier one, the new report (if it was published) is removed and the
// earlier report put back; if the new surface was saved, the earlier report
// is deleted. Anything at the report's paths that vc_objrefine did not write
// is kept; if it is in the way, the earlier report stays together in its
// hidden folder and the journal stays for a retry. Empty when there was
// nothing to recover; otherwise what was done. Throws when the journal
// cannot be read or the earlier report cannot be restored.
inline std::string recoverInterruptedRefine(const report_fs::path& surface)
{
    const report_fs::path path = journalPathFor(surface);
    if (!pathExists(path)) {
        return {};
    }
    RefineJournal j;
    {
        std::ifstream in(path, std::ios::binary);
        const nlohmann::json parsed = nlohmann::json::parse(in, nullptr, /*allow_exceptions=*/false);
        if (!in.good() && !in.eof()) {
            throw std::runtime_error("cannot read " + path.string());
        }
        if (!parsed.is_object() || parsed.value("tool", "") != "vc_objrefine" ||
            !parsed.contains("report_dir") || !parsed["report_dir"].is_string() ||
            !parsed.contains("earlier_report_aside") || !parsed["earlier_report_aside"].is_string() ||
            !parsed.contains("save_id") || !parsed["save_id"].is_string() ||
            !parsed.contains("earlier_report_moved") || !parsed["earlier_report_moved"].is_boolean()) {
            throw std::runtime_error(path.string() + " is not a vc_objrefine journal this version can read;"
                                     " nothing was changed");
        }
        j.surface = surface;
        j.reportDir = parsed["report_dir"].get<std::string>();
        j.aside = parsed["earlier_report_aside"].get<std::string>();
        j.saveId = parsed["save_id"].get<std::string>();
        j.retired = parsed["earlier_report_moved"].get<bool>();
    }

    if (pathExists(surface)) {
        vcr::files::recoverDirectory(surface);
    }
    // The save committed exactly when meta.json carries this run's id.
    const std::optional<std::string> saved = surfaceSaveId(surface);

    // The earlier report, as retireReport left it (all of it when
    // earlier_report_moved, possibly part of it otherwise).
    RetiredReport earlier;
    earlier.dir = j.reportDir;
    earlier.aside = j.aside;
    const bool haveEarlier = reportDirectoryExists(j.aside);
    // Refuse a replacement link before inspecting or removing either report.
    reportDirectoryExists(j.reportDir);
    if (haveEarlier) {
        for (const auto& file : report_fs::directory_iterator(j.aside)) {
            if (report_fs::is_regular_file(file.symlink_status()) && isReportFileName(file.path().filename())) {
                earlier.files.push_back(file.path().filename());
            }
        }
    }

    std::string notes;
    if (!saved) {
        // Without meta.json nobody can tell which report belongs to the
        // surface: change nothing and keep the journal for a later run.
        std::string why = "an interrupted vc_objrefine run left " + (surface / "meta.json").string() +
                          " unreadable, so it cannot tell which offset report belongs to the surface;"
                          " nothing was changed";
        if (haveEarlier) {
            why += "; the earlier offset report is in " + j.aside.string();
        }
        throw std::runtime_error(why);
    } else if (!j.saveId.empty() && *saved == j.saveId) {
        notes = "an interrupted vc_objrefine run had saved the refined surface " + surface.string() +
                "; its offset report was kept";
        if (haveEarlier) {
            const std::string why = dropRetiredReport(earlier);
            notes += why.empty() ? " and the earlier one deleted" : "; " + why;
        }
    } else {
        notes = "an interrupted vc_objrefine run had not saved its surface, so " + surface.string() +
                " is unchanged";
        if (j.retired) {
            // The earlier report is aside. Any report this operation removes
            // belongs to the interrupted run, whose surface was never saved.
            try {
                removeOwnReport(j.reportDir);
            } catch (const std::exception& e) {
                throw std::runtime_error(notes + ", but its offset report in " + j.reportDir.string() +
                                         " could not be removed: " + e.what());
            }
            // From here a report of ours in reportDir is the earlier one
            // coming back: record that first, so recovery stopped while it
            // puts that report back never takes it for the interrupted run's.
            j.retired = false;
            try {
                writeJournal(j);
            } catch (const std::exception& e) {
                throw std::runtime_error(notes + ", but " + path.string() + " could not be updated: " + e.what());
            }
        }
        if (haveEarlier) {
            // Only now is the interrupted run's report out of the way. A
            // vacant destination lets us rename the backup intact, including
            // a read-only directory whose individual files cannot be moved.
            earlier.wholeFolder = !reportDirectoryExists(j.reportDir);
            const std::string why = restoreRetiredReport(earlier);
            if (!why.empty()) {
                throw std::runtime_error(notes + "; " + why + "; the recovery journal was kept");
            }
            notes += "; the earlier offset report was put back";
        }
    }
    removeJournal(surface);
    return notes;
}

}  // namespace vc_objrefine
