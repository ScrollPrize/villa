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
#include <iterator>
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

// Journaled report and surface publications carry the same id.
inline constexpr const char* kSaveIdKey = "vc_objrefine_save";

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
inline ReportOwner reportOwner(const report_fs::path& dir, std::string* saveId = nullptr)
{
    if (saveId) {
        saveId->clear();
    }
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
    if (own && saveId) {
        const auto id = parsed.find(kSaveIdKey);
        if (id != parsed.end() && id->is_string()) {
            *saveId = id->get<std::string>();
        }
    }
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

// An empty destination can be recovered after a run died before publication
// or after its report was removed. Any existing report files must belong to
// this exact save, including after an interrupted, file-by-file removal.
inline bool journalReportPresent(const report_fs::path& dir, const std::string& saveId)
{
    if (!reportDirectoryExists(dir)) {
        return false;
    }
    const auto hasEntry = [&](const char* name) {
        return report_fs::exists(report_fs::symlink_status(dir / name));
    };
    if (std::none_of(std::begin(kReportFileNames), std::end(kReportFileNames), hasEntry)) {
        return false;
    }
    std::string found;
    if (saveId.empty() || reportOwner(dir, &found) != ReportOwner::Own || found != saveId) {
        throw std::runtime_error("cannot identify the report in " + dir.string() +
                                 " as this interrupted save's report; it was kept. Move it aside before retrying");
    }
    return true;
}

// Removes this save's report files, report.json last. Other names remain.
inline void removeOwnReport(const report_fs::path& dir, const std::string& saveId)
{
    if (!journalReportPresent(dir, saveId)) {
        return;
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

inline bool hasSurfaceCoordinates(const report_fs::path& dir)
{
    return std::any_of(std::begin(kSurfaceFileNames), std::end(kSurfaceFileNames), [&](const char* name) {
        return pathExists(dir / name);
    });
}

// Saving into an existing folder must preserve its metadata, including when
// coordinate files are missing.
inline bool holdsSurface(const report_fs::path& dir)
{
    return hasSurfaceCoordinates(dir) || pathExists(dir / "meta.json");
}

// Both volumes and segments can contain meta.json. Only surface metadata,
// coordinates or an interrupted surface save identify a segment workspace.
inline bool isSurfaceWorkspace(const report_fs::path& dir)
{
    if (hasSurfaceCoordinates(dir) || pathExists(dir / ".vc-save-rollback")) {
        return true;
    }
    std::error_code ec;
    const auto meta = dir / "meta.json";
    if (!report_fs::is_regular_file(meta, ec)) {
        return false;
    }
    std::ifstream in(meta, std::ios::binary);
    const auto doc = nlohmann::json::parse(in, nullptr, /*allow_exceptions=*/false);
    return doc.is_object() && ((doc.contains("type") && doc["type"] == "seg") ||
                               (doc.contains("format") && doc["format"] == "tifxyz"));
}

// A new random save id (128 bits, hex).
inline std::string newSaveId()
{
    std::random_device entropy;
    std::uniform_int_distribution<unsigned long long> bits;
    char out[33];
    std::snprintf(out, sizeof out, "%016llx%016llx", bits(entropy), bits(entropy));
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
    bool retired = false;         // the earlier report has moved aside
    std::optional<bool> publishesReport;  // absent in journals written before reports carried a save id
};

inline report_fs::path journalPathFor(const report_fs::path& surface)
{
    return surface.parent_path() / ("." + surface.filename().string() + ".vc_objrefine-journal.json");
}

struct OutputLock {
    std::unique_ptr<RunLock> lock;
    bool coversSegment = false;
};

inline bool hasSegmentReportSpelling(const report_fs::path& name)
{
    auto spelling = name.native();
    for (auto& c : spelling) {
        if (c >= 'A' && c <= 'Z') {
            c += 'a' - 'A';
        }
    }
    return spelling == report_fs::path("alphacomp_offset").native();
}

// An alternate capitalization can name the segment report before the report
// exists. Ask the actual output directory: sensitivity can vary by mount or
// directory. If its lookup behavior cannot be determined, use the segment lock.
inline bool isSegmentReportEntry(const report_fs::path& entry)
{
    if (entry.filename() == "alphacomp_offset") {
        return true;
    }
    if (!hasSegmentReportSpelling(entry.filename())) {
        return false;
    }
    const auto dir = entry.parent_path();
#if defined(_PC_CASE_SENSITIVE) && !defined(_WIN32)
    const auto sensitivity = ::pathconf(dir.c_str(), _PC_CASE_SENSITIVE);
    if (sensitivity >= 0) {
        return sensitivity == 0;
    }
#endif
    // A private empty directory makes both probes refer to an entry we own,
    // even when the report is absent or is a dangling link. Never follow or
    // remove any existing report to determine the naming behavior.
    const auto id = newSaveId();
    const auto probe = dir / (".vc-objrefine-case-" + id);
    const auto alternate = dir / (".VC-objrefine-case-" + id);
    std::error_code ec;
    if (!report_fs::create_directory(probe, ec)) {
        return true;
    }
    const auto status = report_fs::symlink_status(alternate, ec);
    const bool missing = status.type() == report_fs::file_type::not_found ||
                         ec == std::errc::no_such_file_or_directory;
    if (!report_fs::remove(probe, ec) || ec) {
        return true;
    }
    return !missing;
}

// Inputs are normalized absolute paths. A segment transaction keeps its lock
// beside the segment: tifxyz rollback may remove or replace any regular file
// inside the segment. Standalone reports lock beside their report instead.
inline OutputLock lockRefineOutput(const report_fs::path& segment, const report_fs::path& reportDir,
                                   bool reportOnly, std::string& why)
{
    const auto acquire = [&](const report_fs::path& target) -> std::unique_ptr<RunLock> {
        why = makeReportParents(target);
        if (!why.empty()) {
            return {};
        }
        return RunLock::acquire(lockPathFor(target), why);
    };
    const auto mayHaveLock = [](const report_fs::path& target) {
        std::error_code ec;
        const auto status = report_fs::symlink_status(lockPathFor(target), ec);
        // A live Windows handle can deny a lookup. In that case ask for the
        // exclusive lock itself before treating the workspace as available.
        return report_fs::exists(status) || (ec && ec != std::errc::no_such_file_or_directory &&
                                             ec != std::errc::not_a_directory);
    };
    const auto needsSegment = [&] {
        return hasSegmentReportSpelling(reportDir.filename()) &&
               (!pathExists(segment) || mayHaveLock(segment) ||
                pathExists(journalPathFor(segment)) || isSurfaceWorkspace(segment)) &&
               isSegmentReportEntry(reportDir);
    };

    if (!reportOnly || needsSegment()) {
        auto outer = acquire(segment);
        if (!outer) {
            return {};
        }
        // A standalone writer might have started before the outer lock
        // appeared. Check its lock, then close our probe before any recovery.
        if (mayHaveLock(reportDir) && !acquire(reportDir)) {
            return {};
        }
        return {std::move(outer), true};
    }

    auto inner = acquire(reportDir);
    if (!inner) {
        return {};
    }
    // If a segment writer acquired the outer lock first, it will see our
    // probe or this attempt will fail. Neither run writes across the other.
    if (needsSegment()) {
        return {acquire(segment), true};
    }
    return {std::move(inner), false};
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
    if (j.publishesReport.has_value()) {
        out["publishes_report"] = *j.publishesReport;
    }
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
            !parsed.contains("surface") || !parsed["surface"].is_string() ||
            !parsed.contains("report_dir") || !parsed["report_dir"].is_string() ||
            !parsed.contains("earlier_report_aside") || !parsed["earlier_report_aside"].is_string() ||
            !parsed.contains("save_id") || !parsed["save_id"].is_string() ||
            !parsed.contains("earlier_report_moved") || !parsed["earlier_report_moved"].is_boolean() ||
            (parsed.contains("publishes_report") && !parsed["publishes_report"].is_boolean())) {
            throw std::runtime_error(path.string() + " is not a vc_objrefine journal this version can read;"
                                     " nothing was changed");
        }
        j.surface = surface;
        j.reportDir = parsed["report_dir"].get<std::string>();
        j.aside = parsed["earlier_report_aside"].get<std::string>();
        // Journals are sometimes copied with a project. Its absolute paths must
        // describe this segment before recovery acts on either report folder.
        const report_fs::path recordedSurface = parsed["surface"].get<std::string>();
        const std::string backup = j.aside.filename().string();
        const std::string prefix = ".alphacomp_offset.stale-";
        if (recordedSurface != surface || j.reportDir != surface / "alphacomp_offset" ||
            j.aside.parent_path() != surface || backup.size() != prefix.size() + 16 ||
            backup.compare(0, prefix.size(), prefix) != 0 ||
            backup.find_first_not_of("0123456789abcdef", prefix.size()) != std::string::npos) {
            throw std::runtime_error(path.string() + " names a different surface or report location; "
                                     "the journal and both locations were kept");
        }
        j.saveId = parsed["save_id"].get<std::string>();
        j.retired = parsed["earlier_report_moved"].get<bool>();
        if (parsed.contains("publishes_report")) {
            j.publishesReport = parsed["publishes_report"].get<bool>();
        }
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
        if (j.publishesReport.value_or(true)) {
            // A committed save has either its complete requested report or
            // an ambiguous destination. Preserve the backup in the latter
            // case, including a legacy journal which lacks the intent flag.
            const bool complete = journalReportPresent(j.reportDir, j.saveId) &&
                std::all_of(std::begin(kReportFileNames), std::end(kReportFileNames), [&](const char* name) {
                    return report_fs::is_regular_file(report_fs::symlink_status(j.reportDir / name));
                });
            if (!complete) {
                throw std::runtime_error("the saved surface's matching offset report is missing or incomplete in " +
                                         j.reportDir.string() + "; recovery kept the journal and any earlier report. "
                                         "Restore the matching report or inspect the saved files before clearing the journal");
            }
        }
        notes = "an interrupted vc_objrefine run had saved the refined surface " + surface.string();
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
                if (j.publishesReport.value_or(true)) {
                    removeOwnReport(j.reportDir, j.saveId);
                }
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
