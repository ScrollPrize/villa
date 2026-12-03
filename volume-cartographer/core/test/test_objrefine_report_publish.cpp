// How vc_objrefine puts its offset report in place, and retires an earlier
// one when a refine replaces the surface
// (apps/src/vc_objrefine_report_publish.hpp): files beside or inside the
// report folder that are not a report vc_objrefine wrote are never removed
// or replaced, overwrite is honored when the report is published, a fresh
// path gets its parent folders, and a failed replacement or save leaves the
// earlier report whole. The tool's end-to-end runs are in
// test_objrefine_offset_report_cli.cpp.

#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include "vc_test.hpp"

#include "../../apps/src/vc_objrefine_report_publish.hpp"

#include <algorithm>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iterator>
#include <stdexcept>
#include <string>
#include <vector>

#ifndef _WIN32
#include <unistd.h>
#endif

namespace fs = std::filesystem;
using vc_objrefine::dropRetiredReport;
using vc_objrefine::publishReport;
using vc_objrefine::reportFolderRefusal;
using vc_objrefine::restoreRetiredReport;
using vc_objrefine::retireReport;

namespace {

const std::vector<std::string> REPORT_FILES{"offset.tif", "opacity.tif", "report.json"};

std::vector<std::string> listing(const fs::path& dir)
{
    std::vector<std::string> names;
    for (const auto& e : fs::directory_iterator(dir))
        names.push_back(e.path().filename().string());
    std::sort(names.begin(), names.end());
    return names;
}

void put(const fs::path& p, const std::string& text)
{
    fs::create_directories(p.parent_path());
    std::ofstream f(p, std::ios::binary);
    f << text;
    REQUIRE(f.good());
}

std::string slurp(const fs::path& p)
{
    std::ifstream f(p, std::ios::binary);
    return std::string((std::istreambuf_iterator<char>(f)), {});
}

// What `tag`'s report holds in `name`: report.json says vc_objrefine wrote
// it, as the tool's own report.json does.
std::string reportText(const std::string& name, const std::string& tag)
{
    if (name == "report.json")
        return nlohmann::json{{"tool", "vc_objrefine"}, {"schema_version", 1},
                              {"tag", tag}, {vc_objrefine::kSaveIdKey, tag}}.dump();
    return tag;
}

// Writes a report whose three files all carry `tag`.
std::function<void(const fs::path&)> writer(const std::string& tag)
{
    return [tag](const fs::path& dir) {
        for (const auto& name : REPORT_FILES)
            put(dir / name, reportText(name, tag));
    };
}

bool holdsReportFiles(const fs::path& dir, const std::string& tag)
{
    for (const auto& name : REPORT_FILES)
        if (!fs::is_regular_file(dir / name) || slurp(dir / name) != reportText(name, tag))
            return false;
    return true;
}

bool holdsReport(const fs::path& dir, const std::string& tag)
{
    return fs::is_directory(dir) && listing(dir) == REPORT_FILES && holdsReportFiles(dir, tag);
}

struct TempDir {
    fs::path path;
    TempDir()
    {
        static int counter = 0;
        path = fs::temp_directory_path() /
               ("vc_objrefine_publish_" + std::to_string(::getpid()) + "_" + std::to_string(counter++));
        fs::remove_all(path);
        fs::create_directories(path);
    }
    ~TempDir() { std::error_code ec; fs::remove_all(path, ec); }
};

}  // namespace

TEST_CASE("a new report lands whole and leaves its neighbours alone")
{
    TempDir tmp;
    const fs::path dir = tmp.path / "measured";
    // A sibling at the name the tool once used for staging, and another file.
    put(tmp.path / ".measured.tmp" / "keep.txt", "mine");
    put(tmp.path / "notes.txt", "notes");

    CHECK(publishReport(dir, false, writer("one")).empty());
    CHECK(holdsReport(dir, "one"));
    CHECK(slurp(tmp.path / ".measured.tmp" / "keep.txt") == "mine");
    CHECK(listing(tmp.path) == std::vector<std::string>{".measured.tmp", "measured", "notes.txt"});
}

TEST_CASE("a report goes to a fresh path whose parent folders are missing")
{
    TempDir tmp;
    const fs::path dir = tmp.path / "reports" / "nested" / "my_segment";
    CHECK(reportFolderRefusal(dir, false, dir).empty());
    CHECK(publishReport(dir, false, writer("one")).empty());
    CHECK(holdsReport(dir, "one"));

    // A file where a parent folder should be is refused before anything is written.
    put(tmp.path / "blocked", "a file, not a folder");
    const fs::path blocked = tmp.path / "blocked" / "my_segment";
    CHECK_FALSE(vc_objrefine::makeReportParents(blocked).empty());
    CHECK_THROWS_AS(publishReport(blocked, true, writer("two")), std::runtime_error);
    CHECK(slurp(tmp.path / "blocked") == "a file, not a folder");
}

TEST_CASE("files named like a report that vc_objrefine did not write are never replaced")
{
    TempDir tmp;
    // A hand-written report.json alone, as in an analyst's folder.
    const fs::path handWritten = tmp.path / "hand";
    put(handWritten / "report.json", "{\"notes\": \"mine\"}");
    // Map files with no report.json.
    const fs::path mapsOnly = tmp.path / "maps";
    put(mapsOnly / "offset.tif", "someone's map");
    // A report.json that is not JSON at all.
    const fs::path notJson = tmp.path / "text";
    put(notJson / "report.json", "plain text");
    // A report.json from another tool.
    const fs::path otherTool = tmp.path / "other";
    put(otherTool / "report.json", "{\"tool\": \"vc_render_tifxyz\"}");

    for (const fs::path& dir : {handWritten, mapsOnly, notJson, otherTool}) {
        INFO(dir.string());
        const std::vector<std::string> before = listing(dir);
        const auto firstFile = dir / before.front();
        const std::string contents = slurp(firstFile);
        CHECK_FALSE(reportFolderRefusal(dir, true, dir).empty());
        CHECK_THROWS_AS(publishReport(dir, true, writer("new")), std::runtime_error);
        CHECK(listing(dir) == before);
        CHECK(slurp(firstFile) == contents);
        // Nothing is moved aside by a refine either.
        CHECK_FALSE(retireReport(dir).has_value());
        CHECK(listing(dir) == before);
    }
    CHECK(listing(tmp.path) == std::vector<std::string>{"hand", "maps", "other", "text"});
}

TEST_CASE("an earlier report is replaced only with overwrite")
{
    TempDir tmp;
    const fs::path dir = tmp.path / "measured";
    REQUIRE(publishReport(dir, true, writer("one")).empty());

    CHECK_THROWS_AS(publishReport(dir, false, writer("two")), std::runtime_error);
    CHECK(holdsReport(dir, "one"));
    CHECK(listing(tmp.path) == std::vector<std::string>{"measured"});

    CHECK(publishReport(dir, true, writer("two")).empty());
    CHECK(holdsReport(dir, "two"));
    CHECK(listing(tmp.path) == std::vector<std::string>{"measured"});
}

TEST_CASE("files that arrive while the report is measured are kept, and the report refused")
{
    TempDir tmp;
    const fs::path dir = tmp.path / "measured";
    fs::create_directories(dir);
    // The folder was empty when the run started; a file appears before the
    // report is published (here, while it is being written).
    const auto write = [&](const fs::path& staged) {
        put(dir / "added.txt", "someone else's");
        writer("one")(staged);
    };
    CHECK_THROWS_AS(publishReport(dir, true, write), std::runtime_error);
    CHECK(listing(dir) == std::vector<std::string>{"added.txt"});
    CHECK(slurp(dir / "added.txt") == "someone else's");
    CHECK(listing(tmp.path) == std::vector<std::string>{"measured"});

    // A report that appears meanwhile is not overwritten without overwrite.
    fs::remove(dir / "added.txt");
    const auto writeRace = [&](const fs::path& staged) {
        writer("other run")(dir);
        writer("one")(staged);
    };
    CHECK_THROWS_AS(publishReport(dir, false, writeRace), std::runtime_error);
    CHECK(holdsReport(dir, "other run"));
    CHECK(listing(tmp.path) == std::vector<std::string>{"measured"});
}

TEST_CASE("only regular report files count as a report")
{
    TempDir tmp;
    const fs::path dir = tmp.path / "measured";
    fs::create_directories(dir / "report.json");
    put(dir / "report.json" / "inside.txt", "a folder named like a report file");
    CHECK_FALSE(reportFolderRefusal(dir, true, dir).empty());
    CHECK_THROWS_AS(publishReport(dir, true, writer("one")), std::runtime_error);
    CHECK(slurp(dir / "report.json" / "inside.txt") == "a folder named like a report file");

#ifndef _WIN32
    const fs::path linked = tmp.path / "linked";
    fs::create_directories(linked);
    put(tmp.path / "elsewhere.json", "outside");
    fs::create_symlink(tmp.path / "elsewhere.json", linked / "report.json");
    CHECK_FALSE(reportFolderRefusal(linked, true, linked).empty());
    const fs::path linkFolder = tmp.path / "link-to-folder";
    fs::create_directory_symlink(linked, linkFolder);
    CHECK_FALSE(reportFolderRefusal(linkFolder, true, linkFolder).empty());
#endif
}

TEST_CASE("a failed replacement keeps the earlier report whole")
{
    TempDir tmp;
    const fs::path dir = tmp.path / "measured";
    REQUIRE(publishReport(dir, true, writer("one")).empty());

    // The new report cannot be moved in: the old one is put back.
    const auto failInstall = [&](const fs::path& from, const fs::path& to) {
        if (to == dir && from.filename().string().find(".new-") != std::string::npos)
            throw std::runtime_error("simulated failure");
        fs::rename(from, to);
    };
    CHECK_THROWS_AS(publishReport(dir, true, writer("two"), failInstall), std::runtime_error);
    CHECK(holdsReport(dir, "one"));
    CHECK(listing(tmp.path) == std::vector<std::string>{"measured"});

    // The old one cannot be moved aside: nothing changes.
    const auto failAside = [&](const fs::path& from, const fs::path& to) {
        if (from == dir)
            throw std::runtime_error("simulated failure");
        fs::rename(from, to);
    };
    CHECK_THROWS_AS(publishReport(dir, true, writer("two"), failAside), std::runtime_error);
    CHECK(holdsReport(dir, "one"));
    CHECK(listing(tmp.path) == std::vector<std::string>{"measured"});

    // Writing the new report fails: nothing changes.
    const auto failWrite = [](const fs::path& staged) {
        put(staged / "offset.tif", "partial");
        throw std::runtime_error("disk full");
    };
    CHECK_THROWS_AS(publishReport(dir, true, failWrite), std::runtime_error);
    CHECK(holdsReport(dir, "one"));
    CHECK(listing(tmp.path) == std::vector<std::string>{"measured"});
}

#ifndef _WIN32
TEST_CASE("an old report that cannot be deleted is replaced, never mixed")
{
    if (::geteuid() == 0) {
        MESSAGE("skipped: permissions do not bind root");
        return;
    }
    TempDir tmp;
    const fs::path dir = tmp.path / "measured";
    REQUIRE(publishReport(dir, true, writer("one")).empty());
    // A read-only report folder: its files cannot be removed one by one, but
    // the folder can still be moved within its parent.
    fs::permissions(dir, fs::perms::owner_write | fs::perms::group_write | fs::perms::others_write,
                    fs::perm_options::remove);
    const std::string warning = publishReport(dir, true, writer("two"));
    CHECK_FALSE(warning.empty());
    CHECK(holdsReport(dir, "two"));
    // The old copy is left whole under a hidden name, and named in the warning.
    int oldCopies = 0;
    for (const auto& e : fs::directory_iterator(tmp.path)) {
        if (e.path().filename().string().rfind(".measured.old-", 0) == 0) {
            ++oldCopies;
            CHECK(holdsReport(e.path(), "one"));
            CHECK(warning.find(e.path().string()) != std::string::npos);
            fs::permissions(e.path(), fs::perms::owner_all, fs::perm_options::add);
        }
    }
    CHECK(oldCopies == 1);
}
#endif

TEST_CASE("a refine retires only the report, and keeps every other file")
{
    TempDir tmp;
    // A folder that holds only an earlier report is emptied, and deleted
    // with the report after the save.
    const fs::path whole = tmp.path / "whole" / "alphacomp_offset";
    REQUIRE(publishReport(whole, true, writer("old")).empty());
    auto retired = retireReport(whole);
    REQUIRE(retired.has_value());
    CHECK(listing(whole).empty());
    CHECK(holdsReport(retired->aside, "old"));
    CHECK(dropRetiredReport(*retired).empty());
    CHECK(listing(tmp.path / "whole").empty());

    // A note beside the report stays where it is; only the report goes.
    const fs::path mixed = tmp.path / "mixed" / "alphacomp_offset";
    REQUIRE(publishReport(mixed, true, writer("old")).empty());
    put(mixed / "note.txt", "analyst's note");
    retired = retireReport(mixed);
    REQUIRE(retired.has_value());
    CHECK(listing(mixed) == std::vector<std::string>{"note.txt"});
    CHECK(dropRetiredReport(*retired).empty());
    CHECK(listing(mixed) == std::vector<std::string>{"note.txt"});
    CHECK(slurp(mixed / "note.txt") == "analyst's note");
    CHECK(listing(tmp.path / "mixed") == std::vector<std::string>{"alphacomp_offset"});

    // A folder with only a note and no report is not touched at all.
    const fs::path noteOnly = tmp.path / "note-only" / "alphacomp_offset";
    put(noteOnly / "note.txt", "analyst's note");
    CHECK_FALSE(retireReport(noteOnly).has_value());
    CHECK(listing(noteOnly) == std::vector<std::string>{"note.txt"});

    // Nothing there: nothing to do.
    CHECK_FALSE(retireReport(tmp.path / "missing" / "alphacomp_offset").has_value());

#ifndef _WIN32
    // A link named like the report folder is never followed.
    const fs::path target = tmp.path / "elsewhere";
    REQUIRE(publishReport(target, true, writer("theirs")).empty());
    fs::create_directories(tmp.path / "linked");
    fs::create_directory_symlink(target, tmp.path / "linked" / "alphacomp_offset");
    CHECK_FALSE(retireReport(tmp.path / "linked" / "alphacomp_offset").has_value());
    CHECK(holdsReport(target, "theirs"));
#endif
}

TEST_CASE("a failed save puts the retired report back")
{
    TempDir tmp;
    const fs::path whole = tmp.path / "whole" / "alphacomp_offset";
    REQUIRE(publishReport(whole, true, writer("old")).empty());
    auto retired = retireReport(whole);
    REQUIRE(retired.has_value());
    CHECK(restoreRetiredReport(*retired).empty());
    CHECK(holdsReport(whole, "old"));
    CHECK(listing(tmp.path / "whole") == std::vector<std::string>{"alphacomp_offset"});

    const fs::path mixed = tmp.path / "mixed" / "alphacomp_offset";
    REQUIRE(publishReport(mixed, true, writer("old")).empty());
    put(mixed / "note.txt", "analyst's note");
    retired = retireReport(mixed);
    REQUIRE(retired.has_value());
    CHECK(restoreRetiredReport(*retired).empty());
    CHECK(listing(mixed) == std::vector<std::string>{"note.txt", "offset.tif", "opacity.tif", "report.json"});
    CHECK(holdsReportFiles(mixed, "old"));
    CHECK(listing(tmp.path / "mixed") == std::vector<std::string>{"alphacomp_offset"});
}

TEST_CASE("a report file that cannot be moved aside leaves the folder as it was")
{
    TempDir tmp;
    const fs::path mixed = tmp.path / "alphacomp_offset";
    REQUIRE(publishReport(mixed, true, writer("old")).empty());
    put(mixed / "note.txt", "analyst's note");
    const auto failOnReportJson = [](const fs::path& from, const fs::path& to) {
        if (from.filename() == "report.json")
            throw std::runtime_error("simulated failure");
        fs::rename(from, to);
    };
    CHECK_THROWS_AS(retireReport(mixed, failOnReportJson), std::runtime_error);
    CHECK(listing(mixed) == std::vector<std::string>{"note.txt", "offset.tif", "opacity.tif", "report.json"});
    CHECK(holdsReportFiles(mixed, "old"));
    CHECK(listing(tmp.path) == std::vector<std::string>{"alphacomp_offset"});
}

TEST_CASE("a written report that cannot be published can be kept")
{
    TempDir tmp;
    const fs::path dir = tmp.path / "measured";
    fs::create_directories(dir);
    const auto write = [&](const fs::path& staged) {
        put(dir / "added.txt", "someone else's");
        writer("new")(staged);
    };
    fs::path keptAt;
    CHECK_THROWS_AS(publishReport(dir, true, write, vc_objrefine::plainRename, &keptAt), std::runtime_error);
    REQUIRE_FALSE(keptAt.empty());
    CHECK(holdsReport(keptAt, "new"));
    CHECK(listing(dir) == std::vector<std::string>{"added.txt"});

    // A write that fails keeps nothing, kept or not.
    fs::path none;
    const auto failWrite = [](const fs::path&) { throw std::runtime_error("disk full"); };
    CHECK_THROWS_AS(publishReport(tmp.path / "other", true, failWrite, vc_objrefine::plainRename, &none),
                    std::runtime_error);
    CHECK(none.empty());
}

TEST_CASE("files that arrive while a report is retired are kept")
{
    TempDir tmp;
    // A note added just before the report moves, after the folder was
    // listed, stays in the folder, and the folder is not deleted.
    const fs::path dir = tmp.path / "seg" / "alphacomp_offset";
    REQUIRE(publishReport(dir, true, writer("old")).empty());
    bool added = false;
    const auto addNote = [&](const fs::path& from, const fs::path& to) {
        if (!added) {
            put(dir / "note.txt", "analyst's note");
            added = true;
        }
        fs::rename(from, to);
    };
    auto retired = retireReport(dir, addNote);
    REQUIRE(retired.has_value());
    CHECK(dropRetiredReport(*retired).empty());
    CHECK(listing(dir) == std::vector<std::string>{"note.txt"});
    CHECK(slurp(dir / "note.txt") == "analyst's note");
    CHECK(listing(tmp.path / "seg") == std::vector<std::string>{"alphacomp_offset"});

    // A partial report, and an unrelated offset.tif that arrives at the
    // vacant name while it moves: the map and a note are both kept.
    const fs::path partial = tmp.path / "partial" / "alphacomp_offset";
    put(partial / "report.json", reportText("report.json", "old"));
    put(partial / "opacity.tif", "old");
    added = false;
    const auto addMap = [&](const fs::path& from, const fs::path& to) {
        if (!added) {
            put(partial / "offset.tif", "someone else's map");
            put(partial / "note.txt", "analyst's note");
            added = true;
        }
        fs::rename(from, to);
    };
    retired = retireReport(partial, addMap);
    REQUIRE(retired.has_value());
    CHECK(dropRetiredReport(*retired).empty());
    CHECK(listing(partial) == std::vector<std::string>{"note.txt", "offset.tif"});
    CHECK(slurp(partial / "offset.tif") == "someone else's map");
    CHECK(listing(tmp.path / "partial") == std::vector<std::string>{"alphacomp_offset"});

    // The same arrivals, then a failed save: the earlier report comes back
    // and the arrivals stay.
    const fs::path back = tmp.path / "back" / "alphacomp_offset";
    REQUIRE(publishReport(back, true, writer("old")).empty());
    added = false;
    const auto addNoteBack = [&](const fs::path& from, const fs::path& to) {
        if (!added) {
            put(back / "note.txt", "analyst's note");
            added = true;
        }
        fs::rename(from, to);
    };
    retired = retireReport(back, addNoteBack);
    REQUIRE(retired.has_value());
    CHECK(restoreRetiredReport(*retired).empty());
    CHECK(listing(back) == std::vector<std::string>{"note.txt", "offset.tif", "opacity.tif", "report.json"});
    CHECK(holdsReportFiles(back, "old"));
    CHECK(listing(tmp.path / "back") == std::vector<std::string>{"alphacomp_offset"});
}

TEST_CASE("a replaced report's old copy is deleted file by file")
{
    TempDir tmp;
    const fs::path dir = tmp.path / "measured";
    REQUIRE(publishReport(dir, true, writer("one")).empty());
    // A file that reaches the old copy after it was checked is kept, and
    // named in the warning, instead of deleted with it.
    std::string arrived;
    const auto addToAside = [&](const fs::path& from, const fs::path& to) {
        fs::rename(from, to);
        if (to == dir) {
            for (const auto& e : fs::directory_iterator(tmp.path)) {
                if (e.path().filename().string().rfind(".measured.old-", 0) == 0) {
                    put(e.path() / "note.txt", "analyst's note");
                    arrived = e.path().string();
                }
            }
        }
    };
    const std::string warning = publishReport(dir, true, writer("two"), addToAside);
    REQUIRE_FALSE(arrived.empty());
    CHECK(holdsReport(dir, "two"));
    CHECK(warning.find(arrived) != std::string::npos);
    CHECK(listing(arrived) == std::vector<std::string>{"note.txt"});
}

#ifndef _WIN32
TEST_CASE("a report whose writer cannot be read is neither retired nor replaced")
{
    if (::geteuid() == 0) {
        MESSAGE("skipped: permissions do not bind root");
        return;
    }
    TempDir tmp;
    const fs::path dir = tmp.path / "seg" / "alphacomp_offset";
    REQUIRE(publishReport(dir, true, writer("old")).empty());
    fs::permissions(dir / "report.json", fs::perms::all, fs::perm_options::remove);
    // A refine must stop before the surface changes rather than leave a
    // report that may be its own describing the old geometry.
    CHECK_THROWS_AS(retireReport(dir), std::runtime_error);
    CHECK(listing(dir) == REPORT_FILES);
    const std::string why = reportFolderRefusal(dir, true, dir);
    CHECK(why.find("cannot read") != std::string::npos);
    CHECK_THROWS_AS(publishReport(dir, true, writer("new")), std::runtime_error);
    CHECK(listing(dir) == REPORT_FILES);
    CHECK(listing(tmp.path / "seg") == std::vector<std::string>{"alphacomp_offset"});
    fs::permissions(dir / "report.json", fs::perms::owner_read | fs::perms::owner_write, fs::perm_options::add);
    CHECK(holdsReport(dir, "old"));

    // A folder that cannot be listed is not retired either.
    fs::permissions(dir, fs::perms::owner_exec, fs::perm_options::remove);
    CHECK_THROWS_AS(retireReport(dir), std::runtime_error);
    fs::permissions(dir, fs::perms::owner_exec, fs::perm_options::add);
    CHECK(holdsReport(dir, "old"));
}
#endif

TEST_CASE("a new report taken back after a failed save restores the earlier one")
{
    // The refine's rollback: the earlier report was retired, the new one
    // published, then the save failed. Taking the new one back empties and
    // removes the folder; the earlier report still comes back whole.
    TempDir tmp;
    const fs::path dir = tmp.path / "seg" / "alphacomp_offset";
    REQUIRE(publishReport(dir, true, writer("old")).empty());
    auto stale = retireReport(dir);
    REQUIRE(stale.has_value());
    REQUIRE(publishReport(dir, true, writer("new")).empty());
    CHECK(holdsReport(dir, "new"));
    auto fresh = retireReport(dir);
    REQUIRE(fresh.has_value());
    CHECK(dropRetiredReport(*fresh).empty());
    CHECK(restoreRetiredReport(*stale).empty());
    CHECK(holdsReport(dir, "old"));
    CHECK(listing(tmp.path / "seg") == std::vector<std::string>{"alphacomp_offset"});
}

TEST_CASE("a retired report is never put back over a file that arrived meanwhile")
{
    // A failed refine puts the earlier report back. A hand-written
    // report.json that arrived after the earlier one moved aside is kept,
    // and the earlier report stays together in its hidden folder.
    TempDir tmp;
    const fs::path dir = tmp.path / "seg" / "alphacomp_offset";
    REQUIRE(publishReport(dir, true, writer("old")).empty());
    auto stale = retireReport(dir);
    REQUIRE(stale.has_value());
    put(dir / "report.json", "{\"note\": \"hand-written\"}");
    const std::string where = restoreRetiredReport(*stale);
    CHECK(where.find(stale->aside.string()) != std::string::npos);
    CHECK(slurp(dir / "report.json") == "{\"note\": \"hand-written\"}");
    CHECK(listing(dir) == std::vector<std::string>{"report.json"});
    CHECK(holdsReport(stale->aside, "old"));
}

TEST_CASE("a restore that loses a race keeps the earlier report together")
{
    // A file lands at a report name between the check and the move: the
    // move refuses to replace it, and what was already restored goes back.
    TempDir tmp;
    const fs::path dir = tmp.path / "seg" / "alphacomp_offset";
    REQUIRE(publishReport(dir, true, writer("old")).empty());
    auto stale = retireReport(dir);
    REQUIRE(stale.has_value());
    int moves = 0;
    const std::string where = restoreRetiredReport(*stale, [&](const fs::path& from, const fs::path& to) {
        if (++moves == 2) {
            put(to, "late");
        }
        vc_objrefine::plainRename(from, to);
    });
    CHECK_FALSE(where.empty());
    CHECK(holdsReport(stale->aside, "old"));
    REQUIRE(fs::is_directory(dir));
    CHECK(listing(dir).size() == 1);
    for (const auto& name : listing(dir))
        CHECK(slurp(dir / name) == "late");
}

TEST_CASE("tifxyz rollback can restore files while a refine holds its segment lock")
{
    TempDir tmp;
    const fs::path seg = tmp.path / "segment";
    const fs::path report = seg / "alphacomp_offset";
    const fs::path rollback = seg / ".vc-save-rollback";
    fs::create_directories(rollback);
    std::ofstream(rollback / "x.tif") << "original";
    std::ofstream(rollback / ".ready") << "";
    std::ofstream(seg / "x.tif") << "interrupted";
    // A terminated standalone writer may have left its unlocked file.
    std::ofstream(vc_objrefine::lockPathFor(report)) << "";
    std::string why;
    auto refine = vc_objrefine::lockRefineOutput(seg, report, false, why);
    REQUIRE(refine.lock);
    REQUIRE(refine.coversSegment);
    CHECK_FALSE(fs::exists(vc_objrefine::lockPathFor(report)));
    CHECK_FALSE(vc_objrefine::lockRefineOutput(seg, report, true, why).lock);
    vcr::files::recoverDirectory(seg);
    CHECK(slurp(seg / "x.tif") == "original");
    CHECK_FALSE(fs::exists(rollback));
    CHECK_FALSE(vc_objrefine::lockRefineOutput(seg, report, true, why).lock);
}

TEST_CASE("a surface marker selects its outer lock and a Zarr volume keeps its report lock")
{
    TempDir tmp;
    const fs::path workspace = tmp.path / "workspace";
    const fs::path report = workspace / "alphacomp_offset";
    fs::create_directory(workspace);
    std::string why;
    {
        std::ofstream(workspace / "meta.json") << R"({"type":"vol","format":"zarr"})";
        auto standalone = vc_objrefine::lockRefineOutput(workspace, report, true, why);
        REQUIRE(standalone.lock);
        CHECK_FALSE(standalone.coversSegment);
        CHECK_FALSE(vc_objrefine::lockRefineOutput(workspace, report, false, why).lock);
    }
    for (const std::string marker : {R"({"type":"seg"})", R"({"format":"tifxyz"})"}) {
        std::ofstream(workspace / "meta.json") << marker;
        auto segmentReport = vc_objrefine::lockRefineOutput(workspace, report, true, why);
        REQUIRE(segmentReport.lock);
        CHECK(segmentReport.coversSegment);
        CHECK_FALSE(fs::exists(vc_objrefine::lockPathFor(report)));
    }
    fs::remove(workspace / "meta.json");
    fs::create_directory(workspace / ".vc-save-rollback");
    auto pending = vc_objrefine::lockRefineOutput(workspace, report, true, why);
    REQUIRE(pending.lock);
    CHECK(pending.coversSegment);
}

TEST_CASE("alternate report spelling uses the segment lock exactly where the directory aliases it")
{
    TempDir tmp;
    const fs::path seg = tmp.path / "segment";
    const fs::path report = seg / "alphacomp_offset";
    const fs::path alternate = seg / "AlphaComp_Offset";
    put(seg / "meta.json", R"({"type":"seg"})");
    const bool foldsCase = fs::exists(seg / "META.JSON");
    std::string why;

    const auto checkLocks = [&] {
        const auto before = listing(seg);
        {
            auto held = vc_objrefine::lockRefineOutput(seg, alternate, true, why);
            REQUIRE(held.lock);
            CHECK(held.coversSegment == foldsCase);
            CHECK(fs::exists(vc_objrefine::lockPathFor(seg)) == foldsCase);
            CHECK(fs::exists(vc_objrefine::lockPathFor(alternate)) == !foldsCase);
        }
        {
            auto outer = vc_objrefine::RunLock::acquire(vc_objrefine::lockPathFor(seg), why);
            REQUIRE(outer);
            auto other = vc_objrefine::lockRefineOutput(seg, alternate, true, why);
            CHECK(static_cast<bool>(other.lock) == !foldsCase);
            CHECK_FALSE(other.coversSegment);
        }
        CHECK(listing(seg) == before);
    };

    // Classification must also work before either report spelling exists.
    checkLocks();
    REQUIRE(publishReport(report, true, writer("canonical")).empty());
    checkLocks();
    if (!foldsCase) {
        REQUIRE(publishReport(alternate, true, writer("distinct")).empty());
        checkLocks();
        CHECK(holdsReport(alternate, "distinct"));
    }
    CHECK(holdsReport(report, "canonical"));
}

TEST_CASE("a second run on the same output is refused while the first holds its lock")
{
    TempDir tmp;
    const fs::path seg = tmp.path / "seg";
    const fs::path lockFile = vc_objrefine::lockPathFor(seg);
    std::string why;
    {
        auto first = vc_objrefine::RunLock::acquire(lockFile, why);
        REQUIRE(first);
        auto second = vc_objrefine::RunLock::acquire(lockFile, why);
        CHECK_FALSE(second);
        CHECK(why.find("another vc_objrefine run") != std::string::npos);
    }
    CHECK_FALSE(fs::exists(lockFile));
    auto again = vc_objrefine::RunLock::acquire(lockFile, why);
    CHECK(again);
}

namespace {

// A segment with coordinate files and an earlier report, and a refine of it
// stopped after it published its new report (the state a killed run leaves).
struct InterruptedRefine {
    TempDir tmp;
    fs::path seg = tmp.path / "seg";
    fs::path dir = seg / "alphacomp_offset";
    vc_objrefine::RefineJournal journal;

    explicit InterruptedRefine(bool published = true, bool readOnlyReport = false)
    {
        for (const char* name : vc_objrefine::kSurfaceFileNames)
            put(seg / name, std::string("old ") + name);
        put(seg / "meta.json", "{}");
        REQUIRE(publishReport(dir, true, writer("old")).empty());
        journal.surface = seg;
        journal.reportDir = dir;
        journal.aside = vc_objrefine::freeSibling(dir, "stale");
        journal.saveId = "new";
        journal.publishesReport = true;
        vc_objrefine::writeJournal(journal);
        if (readOnlyReport)
            fs::permissions(dir, fs::perms::owner_read | fs::perms::owner_exec);
        const auto earlier = retireReport(dir, vc_objrefine::plainRename, &journal.aside);
        REQUIRE(earlier.has_value());
        if (readOnlyReport)
            REQUIRE(earlier->wholeFolder);
        journal.retired = true;
        vc_objrefine::writeJournal(journal);
        if (published)
            REQUIRE(publishReport(dir, true, writer("new")).empty());
    }
    // The surface writer commits meta.json, with this run's save id, last.
    void saveSurface(bool sameCoordinates = false)
    {
        if (!sameCoordinates)
            put(seg / "z.tif", "new z.tif");
        put(seg / "meta.json", nlohmann::json{{vc_objrefine::kSaveIdKey, journal.saveId}}.dump());
    }
    std::vector<std::string> segListing() { return listing(seg); }
};

}  // namespace

TEST_CASE("a run killed before its surface was saved gets the earlier report back")
{
    InterruptedRefine run;
    CHECK(holdsReport(run.dir, "new"));
    const std::string done = vc_objrefine::recoverInterruptedRefine(run.seg);
    CHECK_FALSE(done.empty());
    CHECK(holdsReport(run.dir, "old"));
    CHECK_FALSE(fs::exists(run.journal.aside));
    CHECK_FALSE(fs::exists(vc_objrefine::journalPathFor(run.seg)));
    // Nothing more to do the next time.
    CHECK(vc_objrefine::recoverInterruptedRefine(run.seg).empty());
}

#ifndef _WIN32
TEST_CASE("recovery puts a read-only retired report back as a directory")
{
    if (::geteuid() == 0) {
        MESSAGE("skipped: permissions do not bind root");
        return;
    }
    InterruptedRefine run(/*published=*/true, /*readOnlyReport=*/true);
    const auto permissions = fs::status(run.journal.aside).permissions();
    CHECK_NOTHROW(vc_objrefine::recoverInterruptedRefine(run.seg));
    CHECK(holdsReport(run.dir, "old"));
    CHECK_FALSE(fs::exists(run.journal.aside));
    CHECK_FALSE(fs::exists(vc_objrefine::journalPathFor(run.seg)));
    if (fs::exists(run.dir))
        CHECK(fs::status(run.dir).permissions() == permissions);
    // Make the read-only fixture removable, including after a failed check.
    for (const auto& path : {run.dir, run.journal.aside})
        if (fs::is_directory(path))
            fs::permissions(path, fs::perms::owner_write, fs::perm_options::add);
}

TEST_CASE("recovery preserves a separate linked report and can retry after the link is moved")
{
    InterruptedRefine run(/*published=*/false);
    const fs::path separate = run.tmp.path / "separate";
    REQUIRE(publishReport(separate, false, writer("separate")).empty());
    fs::remove(run.dir);  // the empty directory left by file-by-file retirement
    fs::create_directory_symlink(separate, run.dir);
    CHECK_THROWS_AS(vc_objrefine::recoverInterruptedRefine(run.seg), std::runtime_error);
    REQUIRE(fs::is_symlink(run.dir));
    CHECK(holdsReport(separate, "separate"));
    CHECK(holdsReport(run.journal.aside, "old"));
    CHECK(fs::exists(vc_objrefine::journalPathFor(run.seg)));
    fs::remove(run.dir);
    CHECK_NOTHROW(vc_objrefine::recoverInterruptedRefine(run.seg));
    CHECK(holdsReport(run.dir, "old"));
    CHECK(holdsReport(separate, "separate"));
    CHECK_FALSE(fs::exists(vc_objrefine::journalPathFor(run.seg)));
}
#endif

TEST_CASE("rollback preserves a complete report from a different publication")
{
    InterruptedRefine run;
    fs::rename(run.dir, run.tmp.path / "displaced");
    REQUIRE(publishReport(run.dir, false, writer("separate")).empty());
    CHECK_THROWS_AS(vc_objrefine::recoverInterruptedRefine(run.seg), std::runtime_error);
    CHECK(holdsReport(run.dir, "separate"));
    CHECK(holdsReport(run.journal.aside, "old"));
    CHECK(fs::exists(vc_objrefine::journalPathFor(run.seg)));
    fs::rename(run.dir, run.tmp.path / "separate");
    CHECK_NOTHROW(vc_objrefine::recoverInterruptedRefine(run.seg));
    CHECK(holdsReport(run.dir, "old"));
    CHECK(holdsReport(run.tmp.path / "separate", "separate"));
    CHECK(vc_objrefine::recoverInterruptedRefine(run.seg).empty());
}

TEST_CASE("recovery leaves both copies intact after a journaled project is relocated")
{
    InterruptedRefine original;
    const auto copy = original.tmp.path / "copy";
    fs::copy(original.seg, copy, fs::copy_options::recursive);
    fs::copy_file(vc_objrefine::journalPathFor(original.seg), vc_objrefine::journalPathFor(copy));
    CHECK_THROWS_AS(vc_objrefine::recoverInterruptedRefine(copy), std::runtime_error);
    for (const auto& segment : {original.seg, copy}) {
        CHECK(holdsReport(segment / "alphacomp_offset", "new"));
        CHECK(holdsReport(segment / original.journal.aside.filename(), "old"));
        CHECK(fs::exists(vc_objrefine::journalPathFor(segment)));
    }
}

TEST_CASE("a legacy unmarked report is preserved until its owner moves it aside")
{
    InterruptedRefine run;
    run.journal.publishesReport.reset();
    vc_objrefine::writeJournal(run.journal);
    auto oldFormat = nlohmann::json::parse(slurp(run.dir / "report.json"));
    oldFormat.erase(vc_objrefine::kSaveIdKey);
    put(run.dir / "report.json", oldFormat.dump());
    CHECK_THROWS_AS(vc_objrefine::recoverInterruptedRefine(run.seg), std::runtime_error);
    CHECK(slurp(run.dir / "report.json") == oldFormat.dump());
    CHECK(slurp(run.dir / "offset.tif") == "new");
    CHECK(holdsReport(run.journal.aside, "old"));
    CHECK(fs::exists(vc_objrefine::journalPathFor(run.seg)));
    fs::rename(run.dir, run.tmp.path / "legacy");
    CHECK_NOTHROW(vc_objrefine::recoverInterruptedRefine(run.seg));
    CHECK(holdsReport(run.dir, "old"));
}

TEST_CASE("a committed save waits for its complete matching report before deleting its backup")
{
    InterruptedRefine run;
    run.saveSurface();
    const fs::path displaced = run.tmp.path / "displaced";
    fs::rename(run.dir, displaced);
    REQUIRE(publishReport(run.dir, false, writer("separate")).empty());
    CHECK_THROWS_AS(vc_objrefine::recoverInterruptedRefine(run.seg), std::runtime_error);
    CHECK(holdsReport(run.dir, "separate"));
    CHECK(holdsReport(run.journal.aside, "old"));
    fs::rename(run.dir, run.tmp.path / "separate");
    fs::rename(displaced, run.dir);
    fs::rename(run.dir / "opacity.tif", run.tmp.path / "opacity.tif");
    CHECK_THROWS_AS(vc_objrefine::recoverInterruptedRefine(run.seg), std::runtime_error);
    CHECK(holdsReport(run.journal.aside, "old"));
    CHECK(fs::exists(vc_objrefine::journalPathFor(run.seg)));
    fs::rename(run.tmp.path / "opacity.tif", run.dir / "opacity.tif");
    CHECK_NOTHROW(vc_objrefine::recoverInterruptedRefine(run.seg));
    CHECK(holdsReport(run.dir, "new"));
    CHECK_FALSE(fs::exists(run.journal.aside));
}

TEST_CASE("a committed plain refine finishes with its older report retired")
{
    InterruptedRefine run(/*published=*/false);
    run.journal.publishesReport = false;
    vc_objrefine::writeJournal(run.journal);
    run.saveSurface();
    CHECK_NOTHROW(vc_objrefine::recoverInterruptedRefine(run.seg));
    CHECK_FALSE(fs::exists(run.dir / "report.json"));
    CHECK_FALSE(fs::exists(run.journal.aside));
    CHECK_FALSE(fs::exists(vc_objrefine::journalPathFor(run.seg)));
}

TEST_CASE("a run killed after its surface was saved keeps the new report")
{
    InterruptedRefine run;
    run.saveSurface();
    CHECK_FALSE(vc_objrefine::recoverInterruptedRefine(run.seg).empty());
    CHECK(holdsReport(run.dir, "new"));
    CHECK_FALSE(fs::exists(run.journal.aside));
    CHECK_FALSE(fs::exists(vc_objrefine::journalPathFor(run.seg)));
}

TEST_CASE("a run killed before publishing gets the earlier report back")
{
    InterruptedRefine run(/*published=*/false);
    CHECK_FALSE(vc_objrefine::recoverInterruptedRefine(run.seg).empty());
    CHECK(holdsReport(run.dir, "old"));
    CHECK_FALSE(fs::exists(run.journal.aside));
}

TEST_CASE("recovery keeps a hand-written report.json and the earlier report together")
{
    InterruptedRefine run(/*published=*/false);
    put(run.dir / "report.json", "{\"note\": \"hand-written\"}");
    CHECK_THROWS_AS(vc_objrefine::recoverInterruptedRefine(run.seg), std::runtime_error);
    CHECK(slurp(run.dir / "report.json") == "{\"note\": \"hand-written\"}");
    CHECK(holdsReport(run.journal.aside, "old"));
    CHECK(fs::exists(vc_objrefine::journalPathFor(run.seg)));
    fs::rename(run.dir / "report.json", run.seg / "user-report.json");
    CHECK_NOTHROW(vc_objrefine::recoverInterruptedRefine(run.seg));
    CHECK(holdsReport(run.dir, "old"));
    CHECK_FALSE(fs::exists(vc_objrefine::journalPathFor(run.seg)));
}

TEST_CASE("a journal this version cannot read stops recovery and changes nothing")
{
    InterruptedRefine run;
    put(vc_objrefine::journalPathFor(run.seg), "{\"tool\": \"vc_objrefine\"}");
    CHECK_THROWS_AS(vc_objrefine::recoverInterruptedRefine(run.seg), std::runtime_error);
    CHECK(holdsReport(run.dir, "new"));
    CHECK(holdsReport(run.journal.aside, "old"));
    CHECK(fs::exists(vc_objrefine::journalPathFor(run.seg)));
}

TEST_CASE("a committed save with byte-identical coordinates keeps the new report")
{
    InterruptedRefine run;
    run.saveSurface(/*sameCoordinates=*/true);
    CHECK_FALSE(vc_objrefine::recoverInterruptedRefine(run.seg).empty());
    CHECK(holdsReport(run.dir, "new"));
    CHECK_FALSE(fs::exists(run.journal.aside));
    CHECK_FALSE(fs::exists(vc_objrefine::journalPathFor(run.seg)));
}

TEST_CASE("an id from an earlier save does not count as this run's")
{
    InterruptedRefine run;
    put(run.seg / "meta.json", "{\"vc_objrefine_save\": \"run-0\"}");
    CHECK_FALSE(vc_objrefine::recoverInterruptedRefine(run.seg).empty());
    CHECK(holdsReport(run.dir, "old"));
}

TEST_CASE("a run stopped after its failed save put the earlier report back keeps that report")
{
    // The state the save-error rollback leaves when it is stopped just before
    // removing the journal: no new report, the journal marked not aside
    // first, the earlier report back in place, the surface unchanged.
    InterruptedRefine run(/*published=*/false);
    run.journal.retired = false;
    vc_objrefine::writeJournal(run.journal);
    vc_objrefine::RetiredReport earlier;
    earlier.dir = run.dir;
    earlier.aside = run.journal.aside;
    for (const char* name : vc_objrefine::kReportFileNames)
        earlier.files.push_back(name);
    REQUIRE(vc_objrefine::restoreRetiredReport(earlier).empty());

    vc_objrefine::recoverInterruptedRefine(run.seg);
    CHECK(holdsReport(run.dir, "old"));
    CHECK_FALSE(fs::exists(vc_objrefine::journalPathFor(run.seg)));
}

TEST_CASE("recovery stopped after it put the earlier report back keeps that report")
{
    InterruptedRefine run;
    // What recovery has done by then: the interrupted run's report removed,
    // the journal updated, the earlier report back; only the journal is left.
    {
        auto fresh = retireReport(run.dir);
        REQUIRE(fresh.has_value());
        CHECK(vc_objrefine::dropRetiredReport(*fresh).empty());
    }
    run.journal.retired = false;
    vc_objrefine::writeJournal(run.journal);
    vc_objrefine::RetiredReport earlier;
    earlier.dir = run.dir;
    earlier.aside = run.journal.aside;
    for (const char* name : vc_objrefine::kReportFileNames)
        earlier.files.push_back(name);
    REQUIRE(vc_objrefine::restoreRetiredReport(earlier).empty());
    REQUIRE(holdsReport(run.dir, "old"));

    vc_objrefine::recoverInterruptedRefine(run.seg);
    CHECK(holdsReport(run.dir, "old"));
    CHECK_FALSE(fs::exists(vc_objrefine::journalPathFor(run.seg)));
}

TEST_CASE("only an existing coordinate file or meta.json makes a folder a surface")
{
    TempDir tmp;
    const fs::path out = tmp.path / "out";
    CHECK_FALSE(vc_objrefine::holdsSurface(out));
    fs::create_directories(out);
    CHECK_FALSE(vc_objrefine::holdsSurface(out));
    put(out / "notes.txt", "x");
    CHECK_FALSE(vc_objrefine::holdsSurface(out));
    put(out / "meta.json", "{}");
    CHECK(vc_objrefine::holdsSurface(out));
}

TEST_CASE("the save id is read from meta.json, and an unreadable one is told apart")
{
    TempDir tmp;
    const fs::path seg = tmp.path / "seg";
    fs::create_directories(seg);
    CHECK(vc_objrefine::surfaceSaveId(seg) == std::optional<std::string>(""));
    put(seg / "meta.json", "{\"uuid\": \"u\"}");
    CHECK(vc_objrefine::surfaceSaveId(seg) == std::optional<std::string>(""));
    put(seg / "meta.json", "{\"vc_objrefine_save\": \"abc\"}");
    CHECK(vc_objrefine::surfaceSaveId(seg) == std::optional<std::string>("abc"));
    put(seg / "meta.json", "not json");
    CHECK_FALSE(vc_objrefine::surfaceSaveId(seg).has_value());
    CHECK(vc_objrefine::newSaveId().size() == 32);
    CHECK(vc_objrefine::newSaveId() != vc_objrefine::newSaveId());
}

TEST_CASE("a removal of the interrupted run's report stopped partway is finished, and the earlier report comes back")
{
    InterruptedRefine run;
    // Recovery (or a failed save's rollback) removes the new report file by
    // file, report.json last; stopped after one file, the folder still reads
    // as the run's own.
    fs::remove(run.dir / "offset.tif");
    CHECK(vc_objrefine::holdsOwnReport(run.dir));
    vc_objrefine::recoverInterruptedRefine(run.seg);
    CHECK(holdsReport(run.dir, "old"));
    CHECK_FALSE(fs::exists(run.journal.aside));
    std::vector<std::string> beside = listing(run.seg);
    CHECK(std::count_if(beside.begin(), beside.end(), [](const std::string& n) {
              return n.rfind(".alphacomp_offset", 0) == 0;
          }) == 0);
}

TEST_CASE("removeOwnReport leaves other files and a report it did not write")
{
    TempDir tmp;
    const fs::path dir = tmp.path / "rep";
    REQUIRE(publishReport(dir, true, writer("mine")).empty());
    put(dir / "notes.txt", "keep");
    CHECK_NOTHROW(vc_objrefine::removeOwnReport(dir, "mine"));
    CHECK(listing(dir) == std::vector<std::string>{"notes.txt"});
    const fs::path foreign = tmp.path / "foreign";
    put(foreign / "report.json", "{\"note\": \"hand-written\"}");
    put(foreign / "offset.tif", "x");
    CHECK_THROWS_AS(vc_objrefine::removeOwnReport(foreign, "mine"), std::runtime_error);
    CHECK(fs::exists(foreign / "offset.tif"));
    const fs::path only = tmp.path / "only";
    REQUIRE(publishReport(only, true, writer("mine")).empty());
    CHECK_NOTHROW(vc_objrefine::removeOwnReport(only, "mine"));
    CHECK_FALSE(fs::exists(only));
}

TEST_CASE("a retire stopped partway leaves report.json in place, so the folder still reads as ours")
{
    TempDir tmp;
    const fs::path dir = tmp.path / "rep";
    REQUIRE(publishReport(dir, true, writer("old")).empty());
    int moves = 0;
    const auto stopAfterOne = [&](const fs::path& from, const fs::path& to) {
        if (moves++ == 1)
            throw std::runtime_error("stopped");
        CHECK(from.filename() != "report.json");
        fs::rename(from, to);
    };
    CHECK_THROWS(retireReport(dir, stopAfterOne));
    CHECK(holdsReport(dir, "old"));  // the failed retire put the moved file back
}

TEST_CASE("an unreadable meta.json stops recovery and keeps the journal and both reports")
{
    InterruptedRefine run;
    put(run.seg / "meta.json", "not json");
    CHECK_THROWS_AS(vc_objrefine::recoverInterruptedRefine(run.seg), std::runtime_error);
    CHECK(fs::exists(vc_objrefine::journalPathFor(run.seg)));
    CHECK(holdsReport(run.dir, "new"));
    CHECK(holdsReport(run.journal.aside, "old"));
}

TEST_CASE("replacing a report swaps it in whole and leaves nothing hidden beside it")
{
    TempDir tmp;
    const fs::path dir = tmp.path / "rep";
    REQUIRE(publishReport(dir, true, writer("one")).empty());
    REQUIRE(publishReport(dir, true, writer("two")).empty());
    CHECK(holdsReport(dir, "two"));
    CHECK(listing(tmp.path) == std::vector<std::string>{"rep"});
}
