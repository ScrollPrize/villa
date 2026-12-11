#include "OpenedVolumes.hpp"
#include "volume_viewers/ViewerSampling.hpp"
#include "vc/core/types/Volume.hpp"
#include "support/TestVolume.hpp"
#include "support/QtTestCompat.hpp"

#include <QTemporaryDir>

#include <array>
#include <cmath>
#include <fstream>

namespace {

// OME multiscales whose level k declares scale s * 2^k and translation t + s * (2^k - 1) / 2 (block means).
void writeMultiscales(const std::filesystem::path& root, int levels, double s, double t, const std::string& unit = "")
{
    nlohmann::json datasets = nlohmann::json::array();
    for (int k = 0; k < levels; ++k) {
        const double f = double(1 << k);
        datasets.push_back({{"path", std::to_string(k)},
                            {"coordinateTransformations",
                             {{{"type", "scale"}, {"scale", {s * f, s * f, s * f}}},
                              {{"type", "translation"}, {"translation", {t + s * (f - 1) / 2, t + s * (f - 1) / 2, t + s * (f - 1) / 2}}}}}});
    }
    nlohmann::json axes = nlohmann::json::array();
    for (const char* name : {"z", "y", "x"}) {
        nlohmann::json axis{{"name", name}, {"type", "space"}};
        if (!unit.empty())
            axis["unit"] = unit;
        axes.push_back(axis);
    }
    std::ofstream(root / ".zattrs") << nlohmann::json{{"multiscales", {{{"version", "0.4"}, {"axes", axes}, {"datasets", datasets}}}}}.dump();
}

// The overlay index a base working point lands on, as gridLevel maps it.
std::array<double, 3> overlayIndex(const OpenedVolumes::Level& level, const std::array<double, 3>& pointZYX)
{
    std::array<double, 3> out{};
    for (int axis = 0; axis < 3; ++axis)
        out[axis] = level.array->placement.fromLevel0(axis, level.working.toLevel0(axis, pointZYX[axis]));
    return out;
}

}  // namespace

class OverlayPlacementTest : public QObject
{
    Q_OBJECT
private slots:
    void frameFromDeclaredTransforms()
    {
        vcr::zarr::LevelPlacement identity, coarse;
        coarse.scale = {4, 4, 4};
        coarse.offset = {1.5, 1.5, 1.5};
        QVERIFY(!vc3d::overlayFrame(identity, identity, identity).has_value());  // same frame: as before
        QVERIFY(!vc3d::overlayFrame(coarse, identity, coarse).has_value());
        const auto frame = vc3d::overlayFrame(identity, identity, coarse);
        QVERIFY(frame.has_value());
        for (int k = 0; k < 3; ++k) {
            QCOMPARE(frame->scale[k], 0.25);
            QCOMPARE(frame->offset[k], -0.375);  // base voxel 4j + 1.5 -> overlay voxel j
        }
        // A base opened at #vc-base-scale=2 (working voxel j at 4j + 1.5) shares the overlay's grid.
        const auto viaBase2 = vc3d::overlayFrame(identity, coarse, coarse);
        QVERIFY(viaBase2.has_value());
        for (int k = 0; k < 3; ++k) {
            QCOMPARE(viaBase2->scale[k], 1.0);
            QCOMPARE(viaBase2->offset[k], 0.0);
        }
    }

    void stride4OverlayLandsOnItsVoxelCentres()
    {
        QTemporaryDir directory;
        const std::filesystem::path root = directory.path().toStdString();
        vc3d::test::VolumeSpec baseSpec;
        baseSpec.shapeZYX = {64, 64, 64};
        baseSpec.chunkShapeZYX = {32, 32, 32};
        auto base = vc3d::test::createVolume(root / "ct.zarr", baseSpec);
        writeMultiscales(root / "ct.zarr", 1, 1.0, 0.0);
        vc3d::test::VolumeSpec overlaySpec;
        overlaySpec.shapeZYX = {16, 16, 16};
        overlaySpec.chunkShapeZYX = {16, 16, 16};
        overlaySpec.numLevels = 2;
        auto overlay = vc3d::test::createVolume(root / "pred.zarr", overlaySpec);
        writeMultiscales(root / "pred.zarr", 2, 4.0, 1.5);  // stride-4 prediction: voxel j centred at 4j + 1.5

        OpenedVolumes opened;
        const auto levels = vc3d::openOverlayLevels(opened, *overlay, *base);
        QVERIFY(levels.has(0) && levels.has(1));
        // every viewer opens the overlay again: same placement, logged once (see the test log)
        const auto again = vc3d::openOverlayLevels(opened, *overlay, *base);
        QCOMPARE(again.levels[0].working.scale, levels.levels[0].working.scale);
        QCOMPARE(again.levels[0].working.offset, levels.levels[0].working.offset);
        // The centre of overlay voxel (5, 6, 7) in base voxels lands exactly on it, on level 0 ...
        const auto at0 = overlayIndex(levels.levels[0], {4 * 5 + 1.5, 4 * 6 + 1.5, 4 * 7 + 1.5});
        QCOMPARE(at0[0], 5.0);
        QCOMPARE(at0[1], 6.0);
        QCOMPARE(at0[2], 7.0);
        // ... and on the centre of the 2x2x2 block holding it on level 1 (voxel 2: base 8j + 3.5).
        const auto at1 = overlayIndex(levels.levels[1], {8 * 2 + 3.5, 8 * 3 + 3.5, 8 * 3 + 3.5});
        QCOMPARE(at1[0], 2.0);
        QCOMPARE(at1[1], 3.0);
        QCOMPARE(at1[2], 3.0);
    }

    void multiscaleTransformsComposeAfterTheDatasets()
    {
        QTemporaryDir directory;
        const std::filesystem::path root = directory.path().toStdString();
        vc3d::test::VolumeSpec spec;
        spec.numLevels = 2;
        auto base = vc3d::test::createVolume(root / "ct.zarr", spec);
        writeMultiscales(root / "ct.zarr", 2, 1.0, 0.0);
        const auto withShared = [&](const std::string& name, double s, double t, const nlohmann::json& shared) {
            auto volume = vc3d::test::createVolume(root / name, spec);
            writeMultiscales(root / name, 2, s, t);
            auto attributes = nlohmann::json::parse(std::ifstream(root / name / ".zattrs"));
            attributes["multiscales"][0]["coordinateTransformations"] = shared;
            std::ofstream(root / name / ".zattrs") << attributes.dump();
            return volume;
        };

        OpenedVolumes opened;
        // Dataset scale 4 then multiscale scale 0.25 is the CT's identity: CT index 80 reads overlay index 80.
        const auto cancelling = withShared("cancel.zarr", 4.0, 0.0, {{{"type", "scale"}, {"scale", {0.25, 0.25, 0.25}}}});
        const auto same = vc3d::openOverlayLevels(opened, *cancelling, *base);
        const auto at80 = overlayIndex(same.levels[0], {80, 80, 80});
        QCOMPARE(at80[0], 80.0);
        QCOMPARE(at80[1], 80.0);
        QCOMPARE(at80[2], 80.0);
        QCOMPARE(same.levels[0].working.scale, vc3d::openViewerLevels(opened, *cancelling).levels[0].working.scale);

        // Dataset (scale 2, translation 1) then multiscale (scale 2, translation 0.5): voxel j centred at 4j + 2.5
        // (the reverse order would give 4j + 2).
        const auto ordered = withShared("ordered.zarr", 2.0, 1.0,
                                        {{{"type", "scale"}, {"scale", {2.0, 2.0, 2.0}}},
                                         {{"type", "translation"}, {"translation", {0.5, 0.5, 0.5}}}});
        const auto placed = vc3d::openOverlayLevels(opened, *ordered, *base);
        const auto at = overlayIndex(placed.levels[0], {4 * 5 + 2.5, 4 * 6 + 2.5, 4 * 7 + 2.5});
        QCOMPARE(at[0], 5.0);
        QCOMPARE(at[1], 6.0);
        QCOMPARE(at[2], 7.0);
    }

    void overlayWithoutOrWithSameMetadataIsUnchanged()
    {
        QTemporaryDir directory;
        const std::filesystem::path root = directory.path().toStdString();
        vc3d::test::VolumeSpec spec;
        spec.numLevels = 2;
        auto base = vc3d::test::createVolume(root / "ct.zarr", spec);
        auto plain = vc3d::test::createVolume(root / "plain.zarr", spec);  // no OME metadata at all
        auto same = vc3d::test::createVolume(root / "same.zarr", spec);
        writeMultiscales(root / "ct.zarr", 2, 1.0, 0.0);
        writeMultiscales(root / "same.zarr", 2, 1.0, 0.0);
        auto otherUnit = vc3d::test::createVolume(root / "um.zarr", spec);
        writeMultiscales(root / "um.zarr", 2, 4.0, 1.5, "micrometer");  // not comparable with unitless voxels

        OpenedVolumes opened;
        for (const auto& overlay : {plain, same, otherUnit}) {
            const auto placed = vc3d::openOverlayLevels(opened, *overlay, *base);
            const auto before = vc3d::openViewerLevels(opened, *overlay);
            QCOMPARE(placed.count(), before.count());
            for (int level = 0; level < placed.count(); ++level) {
                QCOMPARE(placed.levels[level].working.scale, before.levels[level].working.scale);
                QCOMPARE(placed.levels[level].working.offset, before.levels[level].working.offset);
                QCOMPARE(placed.levels[level].array, before.levels[level].array);
            }
        }
        auto coarse = vc3d::test::createVolume(root / "coarse.zarr", spec);
        writeMultiscales(root / "coarse.zarr", 2, 4.0, 1.5);
        auto attributes = nlohmann::json::parse(std::ifstream(root / "coarse.zarr" / ".zattrs"));
        attributes["multiscales"][0]["axes"] = {"z", "y", "x"};
        std::ofstream(root / "coarse.zarr" / ".zattrs") << attributes.dump();
        const auto placed = vc3d::openOverlayLevels(opened, *plain, *coarse);
        QCOMPARE(placed.levels[0].working.scale, vc3d::openViewerLevels(opened, *plain).levels[0].working.scale);
        QCOMPARE(placed.levels[0].working.offset, vc3d::openViewerLevels(opened, *plain).levels[0].working.offset);
    }
};

QTEST_GUILESS_MAIN(OverlayPlacementTest)
#include "test_overlay_placement.moc"
