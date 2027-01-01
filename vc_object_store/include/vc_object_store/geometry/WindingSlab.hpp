#pragma once
// The winding field (WindingField.hpp) on a grid that follows the sheets.
//
// The base is a quad grid near the target sheet: first a section of a cylinder around the scroll axis fitted
// to the sheet's samples, then the sheet of the field solved on the slab over the base before. The slab is a stack
// of layers to either side of the base, each the one before moved a step along its own normals, taken over about
// two sheet spacings; where those run together on the inside of a bend the layer is rounded off, so the lines
// through the layers' nodes do not cross however thick the slab. Its coordinates are (column, row, height): the
// grid position times the node spacing, and the layer times the step between layers; between the nodes it is linear.
// The same field is then solved in these coordinates: its grid's two first axes run along the sheets and
// the third across them. Its nodes are those over the base where the sheet is taken to be (`valid`), as far to
// either side as the slab is thick, and the sheets lie flat in it; the samples elsewhere are left out.
#include "vc_object_store/geometry/WindingField.hpp"
#include "vc_object_store/geometry/LeftAsIs.hpp"
#include <array>
#include <functional>
#include <span>
#include <string>

namespace vc::geometry {

// The holes of a surface of `rows` x `columns` points: the points not placed (`valid` 0) that are not joined to its
// border over such points. `points`: how many; the rows and columns they span; `first`: one of them (-1: none).
struct WindingHoles {
    std::int64_t points = 0, first = -1, rows[2] = {-1, -1}, columns[2] = {-1, -1}, across = 0;
    // "<points> points not placed inside it, in rows ... columns ...; the first at row ..., column ...".
    std::string told() const;
};
WindingHoles windingSurfaceHoles(std::int64_t rows, std::int64_t columns, std::span<const std::uint8_t> valid);

struct WindingSlabOptions {
    double cell = 20;      // spacing of the base nodes, level-0 voxels
    int refine = 8;        // base nodes per cell of the start surface
    double thick = 0;      // the slab reaches this far to either side of the base, voxels; 0: as far as the samples do
    std::size_t workers = 32;
};

struct WindingSlab {
    int64_t rows = 0, columns = 0; // the base's nodes, the seed at its centre
    int64_t coarse = 1;           // base nodes per cell of the start surface
    double cell = 0;
    std::size_t workers = 1;      // threads of `surface`
    std::vector<double> xyz;      // the base: rows x columns x 3
    // The layers: 2*half + 1 of them, `rise` apart in height toward rising windings, the base the middle one.
    int64_t layers = 0, half = 0;
    double rise = 0;
    std::vector<double> stack;    // layers x rows x columns x 3
    // (layers - 1) x (rows - 1) x (columns - 1): the cells between two layers that could not be kept from
    // crossing; no point of the volume is in one
    std::vector<uint8_t> torn;
    // rows x columns: where the sheet is taken to be, between samples of winding 0 along a row or a column of the
    // base, or enclosed by such nodes
    std::vector<uint8_t> valid;
    WindingField field;           // in slab coordinates
    int64_t outside = 0;          // samples and bounds not in the slab, left out
    // The slab coordinates of p; false when p is not in the slab.
    bool locate(const Point& p, Point& slab) const;
    // The level-0 point at slab coordinates.
    Point place(const Point& slab) const;
    // The winding number and its level-0 gradient at p; false off the base or the field's nodes.
    bool sample(const Point& p, double& value, Point& gradient) const;
    // The sheet of winding `level` at the base nodes within `rowRadius` rows and `columnRadius` columns of the
    // centre: at the `valid` ones, or with `everywhere` at all the field reaches.
    WindingSurface surface(int64_t rowRadius, int64_t columnRadius, double level = 0, bool everywhere = false) const;
};

// A section of the circular cylinder around the scroll axis at the mean distance of `xyz`, points of one sheet, from it: a grid of
// 2*rowRadius + 1 rows along Z and 2*columnRadius + 1 columns around the axis (counter-clockwise seen along
// -Z), `step` apart, its centre at the angle and Z of `seed`. `relative` gives a point's X and Y from the axis at its Z.
WindingSurface cylinderSection(std::span<const double> xyz, const std::function<std::array<double,2>(const Point&)>& relative,
                               const Point& seed, double step, int64_t rowRadius, int64_t columnRadius);

// The weights of a fitted surface's cells: `shape` on what keeps them square (less lets them shear, which a sheet
// bent two ways at a place needs to be covered), and of their sizes: `soft` on the squared logarithm of a cell's area over the step's,
// `firm` more on what of it is past that of a cell with sides `band` of the step longer.
// `stall`: the fit ends once its energy has fallen by less than this share of itself over five steps.
// `stretch`, `pullLine`: the fit's steps (geometry/WindingSurfaceFitKernels.hpp, SurfaceFit).
// `edge` > 0 with `grow`: where a point comes that many cells of the field near to the end of its nodes, `grow` is
// given those points' places (x, y, z each) and adds nodes to the field in place; the fit goes on with them.
struct WindingSurfaceCells {
    double shape = 1, soft = .2, firm = 20, band = .1, stall = 3e-3; bool stretch = false, pullLine = true;
    double edge = 0; std::function<std::vector<std::int64_t>(const std::vector<double>&)> grow;
    // The points the field pulls (none: all), one per point, and their changes during the fit: SurfaceFit::active, activity.
    const std::vector<std::uint8_t>* active = nullptr;
    std::function<bool(const std::vector<double>&, std::vector<double>&)> activity;
};

// `start` with its points moved within it until its cells are squares of side `step`, as nearly as the sheet's
// shape lets them (the least symmetric Dirichlet energy). Its unplaced points are continued from the placed ones.
// With `field` instead: the points move freely in space, all together, to the least of one energy (Newton steps
// solved for all points at once): the cells' cost against squares of side `step` (`cells`: each cell holds its
// square shape firmly, and its size softly up to `band` of the step and firmly past it, so the surface a place of
// the sheet needs comes from many cells around, each a little, not from a few stretched ones), `pull`
// times the squared distance of each point from the level set `level` of the field (in steps: the field's difference
// to the level there, windings `spacing` apart), `bend` times the squared second differences of the points along
// the rows and columns (in steps), and `fold` times the folding of the quads beside each other: next to none for a
// turn up to a right angle, without bound where a quad lies folded over on the next. A sharp crease is free; a
// surface folded onto itself is not. `reach` > 0 (voxels): the pull lets go of a point farther than that from the
// level set, so where the level set has a shape that the grid cannot take without tearing or folding the points
// are left to the grid's shape, and are on the level set everywhere else. A point where the field has no nodes is not pulled: it goes with
// the points beside it. `onSheet`, when given, takes which points ended within half a step of the level set.
// `device` >= 0: that fit runs on the CUDA device. `held` (one per point, nonzero: held): those points stay where they
// are in `start` (placed ones), with the field or without; the others move around them.
// `report`, when given, takes the seconds of the evening on the sheet and of the fit, and the fit's Newton steps and
// conjugate gradient iterations.
// Of the Newton steps: taken whole, shortened by the line search, scaled as a whole to the limits, down the slope
// alone, not taken; `limited`: the mean share of the points the per-point limits held back.
struct WindingSurfaceFitReport {
    double evenSeconds = 0, fitSeconds = 0; std::int64_t steps = 0, iterations = 0;
    std::int64_t whole = 0, shortened = 0, scaled = 0, downhill = 0, missed = 0; double limited = 0;
    std::int64_t passes = 0, regionSteps = 0, regionTaken = 0;  // region passes, their tiles' steps, of those taken
    std::int64_t stretched = 0;  // steps taken longer than whole (WindingSurfaceCells::stretch)
    std::int64_t grown = 0;  // how often nodes were added to the field (WindingSurfaceCells::grow)
};
WindingSurface evenWindingSurface(const WindingSurface& start, double step, std::size_t workers,
                                  const WindingField* field = nullptr, double level = 0, double spacing = 0, double pull = 0,
                                  double bend = 0, double fold = 0, double reach = 0, const WindingSurfaceCells& cells = {},
                                  std::vector<std::uint8_t>* onSheet = nullptr, int device = -1, const std::vector<std::uint8_t>* held = nullptr,
                                  WindingSurfaceFitReport* report = nullptr, const std::vector<std::uint8_t>* slide = nullptr);

// `start` with `factor` points per cell, on the smooth (Catmull-Rom) surface through its points; its holes are
// closed and its unplaced points continued first.
WindingSurface refineWindingSurface(const WindingSurface& start, int factor);

// `surface` with all its points placed: the unplaced ones where the squared second differences along the rows and
// the columns are least, the placed ones kept (smooth across holes, straight on beyond the edges). Unlike closing and
// continuing point by point from the points placed before, this stays bounded however wide the gaps are. Throws if no
// point is placed.
WindingSurface filledWindingSurface(WindingSurface surface);

// The field of solveWindingField through the same samples and bounds, on the slab over `start`: the target
// sheet placed roughly, a grid of `slab.cell * slab.refine` spacing whose normals point to rising windings.
WindingSlab solveWindingSlab(std::span<const double> xyz, std::span<const double> value, std::span<const double> weight,
                             std::span<const double> boundXyz, std::span<const double> boundLow,
                             std::span<const double> boundHigh, std::span<const double> boundWeight,
                             const WindingSurface& start, const WindingSlabOptions& slab, const WindingFieldOptions& options);

// The band solve (the field on the volume's own grid in a band around one surface carried from coarse to fine): `stages`
// stages, each with half the cell of the one before down to `field.cell`, of `levels` levels. A stage solves the field
// over the nodes within `cells` of its cells of the surface (the first stage, with `firstBand` > 0: within that many
// voxels toward rising windings and `firstBandUnder` toward falling ones), then refines the surface twofold (but after
// the last) and fits it to the field's level set 0 (evenWindingSurface with `pull`, `bend`, `fold`, `reach` in cells
// and `surface` cell weights). The field's own terms: `bendChange`, `twist`, `twistFree`, `tolerance`.
// After the first stage the nodes follow the surface through the fit: where a point comes within two cells of the
// end of its field's nodes, the nodes missing within eight cells of those points are added to the field in place,
// as its continuation (growWindingField: no samples take part), and the fit goes on.
struct WindingBandOptions {
    int stages = 4, levels = 2;
    double cells = 4, firstBand = 0, firstBandUnder = 0;
    // After the first stage: the band is around the level set 0 of the stage before's field in place of the surface
    // (`levelBand`), so it is centred anew at every stage; with `joint` its `levels` are one system
    // (WindingFieldOptions::joint).
    bool levelBand = false, joint = false, movingGuide = false;  // movingGuide: WindingFieldOptions
    // > 0: the stages of a cell of at most `tileCell` refine only where the stage before left the surface off the sheet.
    // The surface is cut into tiles of `tile` voxels a side; a tile with a point farther than half a step from the
    // sheet is refined: the stage's field has nodes around those tiles only (the field before holds elsewhere,
    // WindingField::under), and in the stage's fit (of all points, against both fields as one) only the points of
    // those tiles and within `tileRing` voxels of them move freely; every other point moves within the surface alone
    // (evenWindingSurface's `slide`), so the grid still evens out across the whole surface.
    double tileCell = 16, tile = 512, tileRing = 256;
    // The stages of a cell of at most `fitStallCell` end their fits at `fitStall` in place of `surface.stall`: the last
    // stage's fit to where it has settled (the coarser ones only have to get near).
    double fitStallCell = 16, fitStall = 3e-5;
    // A pocket of a stage's field fails the stage only within this many windings of the sheet (WindingFieldOptions::pocketReach).
    double pocketReach = .5;
    // The change of the curvature (`bendChange`) only on the stages of a cell of at least `bendChangeCell`: the joined
    // levels need it, a single level with the coarser field held around it solves in a few iterations without.
    double bendChangeCell = 0;
    double bendChange = 3e-4, twist = .1, twistFree = 0, twistLesser = 0, tolerance = .1;
    double pull = .3, bend = 1, fold = 10, reach = 1;
    WindingSurfaceCells surface;
    // The wanted part of the sheet, for a surface with spare rows and columns around it: how far outside it a place
    // is, voxels (<= 0: in it). The surface's points outside it are not pulled to the sheet, have no field built
    // around them and no part in the tiles: they continue the surface by its own terms (spacing, bending, folding),
    // so that the surface covers the wanted part wherever the fit moves it along the sheet. A point that moves into
    // the part is pulled from there on, one that moves out of it by two of the stage's cells no longer is (looked at
    // every eighth step of a fit). Every point in the part has nodes of the field: one without is given them as the
    // points at their nodes' end are (growWindingField), in every stage.
    // Not a number: not known for that place (it does not change what the point is).
    std::function<double(const Point&)> outside;
    // The grid's own target, as shares of its rows and columns (0: the first, 1: the last): {first row, last row,
    // first column, last column}. The wanted part is what of the places in it (`outside`) is connected on the grid to
    // such places within the own target: near the centre the spare reaches around onto the part's own sheet again,
    // a second wrap of the grid at places in the part, cut off from the own target by the far side's places.
    std::array<double, 4> own{0., 1., 0., 1.};
};
// The surface's points in the part `outside` tells (WindingBandOptions::outside: <= 0; not a number: not in it) that
// are connected on the grid to such points within `own` (WindingBandOptions::own), and those they enclose on the grid:
// the part has no gaps (where the surface runs back across the part's outline, or a place is not known, points would
// be left out inside it).
std::vector<std::uint8_t> windingSurfacePart(const WindingSurface& surface, const std::function<double(const Point&)>& outside,
                                             std::array<double, 4> own, std::size_t workers);
// What a band stage hands its hooks: its field's cell, the surface's step after the fit, the field, the surface (with
// `held`: the points the fit keeps) and, after the fit, which points are on the sheet.
struct WindingBandStage {
    int stage = 0;
    double cell = 0, step = 0, solveSeconds = 0, fitSeconds = 0;  // fitSeconds: the refinement and the fit
    double refineSeconds = 0;
    WindingSurfaceFitReport fit;
    const WindingField* field = nullptr;
    WindingSurface* surface = nullptr;
    std::vector<std::uint8_t>* held = nullptr;
    const std::vector<std::uint8_t>* onSheet = nullptr;
    const std::vector<std::uint8_t>* active = nullptr;  // WindingBandOptions::outside: the points in the wanted part
};
struct WindingBandHooks {
    std::function<void(const WindingBandStage&)> refined;    // after the twofold refinement (not after the last stage)
    std::function<void(const WindingBandStage&)> hold;       // before the fit: may set held points (their place and mark)
    std::function<void(const WindingBandStage&)> fitted;     // after the fit
};
// The surface of the band solve from `start` (grid normals, columns x rows, toward rising windings), its step
// `step * 2^(stages - 1)`; `first`, when given, is the first stage's start sheet in place of `start`; `initial`, when
// given, the first stage's field before (WindingFieldOptions::before: it starts as that, and has nodes only where that
// has). The samples and bounds as solveWindingField's, on the box [low, high]. `field` (if given) receives the last
// stage's field.
WindingSurface solveWindingBand(std::span<const double> xyz, std::span<const double> value, std::span<const double> weight,
                                std::span<const double> boundXyz, std::span<const double> boundLow, std::span<const double> boundHigh,
                                std::span<const double> boundWeight, std::span<const double> normalXyz, std::span<const double> normal,
                                std::span<const double> normalWeight, const Point& low, const Point& high, const WindingSurface& start,
                                const WindingSurface* first, const WindingField* initial, double step, const WindingFieldOptions& fieldOptions,
                                const WindingBandOptions& band, const WindingBandHooks& hooks = {}, WindingField* field = nullptr);

// A surface in single precision (as tifxyz holds it): rows x columns x 3, and which points are placed.
// Its arrays leave new values as they come on a resize (LeftAsIs): whoever sizes them writes every value.
struct WindingSection { std::int64_t rows = 0, columns = 0; std::vector<float, LeftAsIs<float>> xyz; std::vector<std::uint8_t, LeftAsIs<std::uint8_t>> valid; };

// The parts at a surface's first and last rows that the fibers do not hold, cut off (their points no longer placed).
// `reach`: the support (windingFieldReach) of every `stride`-th point of the surface, `rows` x `columns` of them, not
// a number where the point is not placed. A point is unheld where its reach is over `limit` or it is not placed;
// unheld parts at most `close` of those points apart count as one. What of them is joined to the first row is cut,
// in every column down to the lowest row it reaches there (and at least as far as in the columns up to `smooth`
// away, so the new edge is even); likewise up from the last row. Unheld parts within the sheet stay.
// Returns the share of the surface's placed points that were cut.
double cutUnsupportedEnds(WindingSection& surface, std::span<const float> reach, std::int64_t rows, std::int64_t columns, std::int64_t stride,
                          double limit, std::int64_t close, std::int64_t smooth);

// Surfaces of one sheet that follow each other along it, each sharing a part of the sheet with the next at different
// places of their grids (each has slid along the sheet on its own), stitched and flattened: the result's points are
// `step` voxels apart on the sheet along its rows and columns. `first[k]`: the column of surface k that surface
// k + 1's column 0 is to be at (the layout's; where it really is, is found).
// A seam, per pair, over the layout's overlap and `pad` points beyond:
// - the shift: for every point of surface k the place of the same point of the sheet on surface k + 1: the least of
//   the squared distances of surface k's points to surface k + 1 at their shifted places (every point, up to the
//   surfaces' edges) and of the shift's first and second differences, so that it changes over `smooth` points and
//   more as the surfaces ask, over less only smoothly, and goes on evenly where the surfaces say nothing; all scales
//   are unknowns of one descent of `seamSteps` steps at `seamRate` points a step on the finest. The stitched surface takes surface k + 1 at the shift's median (whole points)
//   beyond the shared part; over the shared part's columns it goes from surface k's grid to surface k + 1's (a smooth
//   step of what the shift differs from its median by), and each of its points is the same point of the sheet on both.
// - the share of surface k + 1 in those points, on every `stride`-th point: the field of the least slope the going
//   over adds (the distance of the two surfaces times the change of the share), 0 where only surface k has points
//   and a margin around, 1 where only surface k + 1 has and a margin around: a surface's share is gone before its
//   points end, in every direction (winding_field::seamShare). Where an end of each lies within that margin of a
//   place, the stitched surface is cut there (no point around it); such a place away from the surfaces' ends is an error. Where one of
//   the two is unplaced the other's points stand.
// The flattening (geometry/WindingFlattenKernels.hpp): for every surface a map from the flat result's points to the
// surface's own grid is solved, on a grid of nodes `flatCell` points apart over the surface's part of the result
// (linear between them; at most 4). A map is the surface's affine map to the plane and a correction, the sum of a
// pyramid of grids that are all unknowns of one descent. The affine maps: by each surface's mean metric on the sheet,
// turned and moved to meet the surface before in the band where the stitched surface goes from one to the other,
// chained from the middle surface. The maps of neighbours are tied in those bands only, by the seam's shift there,
// and every map is its affine one from the surface's middle on. Between, a map starts as the affine one and is
// pulled to the seam's places in the band ever more (`flatSteps` steps at first, `flatRate`; more steps and a lower
// rate again where a quad closes on the way), its quads keeping their shape and its step changing little from node
// to node (`flatSmooth`: that weight against the shapes). The maps then stay, and where on
// the result every point of that common plane's grid with a point of the stitched surface lies is solved (a pyramid as
// well, all grids at once) for `flatSurfaceSteps` steps: its triangles get on the result the shape they have on the
// sheet itself, in steps. The result is read through that map backwards, and its size comes out of it. `flatRate`,
// `flatSurfaceRate`: an unknown's step at most, in node spacings of its grid, for the surfaces' maps and the result's
// (its nodes: the plane's points). A result's point is read from the surface whose it is, in a band from both where
// the two meet. `flatPiece` over 0 (points): the result's map is solved in pieces of that many columns of the plane, each
// `flatOverlap` columns into the one before, under grids with nodes `flatCoarse` points apart over the whole plane,
// `flatRounds` times (for planes too large for one descent over all points).
// `device` >= 0: seams and flattening run on that CUDA device, where the surfaces are put once.
struct WindingStitchOptions {
    std::int64_t stride = 4, pad = 128;
    int seamSteps = 300;
    double seamRate = .02, smooth = 16;
    int64_t seamGap = 64;    // points a seam's band stays off the part the next section shares with the one after it, by a path over the next section's points (the next seam's room; the section's map goes from one seam to the other over it)
    bool seamHoles = false;  // a seam line may cut samples away from the surfaces' ends (holes of the stitched surface): no error
    std::int64_t flatCell = 4, flatStart = 128;
    int flatSteps = 800, flatSurfaceSteps = 200;
    double flatRate = .01, flatSurfaceRate = .001, flatSmooth = 100;
    std::int64_t flatPiece = 0, flatOverlap = 256, flatCoarse = 4;
    int flatRounds = 1;
    // Where the flattening finds a seam's places closed or turned over (no map of the second surface has them), or
    // the pull leaves the second's map more than flatNear from them, those places are not held and the seam's samples
    // around them are cut (holes of the stitched surface, told per seam: WindingStitchSeam::turnedCut, farCut); false:
    // the first an error, the second tried again.
    bool flatCutSeam = true;
    // Other GPUs for the output's map's whole-frame arrays, read over the link between the GPUs (FlatOptions::spill).
    std::vector<int> flatSpill;
    // Stop after the memory plan of the flattening (told before the sections' maps; an array too large for its device is
    // an error there in any case).
    bool flatPlanOnly = false;
    int device = -1;
    // A folder of the seams' results (`fit_<key>.seam`: a seam's shift and distances; `line_<key>.seam`: also its line,
    // share and cuts), each keyed by what it is computed from (its surfaces' points, their overlap, the options and
    // the seam code's version, seamCacheVersion): a seam found there is read, not computed again; one computed is
    // written there. Empty: none.
    std::string seamCache;
    // A folder of the sections' maps (`maps_<key>.flat`, flattenSections' fit of them and the seams' samples it
    // cut), keyed by the seams' lines' keys (seamCache: needed) and the options the maps come of: found there they
    // are read, else written there once fitted. Of the same sections, seams and options alone. Empty: none.
    std::string flatMapCache;
    std::size_t workers = 32;
    std::function<void(const std::string&)> tell;
};
// A seam: the shift's median (rows, columns: points) and the most the shift differs from it; the shared part's columns
// (points); of its samples placed in the first surface, those placed in the second too; how far the two are apart
// there (voxels: median, 99th percentile, most) and where the share is between 0.05 and 0.95 (`atSeam`); over the
// rows, the columns the share takes from 0.05 to 0.95 (least, median, most); the most slope the going over adds
// (voxels per point); `left`: what the two surfaces' affine maps leave of the difference of their grids in the band
// where they meet (root mean square, flat points). `apartAt` (voxels; negative: not placed in both) and `shareAt`:
// per sample of the first surface from `firstColumn` on, `rows` x `columns`.
struct WindingStitchSeam {
    std::array<std::int64_t, 2> shift{}; std::array<double, 2> warp{};
    std::int64_t shared = 0; double matched = 0;
    std::array<double, 3> apart{}, atSeam{}, width{}; double slope = 0, left = 0;
    // The sample rows whose band (share between 0.05 and 0.95) has a sample a step or more apart: the line found no
    // band there in which the two surfaces are the same. Their share of the rows with a band, the first and the
    // last of them (rows of the first surface's grid; -1: none), and the most apart in such a band (voxels).
    double costly = 0; std::array<std::int64_t, 2> costlyRows{-1, -1}; double costlyMost = 0;
    // The samples cut where an end of each surface lay within the share's margin of a sample (no room there for a
    // surface's share to be gone before its points end): the stitched surface has no point around them; the samples
    // still so after the cuts (none), the first and last row with one (rows of the first surface's grid; -1: none).
    std::int64_t cut = 0, tight = 0; std::array<std::int64_t, 2> tightRows{-1, -1};
    // The samples cut where the seam's places on the second surface were closed or turned over, or left too far by
    // the pull (flatCutSeam).
    std::int64_t turnedCut = 0, farCut = 0;
    // Per sample of the shared part (rows x columns, from the first surface's column firstColumn): the distance between
    // the two surfaces (voxels; -1 the first alone, -2 the second alone, -3 neither, -4 an end of each), the second's
    // share, whether cut.
    std::int64_t rows = 0, columns = 0, firstColumn = 0; std::vector<float> apartAt, shareAt; std::vector<std::uint8_t> cutAt;
};
// A stage of the flattening: points between the nodes of the finest grids in use, those nodes (all surfaces');
// `surface`: the stage of the sheet itself; its steps. Before and after: `off`, the root mean square of what the
// lengths are off by (the surfaces' grids: squared lengths between nodes, in squared node spacings; the sheet:
// lengths between the result's points, in steps); `apart`, of how far neighbouring surfaces' maps are from each other
// in the seams' bands (grid points). Seconds. `unjoined`, of the sheet's stage: the result's points left out so that
// no quad of it spans a gap between two surfaces that do not overlap there.
struct WindingStitchStage { std::int64_t spacing = 0, nodes = 0; bool surface = false; int steps = 0; std::array<double, 2> off{}, apart{}; double seconds = 0; std::int64_t unjoined = 0; };
// The check of a surface's map where the result is read through it (the first surface's is the affine one, not
// checked): the corners of the map's quads in the seam's part and in the fitted part, how many of them are off
// (turned over or stretched by about 1.6 or more) and how many turned over; the result's rows and columns (before
// the flattening moves it) the corners off lie in, -1 without any.
struct WindingStitchMap { std::array<std::int64_t, 2> corners{}, off{}, turned{}, rows{-1, -1}, columns{-1, -1}; };
// `metric`: per surface, the squared flat length of a step along its rows, the product of the two, along its columns
// (by its affine map). Seconds: of the seams' fit, their lines, the affine maps and the start, the flattening.
struct WindingStitchReport {
    std::vector<WindingStitchSeam> seams; std::vector<std::array<double, 3>> metric; std::vector<WindingStitchStage> stages; std::vector<WindingStitchMap> maps;
    double fitSeconds = 0, lineSeconds = 0, placeSeconds = 0, flatSeconds = 0;
    std::int64_t fitsRead = 0, fitsComputed = 0, linesRead = 0, linesComputed = 0;  // WindingStitchOptions::seamCache
};
WindingSection stitchWindingSurfaces(const std::vector<const WindingSection*>& surfaces, const std::vector<std::int64_t>& first, double step,
                                     const WindingStitchOptions& options = {}, WindingStitchReport* report = nullptr);

}
