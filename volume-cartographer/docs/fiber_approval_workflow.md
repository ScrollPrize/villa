# Fiber approval workflow

Store format: `vc_object_store/docs/fiber-approval.md`. Solver: [fiber_map_scaffold_solve.md](fiber_map_scaffold_solve.md).

## Principle

- Approval is a layer on top of a fiber's stored geometry and normals; the fiber itself is never changed.
- Per aspect (geometry, normals) a stretch of the line is undefined, approved or broken.
- Stretch ends are arbitrary positions on the line (indices into the stored line points, with a fraction), not
  control points.
- Editing the fiber makes the layer stale where the line points changed; the rest stays valid.
- "Enable editing" in the line annotation asks first when the fiber carries approvals; cancel keeps it read only.

## Fiber approval window

- The line annotation window in approval mode. It is opened from the fiber map: a double-click on a row of the
  approval list, or "Open in fiber approval" in a fiber's context menu. Both need a selected solve.
- The baseline normals are the selected solve's normals for that fiber. Without them the window does not open.
- Normal points are normal-only control points of the window:
  - added by placing a control point, or by a Shift-drag in the cross view (which also sets the normal);
  - deleted like control points;
  - stored in the approval layer, never on the fiber.
- At most one normal point between two line points: setting one there replaces the one already in that segment.
- Shown normal = the solve's normal + correction. The correction is interpolated between normal points only;
  the fiber's own control points do not end it.
- A stretch is selected by its two ends; the two combo boxes set its geometry and normals state. The overview
  bar underlines approved geometry green and broken stretches amber and dims everything outside the selection.
- Every change is stored at once as a new generation of the layer, together with the normals shown.

## Cycle approval window

- A double-click on a cycle row of the approval list opens the whole cycle in one approval window, "Cycle
  Approval"; a double-click on one of its stretches still opens that stretch alone.
- The window is the fiber approval window. Its strips run along the cycle's stretches in the order the cycle runs:
  one fiber's stretch, 96 voxels of blank strip where that fiber is cut off, then the next fiber's stretch.
- A stretch is shown from 100 voxels before to 100 voxels after the cycle's relations on its fiber.
- The selected stretch is a range of the joined line, at first all of it. A state set on it is stored for every
  fiber it reaches, each on its own part; the combo boxes show one state, or nothing where the fibers differ.
- A normal point, a neighbour state or a deletion belongs to the fiber under it and is stored in that fiber's
  layer. A position in a gap belongs to no fiber and is refused.
- The cycle's relations are marked: the crossing's dropdown has a magenta frame and a fat magenta line to the
  crossing point, and keeps its place before other crossings where they would overlap. A map link of the cycle
  is a framed "link" mark without a dropdown.
- The fibers of the cycle are not marked as intersections on the strip: every one of them lies on it.
- Closing the window starts one solve if anything was changed on any of the fibers.

## Iterative annotation

- "Iterative annotation" in the solver dock walks the approval list stretch by stretch; pressing it again stops, as
  does "Stop iterative" in its window, which also closes the window. Closing the window otherwise (Esc) goes on.
- It opens the listed stretch with the highest cost per voxel of the selected solve, with the approvals as they
  are now, in the fiber approval window: the whole fiber, the stretch selected, as a double-click on its row opens it.
- The window marks the stretch's violated constraints as the cycle window marks a cycle's relations: the most
  expensive one and every one costing at least half of it. Continuation links lie on the fiber itself and are not
  marked. A constraint is a raw one - a crossing, a map link, an enclosure - not what the solve expanded it into
  (see Dock).
- The window opens on the start of the stretch, at the zoom the last window was left at; so does a stretch opened
  from the list.
- A Costs dock, above the Fibers 3D dock, lists the solve's cost and violated constraints (sign, winding,
  continuation) and the stretch's cost, cost per 1000 voxels and violated constraints the same way.
- The geometry dropdown is framed in the marks' colour until the selected stretch's geometry is approved: the
  geometry is always to be approved. The normals dropdown is framed too, until approved, when a sign constraint on
  the stretch is violated.
- A stretch that is done - its geometry approved, and its normals too where a sign constraint on it is violated -
  costs nothing: the list ranks it last and iterative annotation does not open it.
- Every crossing dropdown shows the crossing's winding cost in the solve (its sign bound not counted) when it is
  violated and not decided.
- While the window is open, a worker prepares the next stretch: it picks it and reads the solve's normals for it.
  The pick skips the stretch that is open (same fiber, overlapping arcs); earlier ones can come back.
- Closing the window opens the prepared stretch at once, one solve behind: a window that changed something has
  its approvals read back and solves again in the background (see Dock), and those feed the stretch after it.
- Whenever a newer solve is selected, the next stretch is prepared again from it.
- A stretch on a fiber the solve solved no normal for is not picked. A selected solve that is outdated is waited
  out. Iterative annotation ends when no stretch is left.

## Neighbour state of a crossing

- Every crossing of the open fiber with another fiber of the selected solve has a dropdown on the bar between
  the two strips, at the crossing's position: undefined, direct (the two fibers lie on neighbouring sheets) or
  distant (farther apart).
- A line runs from the dropdown to where the other fiber is in the crossing's cross-section of the strip: its
  offset across the strip there. A fiber on another sheet lies above or below the strip, not on the fiber.
- The cut views circle the other fiber's point of each crossing whose point lies near the cut (marked crossings in
  the marks' colour). The X there is something else: where a fiber passes through the strip itself, from the
  fibers as stored now; a crossing with a neighbour one sheet over has a circle but no X.
- Beside it the separation as the solve put it and as measured, "solved / measured", unsigned, in windings: 0.5
  is a direct neighbour, 1.5 one sheet over, 2.5 two; "?" where there is none. This is a display convention; it
  does not say which fiber lies outside. The solved one is reconstructed from the run's stored constraints of the
  crossing: the step the solve realized, the fractional target the split states, and the side of the crossing's
  sign bound.
- The state is about the distance only. Which fiber lies outside is never part of it: that comes from the
  normals. "sign ?" marks a crossing whose normals do not say it.
- A change is stored at once (`ext_fiber_constraint_approval`), whatever the geometry's state.
- Where two dropdowns would overlap, the earlier one is shown; zooming in separates them.

## Solver

- Approved normals: the stretch is used with the normals that were shown, as axes; which way they face is solved.
- A normal point outside an approved stretch fixes the axis at its one position.
- Broken (either aspect): the stretch is removed from all relations.
- Broken geometry also splits the fiber there: each part takes its own winding. The per-fiber result columns
  hold the longest part.
- Stale stretches and normal points are not used; the run counts them.
- Manual normals on the fiber's own control points are held as axes outside approved stretches.
- A crossing stated direct: its separation is that of a direct neighbour, whatever was measured. Without a
  known side it states nothing.
- A crossing stated distant: a measurement that also says "not direct" is kept as measured, split and weighted as
  before - an approximate separation is not made heavier. Otherwise the separation is dropped (how far is not
  known). In both cases the side's bound moves one sheet out.
- A direct neighbour's separation is heavy (weight 10), never exact: nothing is held rigid.
- A neighbour state names the crossing by its identity, nothing else of it. An edit of either fiber extracts the
  pair again as new crossings, which carry no state yet.

## Before the solve

- The stretches approved for normals are faced first. Crossings between approved stretches carry the facing, so
  connected stretches are one object; its sign is the one that agrees best with the full volume's signed normals.
- Approved normals that contradict each other around a loop fail the solve with a message naming the crossing.
- The fiber normals are traced out from the approved stretches. Between two stretches that face opposite ways
  the half turn is spread evenly over the gap.
- A fiber may break: continuation links (same winding, weight 10) lie at the ends of every approved stretch and
  about every 2,000 voxels between them, between constraints. An approved stretch never breaks.
- Sign constraints weigh 3, and 30 where an anchor lies on a stretch approved for normals.

## Dock

- One solver profile, "default scaffold".
- The solve list is sorted newest on top. Selecting a solve shows it and updates the map.
- A solve that finishes is selected.
- Closing the approval window with changes solves again; while a solve runs, once it has finished.
- The approval list holds stretches only. A stretch is not part of a solve: the list is derived from what the
  selected solve left violated and from what is approved now, so an approval changes it at once and a solve only
  changes the costs.
- A stretch ties constraints together (an approval at one constraint alone says nothing): from a violated
  constraint to at least one other constraint of the fiber, at least 500 voxels, 100 voxels past its outer
  constraints; close constraints are covered by one stretch. Its cost is every violated constraint on it.
- Constraints are counted and costed as raw constraints. The solve expands a crossing into its sign bound and its
  separation, and a fractional separation into the two whole windings around it, each with a share of the weight;
  its stored constraints name the crossing (or the map link) they came from, and the list joins them into one
  constraint with their summed cost. A stored constraint that names neither is an error.
- A crossing with a neighbour state is decided: its cost is left out of the list, the stretches, iterative
  annotation and the window's cost line.
- An approved stretch is fixed: it is listed exactly as approved and never cut or shifted. New stretches lie
  between approved ones and reach at most 100 voxels into one.
- Columns: geometry and normals approved, approved w. (crossings with an approved winding distance, of all), violated winding constraints
  of all, violated sign constraints of all, broken continuation links of all (each as X/Y), where, cost, cost per 1000 voxels, length, fiber.
- A stretch opens with its exact ends (double-click, or "Open this stretch" in the window's context menu).
