# How the joint cut works

Assume each of K ordered sheets intersects each parallel ray exactly once. Depths are integers from 0 through D−1. At ray p define F(p,y) as the number of sheets at depth y or below in index order, including y. Thus F(p,−1)=0 and F(p,D−1)=K. Only D−1 counts are stored per ray.

Two inequalities encode order and spacing. F(y) ≤ F(y+1) makes counts nondecreasing. F(y)−F(y−g) ≤ 1 permits at most one crossing in any g consecutive samples. The box constraints include the bounds implied by the end counts. A gap along a ray is not a bound on closest 3D distance. These constraints make sense on patches with a consistent transverse direction. Split folds with multiple intersections into separate coordinate charts.

### Data term

For evidence costs C(p,y) shared by all layers, the sum at crossings equals

```text
K C(p,D−1) + sum_y [C(p,y) − C(p,y+1)] F(p,y)
```

This is a telescoping sum. It accommodates an arbitrary integer-valued detector profile, including several local minima. Optional terms add a linear cost and a nonnegative quadratic penalty toward an input count. Set matching lower and upper bounds to fix a verified count. Start with a feasible assignment.

### Geometry term

Each coupling charges a nonnegative integer weight times the absolute difference of its endpoint counts. Summing at the same thresholds on two rays gives the sum of absolute displacements of their ordered intersections. One way to see this is to count crossings of each threshold. Ordered matching forbids simultaneous transports in opposite directions across a threshold. By summing across thresholds, each unit of motion is counted exactly once.

### Stopping certificate

For each sign, compute the best simultaneous move of any subset of counts by one unit. At unequal counts an absolute-difference term has a linear change throughout a signed unit move, even when the counts become equal. At equal counts it charges once exactly when a cut separates the two nodes. Tight hard inequalities give directed implications. A bound can forbid a vertex move. A prohibitive capacity exceeds all possible unary savings. One minimum cut therefore tests every subset of one sign.

If neither sign can improve the energy, the feasible integer solution is globally optimal for this objective. For a proof, take any feasible target and decompose its change into positive and negative unit threshold sets. Every individual set move from the current point is feasible. A tight difference inequality is preserved by feasibility of the target, and a slack inequality tolerates a single unit. For each unary term the sum of the separate first differences is at most the change to the target by convexity. For each edge, all sets that change its endpoint difference move it in a single direction, so the same inequality holds for its absolute cost. Hence the total target change is at least the sum of nonnegative move costs. A strict decrease is impossible. If the iteration budget runs out before this check, the code returns `certified=False`.

The certificate concerns this discrete model only. It does not establish physical correctness, decipherment or uniqueness. Scores must be checked against the measured volume and, where available, independent sheet identities.

## What changes after a reviewer chooses one side

### Tight depth ranges

At a certified minimum, the empty unit move is optimal. The largest zero-cost unit move of the same sign is given by the largest source side of a minimum cut. Compute it by excluding every residual vertex that can reach an unsatisfied sink demand. Repeat for each direction separately, starting from the certified minimum. The decomposition in the proof above shows that the signed unit sets toward any other minimizer also cost zero. Thus the largest move simultaneously includes every still-needed coordinate in that direction. At most K successful steps are required in each direction. The two resulting count fields bound all optima componentwise. Converting cumulative counts back to depths reverses the order.

### Compact graph of all the choices

Use binary events only where the extremal counts differ. An event at ray p, depth y and level j says that count F(p,y) is at least j, or equivalently that the j-th crossing, counted from one, is at depth y or earlier.

* Ordered levels imply the lower levels. Monotonicity in depth implies the same event at the next depth. The gap constraint implies the preceding level g samples earlier.
* For linear and quadratic costs use the difference in value between levels j and j−1. An absolute difference between two counts is the sum of the disagreements of their level events. Fixed endpoints contribute a constant or a unary change. All implications have capacity greater than the maximum unary saving.
* Both the empty set and the full set minimize this reduced objective. The integer cut therefore matches every unit of terminal supply to terminal demand. The implementation checks that no imbalance remains. Under this flow, the excess cost of any cut over the optimum is exactly its outgoing residual capacity. A selection is optimal if and only if it is closed under the positive residual arcs.
* Collapse strongly connected components. Setting one component true forces its descendants true. Setting it false forces its ancestors false. Undecided components may all be false or all be true after propagation. Converting both choices back to heights yields tight updated limits. This represents a family of coupled sheets. A depth between the limits may still be impossible.

This uses standard threshold constructions for ordered labels and the residual characterization of minimum cuts. The implementation applies them to the optimal intervals of the cumulative sheet field and keeps editable decisions in scan coordinates.

### Secondary costs

Use `Choices.compile(problem, optimum)` and `graph.resolve(answers, scores)` for an optional secondary preference. The score array is an integer **cost** with the same shape as the original data cost. Each event has secondary increment `scores[p,y] - scores[p,y+1]`. Sum these increments inside each component and solve one cut on the implication graph for each extremum. One violated constraint costs more than every possible secondary gain. Reject any unsatisfied decision. Answers are inclusive integer intervals `(flat_ray_index, sheet_index, local_low, local_high)`, with zero-based indices and local depth coordinates. The standalone editor uses no secondary preference.

Tests generate small random problems, enumerate feasible ordered height assignments and compare the global value, extrema, complete solution family, further pins and lexicographic preferences. They include disconnected graphs, hard implications, cycles, exact ties, optional priors, large integer capacities, and a case where one decision affects several surfaces.

