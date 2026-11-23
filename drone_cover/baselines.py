"""Naive comparison heuristics for experiment E3. Each returns a tour count."""

from collections.abc import Sequence
from itertools import combinations, pairwise

from .geometry import dist, is_reachable, validate_instance
from .greedy import greedy_cover
from .models import EPS, Depot, Instance, Segment


def _axis_cells(
    depots: Sequence[Depot], lo: float, hi: float
) -> list[tuple[float, float, Depot]]:
    """Partition [lo, hi] into intervals on which one depot is nearest.

    d_i(x)² − x² = −2·x_i·x + x_i² + h_i² is linear in x, so two depots tie at
    a single point; between consecutive ties the nearest depot is constant.
    O(k³), which is fine for a baseline.
    """
    cuts = {lo, hi}
    for a, b in combinations(depots, 2):
        if a.x != b.x:
            x = ((b.x**2 + b.h**2) - (a.x**2 + a.h**2)) / (2 * (b.x - a.x))
            if lo < x < hi:
                cuts.add(x)
    points = sorted(cuts)
    cells: list[tuple[float, float, Depot]] = []
    for left, right in pairwise(points):
        mid = (left + right) / 2
        nearest = min(depots, key=lambda d: (dist(d, mid), d.id))
        if cells and cells[-1][2].id == nearest.id:
            cells[-1] = (cells[-1][0], right, nearest)
        else:
            cells.append((left, right, nearest))
    return cells


def nearest_depot_count(instance: Instance) -> int:
    """Voronoi baseline: each depot serves the part of the axis nearest to it.

    Pieces of segments shorter than EPS after clipping are dropped.
    """
    validate_instance(instance)
    segs = instance.segments
    if not segs:
        return 0
    total = 0
    for left, right, depot in _axis_cells(instance.depots, segs[0].xl, segs[-1].xr):
        clipped = tuple(
            Segment(max(s.xl, left), min(s.xr, right))
            for s in segs
            if min(s.xr, right) - max(s.xl, left) > EPS
        )
        if clipped:
            tours, _, _ = greedy_cover(depot, clipped, instance.L)
            total += len(tours)
    return total


def best_single_depot_count(instance: Instance) -> int | None:
    """Assign each whole segment to the depot closest to its midpoint.

    Only depots that reach the entire segment are candidates (reach is
    convex, so both ends suffice). Returns None if some segment has no such
    depot, i.e. the baseline is not applicable to this instance.
    """
    L = instance.L
    by_depot: dict[int, list[Segment]] = {}
    for seg in instance.segments:
        mid = (seg.xl + seg.xr) / 2
        candidates = [
            d
            for d in instance.depots
            if is_reachable(d, seg.xl, L) and is_reachable(d, seg.xr, L)
        ]
        if not candidates:
            return None
        best = min(candidates, key=lambda d: (dist(d, mid), d.id))
        by_depot.setdefault(best.id, []).append(seg)
    depot_by_id = {d.id: d for d in instance.depots}
    total = 0
    for depot_id, segs in by_depot.items():
        tours, _, _ = greedy_cover(depot_by_id[depot_id], tuple(segs), L)
        total += len(tours)
    return total
