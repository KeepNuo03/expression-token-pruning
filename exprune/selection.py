"""Token selection rules of the method (pure Python, no model code).

Stage 1 (after decoder block 8) builds a candidate pool P from single-query
attention scores over the full visual grid. Stage 2 (after block 16) picks the
final K tokens from P by greedy weighted spatial coverage.

All positions refer to the original row-major visual grid of size H x W.
Ties are broken by the smaller original position unless stated otherwise.
"""
import heapq
import math
import struct

GRID_CELLS = 6          # spatial partition used for quotas (6 x 6 cells)
STRIDE = 3              # protected stride grid: every third row and column
POOL_RATIO = 0.5 ** (1 / 3)
QUOTA_RATIO = 0.5       # quota reference budget of the candidate pool
RADIUS = 2              # coverage kernel support: 5 x 5 window
KERNEL_SCALE = 3.0      # kappa(i, j) = 1 - dist(i, j) / 3


# ---------------------------------------------------------------- spatial cells and quotas
def _half(value):
    """Round to IEEE half precision, as the model's FP16 grid arithmetic does."""
    return struct.unpack('e', struct.pack('e', value))[0]


def cell_ids(height, width, grid=GRID_CELLS):
    """Cell index (0 .. grid*grid-1) of every grid position."""
    xs = [min(grid - 1, int(_half(_half(x / max(width - 1, 1)) * grid))) for x in range(width)]
    ys = [min(grid - 1, int(_half(_half(y / max(height - 1, 1)) * grid))) for y in range(height)]
    return tuple(y * grid + x for y in ys for x in xs)


def cell_counts(positions, cells, size=GRID_CELLS ** 2):
    result = [0] * size
    for p in positions:
        result[cells[p]] += 1
    return result


def proportional_quota(populations, keep):
    """Largest-remainder allocation of `keep` slots in proportion to `populations`."""
    total = sum(populations)
    if not total:
        return [0] * len(populations)
    quota = [int(keep * n / total) for n in populations]
    fraction = [keep * n / total - int(keep * n / total) if n > quota[c] else -1.0
                for c, n in enumerate(populations)]
    remaining = keep - sum(quota)
    for c in sorted(range(len(quota)), key=lambda c: fraction[c], reverse=True):
        if not remaining:
            break
        if fraction[c] >= 0:
            quota[c] += 1
            remaining -= 1
    assert sum(quota) == keep
    return quota


def _ranked(scores):
    """Positions sorted by descending score, ties by smaller position."""
    return [p for _, p in sorted(zip(scores, range(len(scores))), key=lambda t: (-float(t[0]), t[1]))]


def top_per_cell(scores, cells, quota):
    """Highest-scoring positions inside each cell, `quota[c]` of them."""
    remaining = list(quota)
    chosen = []
    for p in _ranked(scores):
        if remaining[cells[p]]:
            chosen.append(p)
            remaining[cells[p]] -= 1
    assert not any(remaining)
    return set(chosen)


# ---------------------------------------------------------------- stage 1: candidate pool
def stride_grid(height, width, stride=STRIDE):
    return {y * width + x for y in range(0, height, stride) for x in range(0, width, stride)}


def repair_to_quota(scores, selected, protected, cells, quota):
    """Exchange the fewest tokens so every cell holds at least its quota.

    Missing slots are filled with the best unselected tokens of deficient cells;
    the same number of lowest-scoring, unprotected, newly-unneeded tokens are removed
    from cells above their quota. The pool size does not change.
    """
    selected = set(selected)
    present = cell_counts(selected, cells, len(quota))
    deficit = [max(0, q - a) for q, a in zip(quota, present)]
    needed = sum(deficit)
    ranked = _ranked(scores)
    added = set()
    for p in ranked:
        c = cells[p]
        if p not in selected and deficit[c]:
            selected.add(p); added.add(p); present[c] += 1; deficit[c] -= 1
    removed = 0
    for p in reversed(ranked):
        if removed == needed:
            break
        c = cells[p]
        if p in selected and p not in protected and p not in added and present[c] > quota[c]:
            selected.remove(p); present[c] -= 1; removed += 1
    assert removed == needed and not any(deficit)
    return selected


def candidate_pool(scores, height, width, native_topk):
    """Stage-1 pool P (sorted original positions).

    scores      : early attention score of each of the N = H*W visual tokens
    native_topk : indices of the floor(POOL_RATIO * N) highest scores, as returned
                  by torch.topk (passed in so tie handling follows the model run)

    P is the union of four sets:
      R  native top-k plus stride grid, repaired so each 6x6 cell meets its quota,
      S  the best tokens of every cell, proportional to cell size, |S| = |R|,
      G  the stride grid plus the globally best remaining tokens, |G| = |R u S|.
    """
    n = height * width
    cells = cell_ids(height, width)
    every = cell_counts(range(n), cells)
    protected = stride_grid(height, width)
    native = set(native_topk) | protected
    quota = proportional_quota(every, max(1, round(QUOTA_RATIO * n)))
    repaired = repair_to_quota(scores, native, protected, cells, quota)
    spatial = top_per_cell(scores, cells, proportional_quota(every, len(native)))
    buffer = repaired | spatial
    free = [p for p in _ranked(scores) if p not in protected]
    global_pool = set(free[:len(buffer) - len(protected)]) | protected
    return sorted(buffer | global_pool)


# ---------------------------------------------------------------- stage 2: coverage selection
def coverage_graph(positions, width):
    """Neighbors within the 5x5 window and their kernel weights kappa(i, j)."""
    lookup = {p: i for i, p in enumerate(positions)}
    edges = []
    for p in positions:
        y, x = divmod(p, width)
        local = []
        for dy in range(-RADIUS, RADIUS + 1):
            for dx in range(-RADIUS, RADIUS + 1):
                yy, xx = y + dy, x + dx
                if yy < 0 or not 0 <= xx < width:
                    continue
                j = lookup.get(yy * width + xx)
                if j is not None:
                    weight = 1 - math.sqrt(dx * dx + dy * dy) / KERNEL_SCALE
                    if weight > 0:
                        local.append((j, weight))
        edges.append(local)
    return edges


def coverage_select(scores, positions, keep, width):
    """Greedy maximization of F(A) = sum_i s_i max_{j in A} kappa(i, j).

    F is monotone submodular, so the greedy set is within 1 - 1/e of the optimum.
    Lazy evaluation recomputes a stale marginal gain before accepting it.
    Returns indices into `positions`, sorted by original position.
    """
    scores = [float(s) for s in scores]
    n = len(scores)
    assert 1 <= keep <= n
    edges = coverage_graph(positions, width)
    covered = [0.0] * n

    def gain(j):
        return math.fsum(scores[i] * max(0.0, w - covered[i]) for i, w in edges[j])

    heap = [(-gain(j), positions[j], j, 0) for j in range(n)]
    heapq.heapify(heap)
    chosen, used = [], set()
    while len(chosen) < keep:
        _, p, j, version = heapq.heappop(heap)
        if j in used:
            continue
        if version != len(chosen):
            heapq.heappush(heap, (-gain(j), p, j, len(chosen)))
            continue
        chosen.append(j); used.add(j)
        for i, w in edges[j]:
            covered[i] = max(covered[i], w)
    return sorted(chosen, key=lambda j: positions[j])


def topk_select(scores, positions, keep):
    """Ablation: independent top-K by score (stable, ties by position)."""
    order = sorted(range(len(scores)), key=lambda j: (-float(scores[j]), positions[j]))[:keep]
    return sorted(order, key=lambda j: positions[j])
