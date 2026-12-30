"""Fit C31 from the training partition of the historical M5 Pro route capture.

Only uses numeric trees, expert IDs and pass timings. No target, drafter, GPU,
benchmark runner, prompt text or validation projects are needed.
"""
import argparse
import itertools
import json
from pathlib import Path

import numpy as np


SRC = Path(__file__).resolve().parents[2] / "crates/uzu-engine/src"
TRAIN = 32  # r0..r31 in COST.md. r32..r39 are reserved.
FIXED_MS, ROW_MS = 17.2, 0.775  # spine30/NOTES.md: 0.75-0.80 ms per live row
BITS = 1 << np.arange(8)
PRIOR = np.array([0, -.35, -.8, -.75, -.75, -.85, -.45])


def batch(records):
    trees, routes = map(np.asarray, zip(*records))
    n = len(trees)
    ids, parent, depth, q, hit = trees.transpose(2, 0, 1)
    parent = parent.astype(int)
    depth = depth.astype(int)
    if not (np.all(parent[:, 0] == -1) and np.all(parent[:, 1:] >= 0)
            and np.all(parent[:, 1:] < np.arange(1, 8)) and np.all(hit[:, 0] == 1)):
        raise ValueError("invalid recorded trie")
    # Recover best-first ranks from stored local probabilities and the frozen
    # prior, not the accepted path. The original online intercepts are unknown.
    ii = np.arange(n)
    path = np.ones_like(q)
    for j in range(1, 8):
        p = parent[:, j]
        if not np.all(depth[:, j] == depth[ii, p] + 1):
            raise ValueError("inconsistent trie depth")
        prob = np.clip(q[:, j], 1e-6, 1 - 1e-6)
        logit = .7 * np.log(prob / (1 - prob)) + PRIOR[depth[:, j] - 1]
        path[:, j] = path[ii, p] / (1 + np.exp(-logit))
    order = np.argsort(-path, axis=1, kind="stable")
    rank = np.argsort(order, axis=1)
    parent[:, 0] = 0
    parent = rank[ii[:, None], parent]
    ids, parent, depth, hit = (x[ii[:, None], order] for x in (ids, parent, depth, hit))
    if not np.all(parent[:, 1:] < np.arange(1, 8)):
        raise ValueError("reconstructed child before parent")

    # Exact union size for all 256 subsets. For each (layer, expert), histogram
    # the 8-bit mask of rows using it. A subset pays iff its mask intersects.
    routes = routes.reshape(n, 40, 8, 9)
    if routes[..., 0].any() or routes[..., 1:].min() < 1 or routes.max() > 256:
        raise ValueError("invalid routed experts")
    users = np.zeros((n, 40, 257), np.uint8)
    for j in range(8):
        expert = routes[ii, :, order[:, j], 1:]
        users[ii[:, None, None], np.arange(40)[None, :, None], expert] |= 1 << j
    counts = np.stack([np.bincount(x.ravel(), minlength=256) for x in users])
    for j in range(8):
        v = counts.reshape(n, -1, 2, 1 << j)
        v[:, :, 1] += v[:, :, 0]
    blocks = counts[:, -1:] - counts[:, ::-1]
    if not np.all(blocks[:, BITS] == 320):
        raise ValueError("duplicate expert within a row")
    return ids, parent, depth, hit, blocks


def read(folder):
    parts, timing = [], []
    with (folder / "cost.routes").open("rb") as log, (folder / "cost.jsonl").open() as index:
        for task in range(TRAIN):
            row = json.loads(next(index))
            if row["task"] != f"r{task}" or row["passes"] <= 0:
                raise ValueError("unexpected route capture training partition")
            log.seek(row["begin"])
            part = batch([json.loads(log.readline()) for _ in range(row["passes"])])
            if log.tell() != row["end"]:
                raise ValueError("route capture byte range mismatch")
            parts.append(part)
            timing.append((part[-1][:, 255].mean(), 1000 * row["tokens"] / row["tps"] / row["passes"]))
    x, y = np.asarray(timing).T
    slope = np.dot(x - x.mean(), y - y.mean()) / np.dot(x - x.mean(), x - x.mean())
    if not 0 < slope < .02:
        raise ValueError("unexpected time per routed expert")
    # Timings are noisy and include work unrelated to expert loads. Shrink the
    # measured slope towards zero, not the row cost (which already includes MoE).
    return [np.concatenate(x) for x in zip(*parts)], .5 * slope


def fit_cost(ids, parent, depth, blocks, price):
    # Training examples are every legal prefix plus each observed frontier
    # edge, not just the winning child. No assumptions about unexecuted edges.
    table = []
    for n in range(1, 8):
        prefix = (1 << n) - 1
        live = parent[:, n:] < n
        prev = ids[:, None, :n] == ids[:, n:, None]
        peer = depth[:, None, :n] == depth[:, n:, None]
        sib = peer & (parent[:, None, :n] == parent[:, n:, None])
        kind = np.select([(prev & peer).any(2), prev.any(2), sib.any(2), peer.any(2)],
                         [4, 3, 2, 1], default=0)
        extra = blocks[:, prefix | BITS[n:]] - blocks[:, prefix:prefix+1]
        mean = extra[:, 0].mean()
        count = np.bincount(kind[live], minlength=5)
        sums = np.bincount(kind[live], weights=extra[live], minlength=5)
        # Shrink rare sibling/depth cells toward the broader repeat class.
        prior = np.where(np.arange(5) >= 3,
                         (sums[3:].sum() + 16 * mean) / (count[3:].sum() + 16),
                         (sums[:3].sum() + 16 * mean) / (count[:3].sum() + 16))
        predicted = (sums + 32 * prior) / (count + 32)
        table.append(ROW_MS + price * (predicted - mean))
    return np.array(table)


def fit_masks(parent, hit, blocks, price):
    # Offline oracle: greedily cover complementary states with two one-leaf
    # and two two-leaf cores. Deployment refills the holes, never just prunes.
    internal = np.bitwise_or.reduce(BITS[parent], axis=1)
    masks = []
    for removed in (1, 2):
        choices = [255 ^ sum(BITS[j] for j in drop)
                   for drop in itertools.combinations(range(7, 1, -1), removed)]
        base = hit.sum(1) / (FIXED_MS + 8 * ROW_MS)
        values = []
        for mask in choices:
            legal = (internal & ~mask) == 0
            union = blocks[:, mask] - blocks[:, 255]
            ms = FIXED_MS + (8 - removed) * ROW_MS + price * (union - union.mean())
            values.append(np.where(legal, hit[:, (BITS & mask) != 0].sum(1) / ms, 0.))
        for _ in range(2):
            gains = [np.maximum(value - base, 0.).sum() for value in values]
            best = int(np.argmax(gains))
            masks.append(choices.pop(best))
            base = np.maximum(base, values.pop(best))
    return masks


def emit(table, masks, check):
    if not (np.isfinite(table).all() and (table > 0).all() and (table < 2).all()):
        raise ValueError("unsafe cost prediction")
    note = "// Generated by scripts/dspine2/fit_c31.py from r0..r31. Milliseconds per added row.\n"
    mask_list = ", ".join(f"0x{m:02x}" for m in masks)
    rows = [", ".join(f"{v:.6f}" for v in row) for row in table]
    rust = (note + f"const CORES: [u32; 4] = [{mask_list}];\n"
            + "const MS: [[f32; 5]; 7] = [\n" + "".join(f"    [{r}],\n" for r in rows) + "];\n")
    metal = (note + f"constant constexpr uint CORES[4] = {{{mask_list}}};\n"
             + "constant constexpr float MS[7][5] = {\n"
             + "".join("  {" + r.replace(", ", "f, ") + "f},\n" for r in rows) + "};\n")
    for path, body in [(SRC / "backends/cpu/kernel/dflash2_selector/c31_weights.rs", rust),
                       (SRC / "backends/metal/kernel/common/c31_weights.h", metal)]:
        if check:
            if path.read_text() != body:
                raise ValueError(f"stale profile: {path}")
        else:
            path.write_text(body)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("capture", type=Path, help="directory containing cost.jsonl and cost.routes")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    (ids, parent, depth, hit, blocks), price = read(args.capture)
    emit(fit_cost(ids, parent, depth, blocks, price), fit_masks(parent, hit, blocks, price), args.check)
    print(f"C31: {len(ids)} training trees from r0..r31, {price * 1000:.3f} us/block after shrinkage")
