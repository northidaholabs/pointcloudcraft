#!/usr/bin/env python3
"""Deterministic standalone Python reference generator for `bev_golden_fixture.json`.

Implements the 10 cm BEV voxelization, multi-block ground-level estimation, percentile
intensity scaling, and 23/24-channel formulas in pure Python so
`crates/pcc-core/src/native_extract.rs::bev_golden_fixture_channel_parity` verifies
channel-by-channel numerical parity on every `cargo test` without local workstation paths.
Cross-repo parity against `corridor/bev.py` is validated via `pcc-features-py` in the
training repo.
"""
import json
import math
from collections import defaultdict
from pathlib import Path

CELL = 0.10
BLOCK = 10
LOW_SHARE = 0.25
GROUND_REACH = 0.5
GROUND_BELOW_REACH = 0.6
BLOCK_DROP_REACH = 0.6
VOXEL_LOW_REACH = 0.6
MIN_BLOCK_COLS = 8
OWN_REACH = 1.0
TILE = 256
STRIDE = 192
MARGIN = (TILE - STRIDE) // 2
BANDS = [(0.5, 1.5), (1.5, 3.0), (3.0, 6.0), (6.0, 10.0)]
FEATURE_SPEC_HASH = "21f350574f859312a2b6ba8806c774ee4e35ab3b645107b2ed7f9d11e14ef6c5"


def cell_index(v: float) -> int:
    return math.floor(v / CELL)


def percentile_sorted(vals, pct):
    pos = (pct / 100.0) * (len(vals) - 1)
    lo = math.floor(pos)
    hi = math.ceil(pos)
    frac = pos - lo
    return vals[lo] * (1.0 - frac) + vals[hi] * frac


def scale_intensity(values, mask, pct, fallback):
    sample = sorted(v for v, m in zip(values, mask) if m and v > 0.0 and math.isfinite(v))
    if len(sample) < 32:
        return fallback
    s = percentile_sorted(sample, pct)
    return s if s > 0.0 else fallback


def inspect_intensity_continuity(values):
    pos = sorted(v for v in values if math.isfinite(v) and v > 0.0)
    if len(pos) < 5:
        return False
    uniq = len(set(pos))
    if percentile_sorted(pos, 95.0) <= percentile_sorted(pos, 5.0):
        return False
    return uniq > 4


def compute_level(origin, ix, iy, xyz):
    nc = len(ix)
    ox_blk = origin[0] // BLOCK
    oy_blk = origin[1] // BLOCK
    groups = defaultdict(list)
    col_b = []
    for c in range(nc):
        bx = (ix[c] + origin[0]) // BLOCK - ox_blk + 1
        by = (iy[c] + origin[1]) // BLOCK - oy_blk + 1
        col_b.append((bx, by))
        groups[(bx, by)].append(xyz[c][2])
    blocks = sorted(groups.keys())
    low = {}
    dense = {}
    for b in blocks:
        zs = sorted(groups[b])
        off = min(int(len(zs) * LOW_SHARE), len(zs) - 1)
        low[b] = zs[off]
        dense[b] = len(zs) >= MIN_BLOCK_COLS
    use_dense = any(dense.values())
    block_level = {}
    for bx, by in blocks:
        nbr = []
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                nb = (bx + dx, by + dy)
                if nb in low and (not use_dense or dense[nb]):
                    nbr.append(low[nb])
        nbr.sort()
        around = nbr[1] if len(nbr) >= 3 else (nbr[0] if nbr else low[(bx, by)])
        lb = low[(bx, by)]
        block_level[(bx, by)] = lb if (around - BLOCK_DROP_REACH <= lb <= around + OWN_REACH) else around
    return [block_level[b] for b in col_b]


def build_scene(points):
    min_x = min(p["x"] for p in points)
    min_y = min(p["y"] for p in points)
    min_z = min(p["z"] for p in points)
    origin = [cell_index(min_x) - 1, cell_index(min_y) - 1, cell_index(min_z) - 1]
    ox_m, oy_m, oz_m = [o * CELL for o in origin]

    vmap = {}
    for p in points:
        ix = cell_index(p["x"]) - origin[0]
        iy = cell_index(p["y"]) - origin[1]
        iz = cell_index(p["z"]) - origin[2]
        lx, ly, lz = p["x"] - ox_m, p["y"] - oy_m, p["z"] - oz_m
        inten = p["intensity"]
        r, g, b = p["rgb"] if p["rgb"] is not None else (0.0, 0.0, 0.0)
        key = (ix, iy, iz)
        if key not in vmap:
            vmap[key] = [1.0, lx, ly, lz, inten, lz * lz, inten, float(r), float(g), float(b)]
        else:
            v = vmap[key]
            v[0] += 1.0
            v[1] += lx
            v[2] += ly
            v[3] += lz
            v[4] += inten
            v[5] += lz * lz
            if inten > v[6]:
                v[6] = inten
            v[7] += float(r)
            v[8] += float(g)
            v[9] += float(b)

    keys = sorted(vmap.keys())
    vix = [k[0] for k in keys]
    viy = [k[1] for k in keys]
    viz = [k[2] for k in keys]
    vals = [vmap[k] for k in keys]
    vn = [v[0] for v in vals]
    vsx = [v[1] for v in vals]
    vsy = [v[2] for v in vals]
    vsz = [v[3] for v in vals]
    vsi = [v[4] for v in vals]
    vszz = [v[5] for v in vals]
    vtop = [v[6] for v in vals]
    vsr = [v[7] for v in vals]
    vsg = [v[8] for v in vals]
    vsb = [v[9] for v in vals]

    first = [i for i in range(len(keys)) if i == 0 or vix[i] != vix[i - 1] or viy[i] != viy[i - 1]]
    nc = len(first)
    last = [first[c + 1] if c + 1 < nc else len(keys) for c in range(nc)]
    cix = [vix[i] for i in first]
    ciy = [viy[i] for i in first]

    def populate(low_idx):
        xyz, inten, rough, nvec, rgb, rgb_valid = [], [], [], [], [], []
        for c in range(nc):
            lo = low_idx[c]
            lo_iz = viz[lo]
            sec = min(lo + 1, len(keys) - 1)
            joined = sec < last[c] and viz[sec] == lo_iz + 1
            ex = 1.0 if joined else 0.0
            n = vn[lo] + ex * vn[sec]
            sx = vsx[lo] + ex * vsx[sec]
            sy = vsy[lo] + ex * vsy[sec]
            sz = vsz[lo] + ex * vsz[sec]
            si = vsi[lo] + ex * vsi[sec]
            szz = vszz[lo] + ex * vszz[sec]
            mz = sz / n
            nvec.append(n)
            xyz.append([sx / n + ox_m, sy / n + oy_m, mz + oz_m])
            inten.append(si / n)
            rough.append(math.sqrt(max(0.0, szz / n - mz * mz)))
            r = (vsr[lo] + ex * vsr[sec]) / n
            g = (vsg[lo] + ex * vsg[sec]) / n
            b = (vsb[lo] + ex * vsb[sec]) / n
            rgb_valid.append(r > 0.0 or g > 0.0 or b > 0.0)
            rgb.append([r, g, b])
        return xyz, inten, rough, nvec, rgb, rgb_valid

    low_idx = list(first)
    xyz, inten, rough, nvec, rgb, rgb_valid = populate(low_idx)
    coarse = compute_level(origin, cix, ciy, xyz)
    advanced = False
    for c in range(nc):
        if xyz[c][2] < coarse[c] - VOXEL_LOW_REACH:
            want_iz = max(0, math.ceil(((coarse[c] - VOXEL_LOW_REACH) / CELL) - origin[2]))
            for cand in range(first[c] + 1, last[c]):
                if viz[cand] >= want_iz:
                    if (viz[cand] + origin[2]) * CELL <= coarse[c] + GROUND_REACH:
                        low_idx[c] = cand
                        advanced = True
                    break
    if advanced:
        xyz, inten, rough, nvec, rgb, rgb_valid = populate(low_idx)

    level = compute_level(origin, cix, ciy, xyz)
    ground = [level[c] - GROUND_BELOW_REACH <= xyz[c][2] <= level[c] + GROUND_REACH for c in range(nc)]
    above = [0.0] * len(keys)
    for c in range(nc):
        for v in range(first[c], last[c]):
            above[v] = (viz[v] + origin[2]) * CELL - level[c]

    tiles = set()
    for c in range(nc):
        ax = cix[c] + origin[0]
        ay = ciy[c] + origin[1]
        tiles.add(((ax - MARGIN) // STRIDE, (ay - MARGIN) // STRIDE))

    return {
        "origin": origin,
        "first": first,
        "last": last,
        "cix": cix,
        "ciy": ciy,
        "xyz": xyz,
        "intensity": inten,
        "rough": rough,
        "n": nvec,
        "rgb": rgb,
        "rgb_valid": rgb_valid,
        "level": level,
        "ground": ground,
        "above": above,
        "vtop": vtop,
        "tile_count": len(tiles),
    }


def build_channels(scene, include_rgb=True, include_phys=True, include_intensity_mask=False):
    nc = len(scene["cix"])
    n_ch = 15 + (4 if include_rgb else 0) + (4 if include_phys else 0) + (1 if include_intensity_mask else 0)
    g_scale = scale_intensity(scene["intensity"], scene["ground"], 50.0, 15.0) * 3.3
    above_mask = [a >= BANDS[0][0] for a in scene["above"]]
    s_scale = scale_intensity(scene["vtop"], above_mask, 99.5, 255.0)
    has_cont = inspect_intensity_continuity(scene["vtop"]) if include_intensity_mask else True

    rows = []
    for c in range(nc):
        row = [0.0] * n_ch
        is_g = scene["ground"][c]
        row[0] = 1.0 if is_g else 0.0
        row[1] = min(2.0, max(0.0, scene["intensity"][c] / g_scale)) if is_g else 0.0
        row[2] = min(1.5, max(-0.5, scene["xyz"][c][2] - scene["level"][c]))
        row[3] = min(2.0, max(0.0, scene["rough"][c] * 20.0))
        row[4] = math.log(scene["n"][c] + 1.0) / 4.0
        row[5] = 0.0 if is_g else 1.0

        bcnt = [0, 0, 0, 0]
        btop = [0.0, 0.0, 0.0, 0.0]
        max_above = -math.inf
        curb_cnt = 0
        curb_max_z = 0.0
        above_zmin = math.inf
        sign_cnt = 0
        sign_sum = 0.0
        for v in range(scene["first"][c], scene["last"][c]):
            a = scene["above"][v]
            top = scene["vtop"][v]
            if a > max_above:
                max_above = a
            for bi, (lo, hi) in enumerate(BANDS):
                if lo <= a < hi:
                    bcnt[bi] += 1
                    if top > btop[bi]:
                        btop[bi] = top
            if include_phys:
                if 0.05 <= a < 0.50:
                    curb_cnt += 1
                if a < 0.50:
                    curb_max_z = max(curb_max_z, max(0.0, a))
                if a >= 0.50 and a < above_zmin:
                    above_zmin = a
                if 1.5 <= a < 4.5:
                    sign_cnt += 1
                    sign_sum += top

        for bi, (lo, hi) in enumerate(BANDS):
            row[6 + 2 * bi] = bcnt[bi] / ((hi - lo) / CELL)
            row[6 + 2 * bi + 1] = min(1.0, max(0.0, btop[bi] / s_scale))
        row[14] = min(10.0, max(0.0, max_above)) / 10.0

        off = 15
        if include_rgb:
            if scene["rgb_valid"][c]:
                r, g, b = scene["rgb"][c]
                row[off] = min(1.0, max(0.0, r))
                row[off + 1] = min(1.0, max(0.0, g))
                row[off + 2] = min(1.0, max(0.0, b))
                row[off + 3] = 1.0
            off += 4
        phys_off = off
        if include_phys:
            row[off] = min(2.0, max(0.0, curb_cnt / ((0.50 - 0.05) / CELL)))
            row[off + 1] = min(1.0, max(0.0, curb_max_z / 0.50))
            row[off + 2] = min(1.0, max(0.0, above_zmin / 5.0)) if math.isfinite(above_zmin) else 0.0
            row[off + 3] = min(1.0, max(0.0, (sign_sum / sign_cnt) / s_scale)) if sign_cnt > 0 else 0.0
            off += 4
        if include_intensity_mask:
            if has_cont:
                row[off] = 1.0
            else:
                row[1] = 0.0
                for bi in range(4):
                    row[6 + 2 * bi + 1] = 0.0
                if include_phys:
                    row[phys_off + 3] = 0.0
                row[off] = 0.0
        rows.append([round(x, 6) for x in row])
    means = [round(sum(r[k] for r in rows) / nc, 6) for k in range(n_ch)]
    return rows, means


def main():
    pts = []
    # 8x8 road deck (64 columns) with varying continuous intensities & paint stripe at iy==4
    for ix in range(8):
        for iy in range(8):
            x = round(500_000.0 + ix * 0.10 + 0.05, 4)
            y = round(4_900_000.0 + iy * 0.10 + 0.05, 4)
            is_paint = iy == 4
            inten = float(210 + (ix * 5) % 40) if is_paint else float(35 + (ix * 13 + iy * 17) % 120)
            rgb = [0.0, 0.0, 0.0] if (ix == 0 and iy == 0) else (
                [0.9, 0.9, 0.85] if is_paint else [round(0.2 + ix * 0.05, 3), round(0.25 + iy * 0.04, 3), 0.3]
            )
            pts.append({"x": x, "y": y, "z": 100.0, "intensity": inten, "rgb": rgb})
            if ix % 3 == 0 and iy % 3 == 0:
                pts.append({"x": x, "y": y, "z": 100.04, "intensity": inten + 5.0, "rgb": rgb})

    # Curb returns in [0.05, 0.50) along iy == 1
    for ix in range(8):
        x = round(500_000.0 + ix * 0.10 + 0.05, 4)
        y = round(4_900_000.0 + 1 * 0.10 + 0.05, 4)
        pts.append({"x": x, "y": y, "z": 100.16, "intensity": 95.0 + ix * 3.0, "rgb": [0.4, 0.4, 0.4]})
        pts.append({"x": x, "y": y, "z": 100.34, "intensity": 105.0 + ix * 3.0, "rgb": [0.45, 0.45, 0.45]})

    # Two vertical pole/sign columns spanning all 4 height bands (42 above-ground voxels >= 32 for s_scale)
    pole_zs = (
        [0.6, 0.8, 1.0, 1.2, 1.4]
        + [1.6, 1.8, 2.0, 2.2, 2.5, 2.8]
        + [3.2, 3.6, 4.0, 4.4, 5.0, 5.5]
        + [6.2, 7.0, 8.0, 9.0]
    )
    for px in (5, 6):
        x = round(500_000.0 + px * 0.10 + 0.05, 4)
        y = round(4_900_000.0 + 6 * 0.10 + 0.05, 4)
        for idx, dz in enumerate(pole_zs):
            pts.append({
                "x": x,
                "y": y,
                "z": round(100.0 + dz, 4),
                "intensity": float(110 + (idx * 7 + px * 11) % 130),
                "rgb": [0.6, 0.55, 0.5],
            })

    # Below-ground multipath outlier at (2, 2, z=97.0) -> rejected by VOXEL_LOW_REACH
    pts.append({
        "x": 500_000.25,
        "y": 4_900_000.25,
        "z": 97.0,
        "intensity": 12.0,
        "rgb": [0.1, 0.1, 0.1],
    })

    # Non-ground isolated elevated point at (9, 2, z=102.0) -> exercises non_ground_flag
    pts.append({
        "x": 500_000.95,
        "y": 4_900_000.25,
        "z": 102.0,
        "intensity": 150.0,
        "rgb": [0.7, 0.7, 0.7],
    })

    # Additional 1 m blocks in a 3x3 neighborhood to exercise block-level neighbor logic:
    # - Dense neighbor block (bx+1, by) at z=100.0 (9 cols >= MIN_BLOCK_COLS)
    for ix in range(11, 14):
        for iy in range(2, 5):
            pts.append({
                "x": round(500_000.0 + ix * 0.10 + 0.05, 4),
                "y": round(4_900_000.0 + iy * 0.10 + 0.05, 4),
                "z": 100.0,
                "intensity": float(50 + (ix + iy) * 4),
                "rgb": [0.25, 0.25, 0.25],
            })
    # - Dense neighbor block (bx, by+1) at z=100.0 (9 cols)
    for ix in range(2, 5):
        for iy in range(11, 14):
            pts.append({
                "x": round(500_000.0 + ix * 0.10 + 0.05, 4),
                "y": round(4_900_000.0 + iy * 0.10 + 0.05, 4),
                "z": 100.0,
                "intensity": float(55 + (ix + iy) * 4),
                "rgb": [0.25, 0.25, 0.25],
            })
    # - Sparse sunken block (bx+1, by+1) with only 3 cols (< MIN_BLOCK_COLS) at z=98.5
    #   so dense-neighbor filtering and BLOCK_DROP_REACH replacement both fire!
    for ix in range(12, 15):
        pts.append({
            "x": round(500_000.0 + ix * 0.10 + 0.05, 4),
            "y": round(4_900_000.0 + 12 * 0.10 + 0.05, 4),
            "z": 98.5,
            "intensity": 40.0 + ix,
            "rgb": [0.15, 0.15, 0.15],
        })
    # - Second tile patch > 20 m away along +X so tile_count >= 2 (multi-tile partitioning)
    for ix in range(210, 214):
        for iy in range(2, 5):
            pts.append({
                "x": round(500_000.0 + ix * 0.10 + 0.05, 4),
                "y": round(4_900_000.0 + iy * 0.10 + 0.05, 4),
                "z": 100.05,
                "intensity": float(65 + (ix + iy) % 50),
                "rgb": [0.3, 0.3, 0.35],
            })

    scene = build_scene(pts)
    assert scene["tile_count"] >= 2, f"expected >= 2 tiles, got {scene['tile_count']}"
    above_voxels = sum(1 for a in scene["above"] if a >= BANDS[0][0])
    assert above_voxels >= 32, f"expected >= 32 above-ground voxels for s_scale, got {above_voxels}"

    rows23, mean23 = build_channels(scene, True, True, False)
    _, mean24_cont = build_channels(scene, True, True, True)

    bin_pts = [dict(p, intensity=(1.0 if i % 2 == 0 else 0.0)) for i, p in enumerate(pts)]
    bin_scene = build_scene(bin_pts)
    _, mean24_bin = build_channels(bin_scene, True, True, True)

    fixture = {
        "schema": "pcc-bev-golden/v1",
        "generator": "crates/pcc-core/tests/fixtures/generate_bev_golden.py",
        "feature_spec_hash": FEATURE_SPEC_HASH,
        "columns_count": len(scene["cix"]),
        "ground_columns_count": sum(1 for g in scene["ground"] if g),
        "above_ground_voxels_count": above_voxels,
        "tile_count": scene["tile_count"],
        "points": pts,
        "channel_mean_23": mean23,
        "channel_mean_24_continuous": mean24_cont,
        "channel_mean_24_binary": mean24_bin,
        "columns_23": rows23,
    }

    out = Path(__file__).resolve().parent / "bev_golden_fixture.json"
    out.write_text(json.dumps(fixture, separators=(",", ":")) + "\n")
    print(f"Wrote {out} ({out.stat().st_size} bytes), cols={fixture['columns_count']}, ground={fixture['ground_columns_count']}, above_voxels={above_voxels}")


if __name__ == "__main__":
    main()
