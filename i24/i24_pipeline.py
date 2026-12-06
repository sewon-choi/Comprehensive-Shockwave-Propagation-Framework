"""I-24 MOTION -> shockwave events -> detector x minute splitting labels.

Subcommands (run in this order):

  inspect  Print the structure of one day pickle (columns, dtypes, one row).
  convert  Cut one day into time windows in the repo's trajectory format
           (ID, time, dist_cntr, speed-kf, lane-kf, leader_id, follower_id; metres, m/s, 0.1 s).
  extract  Run the shockwave extraction (wave_extraction.py) on every window and write
           an event-node table plus the notebook's .npy outputs.
  label    Turn the event-node table into labels per (detector, minute) cell so they can be
           joined with the 60 s virtual-detector cache used in the PI-MDN-VAE experiments.

Example (Windows, one day):
  python i24\\i24_pipeline.py inspect D:\\2026-1\\I24\\11-30-2022-df.pkl
  python i24\\i24_pipeline.py convert D:\\2026-1\\I24\\11-30-2022-df.pkl --out D:\\2026-1\\I24_waves\\11-30 --direction -1
  python i24\\i24_pipeline.py extract D:\\2026-1\\I24_waves\\11-30
  python i24\\i24_pipeline.py label D:\\2026-1\\I24_waves\\11-30 --cache-csv <daily cache csv>
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter1d, median_filter

sys.path.insert(0, str(Path(__file__).resolve().parent))
from wave_extraction import ExtractionParams, extract_all_lanes  # noqa: E402

FT_TO_M = 0.3048
REPO_COLS = ["ID", "time", "dist_cntr", "speed-kf", "lane-kf", "leader_id", "follower_id"]


# ----------------------------------------------------------------------------
# loading
# ----------------------------------------------------------------------------
def load_day(path):
    obj = pd.read_pickle(path)
    if isinstance(obj, pd.DataFrame):
        return obj
    if isinstance(obj, (list, tuple)) and obj and isinstance(obj[0], dict):
        return pd.DataFrame(obj)
    raise TypeError(f"Unsupported pickle content: {type(obj)}")


def is_wide(df, t_col):
    v = df[t_col].iloc[0]
    return isinstance(v, (list, tuple, np.ndarray))


def cmd_inspect(a):
    df = load_day(a.pkl)
    print(f"rows: {len(df):,}  columns: {len(df.columns)}")
    print(df.dtypes.to_string())
    row = df.iloc[0]
    print("\nfirst row:")
    for c in df.columns:
        v = row[c]
        if isinstance(v, (list, tuple, np.ndarray)):
            arr = np.asarray(v)
            print(f"  {c}: array len={len(arr)} first={arr[:3].tolist()} last={arr[-3:].tolist()}")
        else:
            print(f"  {c}: {v!r}")
    for c in ("direction", "coarse_vehicle_class"):
        if c in df.columns:
            print(f"\n{c} counts:\n{df[c].value_counts().head(10).to_string()}")


# ----------------------------------------------------------------------------
# convert
# ----------------------------------------------------------------------------
def kmeans_1d(values, k, iters=100, seed=0):
    rng = np.random.default_rng(seed)
    c = np.sort(np.quantile(values, np.linspace(0.5 / k, 1 - 0.5 / k, k)))
    for _ in range(iters):
        lab = np.argmin(np.abs(values[:, None] - c[None, :]), axis=1)
        new = np.array([values[lab == j].mean() if np.any(lab == j) else c[j] for j in range(k)])
        if np.allclose(new, c):
            break
        c = new
    return np.sort(c)


def iter_trajectories(df, a):
    """Yield (id, t[s epoch], x[ft], y[ft]) arrays for each trajectory."""
    if is_wide(df, a.t_col):
        for idx, row in df.iterrows():
            vid = row[a.id_col] if a.id_col in df.columns else idx
            yield (str(vid), np.asarray(row[a.t_col], float), np.asarray(row[a.x_col], float),
                   np.asarray(row[a.y_col], float))
    else:
        for vid, g in df.groupby(a.id_col, sort=False):
            g = g.sort_values(a.t_col)
            yield (str(vid), g[a.t_col].to_numpy(float), g[a.x_col].to_numpy(float), g[a.y_col].to_numpy(float))


def cmd_convert(a):
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    df = load_day(a.pkl)
    print(f"loaded {len(df):,} rows from {a.pkl}")
    if a.direction is not None and "direction" in df.columns:
        df = df[df["direction"] == a.direction]
        print(f"direction {a.direction}: {len(df):,} rows")
    sign = -1.0 if (a.direction is not None and a.direction < 0) else 1.0

    # pass 1: resample to a common 0.1 s grid, collect lateral positions for lane centres
    dt = a.dt
    trajs = []
    y_pool = []
    rng = np.random.default_rng(0)
    for vid, t, x, y in iter_trajectories(df, a):
        ok = np.isfinite(t) & np.isfinite(x) & np.isfinite(y)
        t, x, y = t[ok], x[ok], y[ok]
        if len(t) < 3:
            continue
        o = np.argsort(t)
        t, x, y = t[o], x[o], y[o]
        k0, k1 = int(np.ceil(t[0] / dt)), int(np.floor(t[-1] / dt))
        if k1 - k0 < 2:
            continue
        kk = np.arange(k0, k1 + 1)
        tg = kk * dt
        xg = np.interp(tg, t, x)
        yg = np.interp(tg, t, y)
        if a.t_start_epoch is not None:
            keep = (tg >= a.t_start_epoch) & (tg < a.t_end_epoch)
            if keep.sum() < 3:
                continue
            kk, tg, xg, yg = kk[keep], tg[keep], xg[keep], yg[keep]
        if a.x_min_ft is not None:
            keep = (xg >= a.x_min_ft) & (xg <= a.x_max_ft)
            if keep.sum() < 3:
                continue
            kk, xg, yg = kk[keep], xg[keep], yg[keep]
        trajs.append((vid, kk.astype(np.int64), xg.astype(np.float64), yg.astype(np.float32)))
        if len(yg) > 50:
            y_pool.append(yg[rng.integers(0, len(yg), 50)])
        else:
            y_pool.append(yg)
    del df
    y_pool = np.concatenate(y_pool)
    centres = kmeans_1d(y_pool, a.n_lanes)
    print(f"{len(trajs):,} trajectories; lane centres (ft): {np.round(centres, 2).tolist()}")

    x_all_min = min(tr[2].min() for tr in trajs)
    x_all_max = max(tr[2].max() for tr in trajs)
    x_ref = x_all_max if sign < 0 else x_all_min  # dist_cntr = 0 at the upstream end
    k_min = min(tr[1][0] for tr in trajs)
    k_max = max(tr[1][-1] for tr in trajs)
    t_origin = float(np.floor(k_min * dt / 3600.0) * 3600.0)  # whole hour before the first sample

    # pass 2: per-vehicle derived columns
    rows = []
    for vid, kk, xg, yg in trajs:
        s = sign * (xg - x_ref) * FT_TO_M
        v = np.gradient(s) / dt
        if a.speed_sigma > 0 and len(v) > 3:
            v = gaussian_filter1d(v, a.speed_sigma)
        lane = np.argmin(np.abs(yg[:, None] - centres[None, :]), axis=1)
        if a.lane_filter > 1 and len(lane) > a.lane_filter:
            lane = median_filter(lane, size=a.lane_filter, mode="nearest")
        rows.append(pd.DataFrame({
            "ID": vid, "k": kk, "dist_cntr": np.round(s, 2), "speed-kf": np.maximum(v, 0.0),
            "lane-kf": lane + 1,
        }))
    data = pd.concat(rows, ignore_index=True)
    del rows, trajs
    data["time"] = np.round(data["k"] * dt - t_origin, 1)

    # windows with padding so that segments near window edges are extracted with context
    t0 = (k_min * dt - t_origin)
    t1 = (k_max * dt - t_origin)
    win, pad = a.window_s, a.pad_s
    starts = np.arange(np.floor(t0 / win) * win, t1, win)
    meta = {
        "source": str(a.pkl), "direction": a.direction, "sign": sign, "x_ref_ft": float(x_ref),
        "t_origin_epoch": t_origin, "dt": dt, "lane_centres_ft": centres.tolist(),
        "dist_max_m": float(abs(x_all_max - x_all_min) * FT_TO_M), "window_s": win, "pad_s": pad,
        "windows": [],
    }
    for ws in starts:
        lo, hi = ws - pad, ws + win + pad
        w = data[(data["time"] >= lo) & (data["time"] < hi)]
        if len(w) == 0:
            continue
        w = w.sort_values(["ID", "time"]).copy()
        w["leader_id"] = -1
        w["follower_id"] = -1
        name = f"win_{int(ws):06d}.pkl"
        w[REPO_COLS].to_pickle(out / name)
        meta["windows"].append({"file": name, "core_start": float(ws), "core_end": float(ws + win),
                                "min_t": float(lo), "max_t": float(hi), "rows": int(len(w))})
        print(f"  {name}: {len(w):,} rows")
    with open(out / "meta.json", "w") as f:
        json.dump(meta, f, indent=1)
    print(f"wrote {len(meta['windows'])} windows to {out}")


# ----------------------------------------------------------------------------
# extract
# ----------------------------------------------------------------------------
def cmd_extract(a):
    d = Path(a.dir)
    meta = json.load(open(d / "meta.json"))
    p = ExtractionParams(speed_pct=a.speed_pct, connect_t=a.connect_t, connect_x=a.connect_x,
                         num_neis=a.num_neis, min_wave_spd=a.min_wave_spd, sm_wd=a.sm_wd, dt=meta["dt"])
    # speed threshold from the whole day, as the notebook does for a whole site
    if a.spd_thresh is not None:
        spd_thresh = a.spd_thresh
    else:
        speeds = []
        for w in meta["windows"]:
            s = pd.read_pickle(d / w["file"])
            core = s[(s["time"] >= w["core_start"]) & (s["time"] < w["core_end"])]
            speeds.append(core["speed-kf"].to_numpy()[:: a.speed_subsample])
        spd_thresh = float(np.percentile(np.concatenate(speeds), p.speed_pct))
    print(f"speed threshold ({p.speed_pct:.0f}th pct) = {spd_thresh:.2f} m/s")

    wave_dir = d / "extracted_wave_data"
    wave_dir.mkdir(exist_ok=True)
    all_nodes = []
    for w in meta["windows"]:
        if a.only and w["file"] not in a.only:
            continue
        s = pd.read_pickle(d / w["file"])
        bounds = (w["min_t"], w["max_t"], 0.0, meta["dist_max_m"])
        res = extract_all_lanes(s, bounds, p, spd_thresh=spd_thresh)
        stem = Path(w["file"]).stem
        for key, obj in (("all_connections_by_lane", res["connections"]),
                         ("paths_between_event_nodes_by_lane", res["paths"]),
                         ("connections_between_event_nodes_by_lane", res["smoothed"])):
            np.save(wave_dir / f"{key}_{stem}.npy", obj, allow_pickle=True)
        nodes = res["nodes"]
        n_conn = sum(len(c) for c in res["connections"].values())
        if len(nodes):
            # keep nodes in the window core so that overlapping windows are not double counted
            nodes = nodes[(nodes["t"] >= w["core_start"]) & (nodes["t"] < w["core_end"])].copy()
            nodes["window"] = stem
            all_nodes.append(nodes)
        print(f"  {stem}: {n_conn} segments, {len(nodes)} nodes, "
              f"{int(nodes['is_splitting'].sum()) if len(nodes) else 0} splitting")
    nodes = pd.concat(all_nodes, ignore_index=True) if all_nodes else pd.DataFrame()
    if len(nodes):
        nodes["t_epoch"] = nodes["t"] + meta["t_origin_epoch"]
        nodes["x_ft"] = meta["x_ref_ft"] + meta["sign"] * nodes["x"] / FT_TO_M
    nodes.to_csv(d / "wave_nodes.csv", index=False)
    with open(d / "extraction_params.json", "w") as f:
        json.dump({**p.to_dict(), "spd_thresh": spd_thresh}, f, indent=1)
    print(f"wrote {len(nodes):,} nodes to {d / 'wave_nodes.csv'}")


# ----------------------------------------------------------------------------
# label
# ----------------------------------------------------------------------------
def cmd_label(a):
    d = Path(a.dir)
    meta = json.load(open(d / "meta.json"))
    nodes = pd.read_csv(d / "wave_nodes.csv")
    if not a.keep_censored and len(nodes):
        nodes = nodes[nodes["censored"] == 0]

    if a.cache_csv:
        cache = pd.read_csv(a.cache_csv)
        det = cache.groupby("detector_idx")["detector_x_ft"].median().sort_values()
    else:
        xs = [float(v) for v in a.detectors_ft.split(",")]
        det = pd.Series(xs, index=range(len(xs))).sort_values()
    det_idx, det_x = det.index.to_numpy(), det.to_numpy()
    # each detector covers the stretch between the midpoints to its neighbours
    mids = (det_x[1:] + det_x[:-1]) / 2.0
    edges = np.r_[det_x[0] - (mids[0] - det_x[0]), mids, det_x[-1] + (det_x[-1] - mids[-1])]

    agg = a.agg_s
    bin_of = lambda te: np.floor((te - a.time_bin_origin) / agg).astype(np.int64)  # noqa: E731
    t_lo = meta["t_origin_epoch"] + min(w["core_start"] for w in meta["windows"])
    t_hi = meta["t_origin_epoch"] + max(w["core_end"] for w in meta["windows"])
    bins = np.arange(bin_of(np.array([t_lo]))[0], bin_of(np.array([t_hi]))[0] + 1)

    grid = pd.MultiIndex.from_product([det_idx, bins], names=["detector_idx", "time_bin"]).to_frame(index=False)
    types = ["is_splitting", "is_merging", "is_generation", "is_absorption"]
    if len(nodes):
        cell = np.digitize(nodes["x_ft"].to_numpy(), edges) - 1
        ok = (cell >= 0) & (cell < len(det_idx))
        nodes = nodes[ok].copy()
        nodes["detector_idx"] = det_idx[cell[ok]]
        nodes["time_bin"] = bin_of(nodes["t_epoch"].to_numpy())
        cnt = nodes.groupby(["detector_idx", "time_bin"])[types].sum().reset_index()
        cnt = cnt.rename(columns={c: "n_" + c[3:] for c in types})
        grid = grid.merge(cnt, on=["detector_idx", "time_bin"], how="left")
    for c in types:
        col = "n_" + c[3:]
        if col not in grid:
            grid[col] = 0
        grid[col] = grid[col].fillna(0).astype(int)

    # forecasting targets: any splitting in the same detector cell within the next H bins (t+1..t+H)
    grid = grid.sort_values(["detector_idx", "time_bin"]).reset_index(drop=True)
    for H in a.horizons:
        fut = np.zeros(len(grid), dtype=int)
        for _, g in grid.groupby("detector_idx"):
            v = g["n_splitting"].to_numpy()
            cs = np.r_[0, np.cumsum(v)]
            n = len(v)
            i = np.arange(n)
            hi = np.minimum(n, i + H + 1)
            fut[g.index] = ((cs[hi] - cs[np.minimum(n, i + 1)]) > 0).astype(int)
        grid[f"split_next_{H}"] = fut
    grid["split_now"] = (grid["n_splitting"] > 0).astype(int)
    grid["time_bin_start_epoch"] = a.time_bin_origin + grid["time_bin"] * agg
    grid.to_csv(d / "splitting_labels.csv", index=False)
    print(f"wrote {len(grid):,} cells; split_now base rate {grid['split_now'].mean():.3%}; "
          + ", ".join(f"split_next_{H} {grid[f'split_next_{H}'].mean():.3%}" for H in a.horizons))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("inspect"); s.add_argument("pkl"); s.set_defaults(fn=cmd_inspect)

    s = sub.add_parser("convert")
    s.add_argument("pkl"); s.add_argument("--out", required=True)
    s.add_argument("--direction", type=int, default=-1, help="I-24 MOTION direction (-1 = westbound)")
    s.add_argument("--id-col", default="_id"); s.add_argument("--t-col", default="timestamp")
    s.add_argument("--x-col", default="x_position"); s.add_argument("--y-col", default="y_position")
    s.add_argument("--x-min-ft", type=float); s.add_argument("--x-max-ft", type=float)
    s.add_argument("--t-start-epoch", type=float, help="keep samples from this epoch time [s]")
    s.add_argument("--t-end-epoch", type=float, help="keep samples before this epoch time [s]")
    s.add_argument("--n-lanes", type=int, default=4)
    s.add_argument("--dt", type=float, default=0.1)
    s.add_argument("--speed-sigma", type=float, default=3.0, help="Gaussian sigma (samples) on speed")
    s.add_argument("--lane-filter", type=int, default=11, help="median filter (samples) on lane index")
    s.add_argument("--window-s", type=float, default=600.0)
    s.add_argument("--pad-s", type=float, default=60.0)
    s.set_defaults(fn=cmd_convert)

    s = sub.add_parser("extract"); s.add_argument("dir")
    s.add_argument("--speed-pct", type=float, default=80.0)
    s.add_argument("--spd-thresh", type=float, help="override the speed threshold [m/s]")
    s.add_argument("--speed-subsample", type=int, default=10)
    s.add_argument("--connect-t", type=float, default=5.0)
    s.add_argument("--connect-x", type=float, default=50.0)
    s.add_argument("--num-neis", type=int, default=4)
    s.add_argument("--min-wave-spd", type=float, default=-20.0)
    s.add_argument("--sm-wd", type=float, default=20.0)
    s.add_argument("--only", nargs="*", help="process only these window files")
    s.set_defaults(fn=cmd_extract)

    s = sub.add_parser("label"); s.add_argument("dir")
    s.add_argument("--cache-csv", help="60 s virtual-detector cache CSV (needs detector_idx, detector_x_ft)")
    s.add_argument("--detectors-ft", help="comma-separated detector x positions [ft] if no cache CSV")
    s.add_argument("--agg-s", type=float, default=60.0)
    s.add_argument("--time-bin-origin", type=float, default=0.0,
                   help="epoch seconds where time_bin 0 starts; must match the cache builder")
    s.add_argument("--horizons", type=int, nargs="*", default=[1, 3, 5])
    s.add_argument("--keep-censored", action="store_true")
    s.set_defaults(fn=cmd_label)

    a = ap.parse_args(argv)
    if a.cmd == "convert" and (a.x_min_ft is None) != (a.x_max_ft is None):
        ap.error("--x-min-ft and --x-max-ft go together")
    if a.cmd == "convert" and (a.t_start_epoch is None) != (a.t_end_epoch is None):
        ap.error("--t-start-epoch and --t-end-epoch go together")
    if a.cmd == "label" and not (a.cache_csv or a.detectors_ft):
        ap.error("label needs --cache-csv or --detectors-ft")
    a.fn(a)


if __name__ == "__main__":
    main()
