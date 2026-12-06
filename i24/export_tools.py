"""Compact exports of one converted + extracted day.

`i24_pipeline.py export <dir>` reads the window files written by `convert` (and the outputs of
`extract`) and writes small files into `<dir>/export/` that are enough to analyse and plot the
day without the raw trajectories:

  detectors.csv           virtual loop stations (index, x [ft], distance along travel [m])
  loops_60s_by_lane.csv   per station x lane x time bin: count, flow, occupancy, spot speed, Edie k/q/u
  loops_60s.csv           the same aggregated over lanes (Q_obs, O_obs, k_true, u_true, q_true)
  speed_grid.npz          mean speed per lane on a coarse time-space grid
  fragments.csv.gz        one row per trajectory: time span, distance span, samples (+ length/class)
  segments.csv.gz         extracted shockwave segments (start node in the window core)
  wave_nodes.csv.gz       event nodes with slowdown speed / acceleration and the time from / to the
                          ends of the vehicle's trajectory
  joints.csv.gz           stitched data only: one row per gap that the stitcher bridged (trajectory ID, lane,
                          first / last interpolated time and distance); with the node file and --fragment-ids
                          this tells how far each event node is from a joint
  traj_sample_*.npz       trajectories of chosen lane-windows (default: those with the most splitting nodes)
  xy_hist.npz             2-D histogram of raw (x, y) positions (only with --raw-pkl)
  summary.json            counts and settings

Virtual loop definitions (all per lane):
  flow        vehicles whose position crosses the station in the bin, x 3600 / bin length
  occupancy   share of the bin during which a vehicle is inside the zone
              [station, station + loop length + vehicle length), counted from the 0.1 s samples
  Edie k,q,u  generalised definitions over a (2 x edie_half) m x bin-length region centred on the station
"""
from __future__ import annotations

import json
import time as _time
from pathlib import Path

import numpy as np
import pandas as pd

FT_TO_M = 0.3048


def get_detectors(meta, cache_csv=None, detectors_ft=None, n_detectors=None) -> pd.DataFrame:
    """Stations sorted from upstream to downstream (increasing distance along travel)."""
    sign, x_ref, length = meta["sign"], meta["x_ref_ft"], meta["dist_max_m"]
    if cache_csv:
        cache = pd.read_csv(cache_csv, usecols=["detector_idx", "detector_x_ft"])
        det = cache.groupby("detector_idx")["detector_x_ft"].median()
        idx, x_ft = det.index.to_numpy(), det.to_numpy(float)
    elif detectors_ft:
        x_ft = np.array([float(v) for v in str(detectors_ft).split(",")])
        idx = np.arange(1, len(x_ft) + 1)
    else:
        n = int(n_detectors or 12)
        dist = length * (np.arange(n) + 0.5) / n
        x_ft = x_ref + sign * dist / FT_TO_M
        idx = np.arange(1, n + 1)
    dist = sign * (x_ft - x_ref) * FT_TO_M
    out = pd.DataFrame({"detector_idx": idx, "detector_x_ft": x_ft, "dist_m": dist})
    return out.sort_values("dist_m").reset_index(drop=True)


def _base_ids(ids):
    """Raw-pickle ID behind a window ID: drops the suffixes added by stitching and the dict wrapper of old runs."""
    out = pd.Index(ids).astype(str).str.replace(r"[~#].*$", "", regex=True)
    return out.str.replace(r"^\{'\$oid': '([0-9a-fA-F]+)'\}$", r"\1", regex=True)


def _raw_side_products(a, meta, exp):
    """Vehicle lengths / classes and an (x, y) histogram from the raw day pickle (optional)."""
    from i24_pipeline import load_day, is_wide, norm_id  # local import: avoids a circular import at load time

    raw = load_day(a.raw_pkl)
    if meta.get("direction") is not None and "direction" in raw.columns:
        raw = raw[raw["direction"] == meta["direction"]]
    ids = (np.array([norm_id(v) for v in raw[a.id_col].to_numpy()], dtype=object) if a.id_col in raw.columns
           else raw.index.astype(str).to_numpy())
    info = pd.DataFrame({"ID": ids})
    for col in ("length", "width", "height", "coarse_vehicle_class", "fine_vehicle_class"):
        if col in raw.columns:
            vals = raw[col].to_numpy()
            if len(vals) and isinstance(vals[0], (list, tuple, np.ndarray)):
                vals = np.array([np.nanmedian(np.asarray(v, float)) if len(v) else np.nan for v in vals])
            info[col] = vals
    # (x, y) histogram from every 10th raw sample of each trajectory
    if is_wide(raw, a.t_col):
        xs, ys = [], []
        for xv, yv in zip(raw[a.x_col].to_numpy(), raw[a.y_col].to_numpy()):
            xs.append(np.asarray(xv, float)[::10]); ys.append(np.asarray(yv, float)[::10])
        xs, ys = np.concatenate(xs), np.concatenate(ys)
        ok = np.isfinite(xs) & np.isfinite(ys)
        xs, ys = xs[ok], ys[ok]
        x_edges = np.arange(np.floor(xs.min() / 50) * 50, xs.max() + 50, 50.0)
        y_lo, y_hi = np.percentile(ys, [0.05, 99.95])
        y_edges = np.arange(np.floor(y_lo) - 2, np.ceil(y_hi) + 2.5, 0.5)
        H, _, _ = np.histogram2d(xs, ys, bins=[x_edges, y_edges])
        np.savez_compressed(exp / "xy_hist.npz", H=H.astype(np.float32), x_edges_ft=x_edges, y_edges_ft=y_edges)
    del raw
    return info


def cmd_export(a):
    t_start = _time.time()
    d = Path(a.dir)
    meta = json.load(open(d / "meta.json"))
    tag = f"_{a.tag}" if getattr(a, "tag", None) else ""
    exp = d / f"export{tag}"
    exp.mkdir(exist_ok=True)
    pfile = d / f"extraction_params{tag}.json"
    params = json.load(open(pfile)) if pfile.exists() else None

    det = get_detectors(meta, a.cache_csv, a.detectors_ft, a.n_detectors)
    det.to_csv(exp / "detectors.csv", index=False)
    det_dist = det["dist_m"].to_numpy()
    n_det = len(det)
    n_lanes = len(meta["lane_centres_ft"])
    dt, t0, agg, length = meta["dt"], meta["t_origin_epoch"], a.agg_s, meta["dist_max_m"]
    wins = meta["windows"]
    T0 = min(w["core_start"] for w in wins)
    T1 = max(w["core_end"] for w in wins)
    b0 = int(np.floor((T0 + t0 - a.time_bin_origin) / agg))
    n_bins = int(np.floor((T1 + t0 - a.time_bin_origin) / agg)) - b0 + 2
    half = float(min(a.edie_half_m, np.min(np.diff(det_dist)) / 2.0)) if n_det > 1 else a.edie_half_m

    veh_info = None
    if a.raw_pkl:
        print("reading raw pickle for vehicle lengths and the (x, y) histogram ...")
        veh_info = _raw_side_products(a, meta, exp)
    len_by_id = None
    if veh_info is not None and "length" in veh_info.columns:
        len_by_id = pd.Series(veh_info["length"].to_numpy(float) * FT_TO_M, index=veh_info["ID"].to_numpy())
        len_by_id = len_by_id[~len_by_id.index.duplicated()]

    shape = (n_det, n_lanes, n_bins)
    size = n_det * n_lanes * n_bins
    cnt = np.zeros(size); sum_v = np.zeros(size); sum_inv_v = np.zeros(size)
    occ = np.zeros(size); tt = np.zeros(size); td = np.zeros(size)
    gt, gx = a.grid_dt, a.grid_dx
    nt, nx = int(np.ceil((T1 - T0) / gt)), int(np.ceil(length / gx)) + 1
    g_sum = np.zeros(n_lanes * nt * nx); g_cnt = np.zeros(n_lanes * nt * nx)
    frags = []
    joints = []
    n_rows = 0

    for w in wins:
        s = pd.read_pickle(d / w["file"])
        t = s["time"].to_numpy(float)
        x = s["dist_cntr"].to_numpy(float)
        v = s["speed-kf"].to_numpy(float)
        lane = np.clip(s["lane-kf"].to_numpy().astype(np.int64) - 1, 0, n_lanes - 1)
        codes, uniq = pd.factorize(s["ID"])
        core = (t >= w["core_start"]) & (t < w["core_end"])
        n_rows += int(core.sum())
        b = np.floor((t + t0 - a.time_bin_origin) / agg).astype(np.int64) - b0
        b = np.clip(b, 0, n_bins - 1)

        # coarse speed field
        ti = np.clip(((t[core] - T0) / gt).astype(np.int64), 0, nt - 1)
        xi = np.clip((x[core] / gx).astype(np.int64), 0, nx - 1)
        flat = (lane[core] * nt + ti) * nx + xi
        g_sum += np.bincount(flat, weights=v[core], minlength=len(g_sum))
        g_cnt += np.bincount(flat, minlength=len(g_cnt))

        # Edie region around each station
        j = np.searchsorted(det_dist - half, x, side="right") - 1
        ok = core & (j >= 0)
        jj = np.clip(j, 0, n_det - 1)
        ok &= (x - (det_dist[jj] - half)) < 2 * half
        flat = ((jj * n_lanes + lane) * n_bins + b)[ok]
        tt += np.bincount(flat, minlength=size) * dt
        td += np.bincount(flat, weights=v[ok], minlength=size) * dt

        # occupancy: samples inside [station, station + loop + vehicle length)
        if len_by_id is not None:
            base = _base_ids(uniq)
            lrow = len_by_id.reindex(base).to_numpy(float)[codes]
            lrow = np.where(np.isfinite(lrow) & (lrow > 1.0), lrow, a.default_len_m)
        else:
            lrow = np.full(len(x), a.default_len_m)
        j2 = np.searchsorted(det_dist, x, side="right") - 1
        jj2 = np.clip(j2, 0, n_det - 1)
        ok2 = core & (j2 >= 0) & ((x - det_dist[jj2]) < (a.loop_len_m + lrow))
        flat = ((jj2 * n_lanes + lane) * n_bins + b)[ok2]
        occ += np.bincount(flat, minlength=size) * dt

        # station crossings between consecutive samples of the same vehicle
        dtt = t[1:] - t[:-1]
        same = (codes[1:] == codes[:-1]) & (dtt > 0) & (dtt < 1.5 * dt)
        ja = np.searchsorted(det_dist, x[:-1], side="right")
        jb = np.searchsorted(det_dist, x[1:], side="right")
        i = np.flatnonzero(same & (jb > ja) & core[:-1])
        if len(i):
            dj = ja[i]
            f = (det_dist[dj] - x[i]) / np.maximum(x[i + 1] - x[i], 1e-6)
            tc = t[i] + f * dtt[i]
            vc = np.maximum(v[i] + f * (v[i + 1] - v[i]), 0.0)
            bc = np.clip(np.floor((tc + t0 - a.time_bin_origin) / agg).astype(np.int64) - b0, 0, n_bins - 1)
            flat = (dj * n_lanes + lane[i + 1]) * n_bins + bc
            cnt += np.bincount(flat, minlength=size)
            sum_v += np.bincount(flat, weights=vc, minlength=size)
            sum_inv_v += np.bincount(flat, weights=1.0 / np.maximum(vc, 0.5), minlength=size)

        # runs of interpolated samples = gaps bridged by the stitcher (rows are sorted by ID, time)
        if "filled" in s.columns:
            fi = np.flatnonzero(s["filled"].to_numpy() > 0)
            if len(fi):
                brk = np.r_[True, (codes[fi][1:] != codes[fi][:-1]) | (np.diff(t[fi]) > 1.5 * dt)]
                ja0 = np.flatnonzero(brk)
                jb0 = np.r_[ja0[1:], len(fi)] - 1
                joints.append(pd.DataFrame({
                    "ID": np.asarray(uniq)[codes[fi[ja0]]], "lane": lane[fi[ja0]] + 1,
                    "t0": t[fi[ja0]], "t1": t[fi[jb0]], "x0": x[fi[ja0]], "x1": x[fi[jb0]]}))

        # per-ID extent inside this window core
        g = pd.DataFrame({"c": codes[core], "t": t[core], "x": x[core]}).groupby("c").agg(
            t_min=("t", "min"), t_max=("t", "max"), x_min=("x", "min"), x_max=("x", "max"), n=("t", "size"))
        g.insert(0, "ID", np.asarray(uniq)[g.index.to_numpy()])
        frags.append(g.reset_index(drop=True))
        print(f"  {w['file']}: {int(core.sum()):,} core rows")
        del s

    # ---- loops
    region = 2 * half
    rows = pd.MultiIndex.from_product(
        [det["detector_idx"].to_numpy(), np.arange(1, n_lanes + 1), np.arange(n_bins) + b0],
        names=["detector_idx", "lane", "time_bin"]).to_frame(index=False)
    rows["count"] = cnt.astype(int)
    rows["flow_vph"] = cnt * 3600.0 / agg
    rows["occ"] = np.minimum(occ / agg, 1.0)
    with np.errstate(invalid="ignore", divide="ignore"):
        rows["speed_tms_kmh"] = np.where(cnt > 0, sum_v / cnt, np.nan) * 3.6
        rows["speed_sms_kmh"] = np.where(cnt > 0, cnt / sum_inv_v, np.nan) * 3.6
        rows["k_edie"] = tt / (region * agg) * 1000.0
        rows["q_edie"] = td / (region * agg) * 3600.0
        rows["u_edie"] = np.where(tt > 0, td / tt, np.nan) * 3.6
    rows["tt_s"], rows["td_m"] = tt, td
    rows = rows.merge(det[["detector_idx", "detector_x_ft", "dist_m"]], on="detector_idx")
    rows["time_bin_start_epoch"] = a.time_bin_origin + rows["time_bin"] * agg
    core_bins = (rows["time_bin_start_epoch"] >= T0 + t0) & (rows["time_bin_start_epoch"] + agg <= T1 + t0)
    rows = rows[core_bins].reset_index(drop=True)
    rows.to_csv(exp / "loops_60s_by_lane.csv", index=False)

    grp = rows.groupby(["detector_idx", "time_bin"], sort=False)
    aggd = grp.agg(detector_x_ft=("detector_x_ft", "first"), dist_m=("dist_m", "first"),
                   time_bin_start_epoch=("time_bin_start_epoch", "first"), count=("count", "sum"),
                   Q_obs=("flow_vph", "mean"), O_obs=("occ", "mean"), tt_s=("tt_s", "sum"), td_m=("td_m", "sum"),
                   n_lanes=("lane", "size")).reset_index()
    aggd["k_true"] = aggd["tt_s"] / (region * agg * aggd["n_lanes"]) * 1000.0   # veh/km/lane
    aggd["q_true"] = aggd["td_m"] / (region * agg * aggd["n_lanes"]) * 3600.0   # veh/h/lane
    aggd["u_true"] = np.where(aggd["tt_s"] > 0, aggd["td_m"] / aggd["tt_s"].replace(0, np.nan), np.nan) * 3.6
    aggd.to_csv(exp / "loops_60s.csv", index=False)

    # ---- speed field
    with np.errstate(invalid="ignore", divide="ignore"):
        mean_v = np.where(g_cnt > 0, g_sum / g_cnt, np.nan).astype(np.float16).reshape(n_lanes, nt, nx)
    np.savez_compressed(exp / "speed_grid.npz", mean_speed_mps=mean_v,
                        count=np.minimum(g_cnt, 65535).astype(np.uint16).reshape(n_lanes, nt, nx),
                        t_s=T0 + gt * np.arange(nt), x_m=gx * np.arange(nx), grid_dt=gt, grid_dx=gx,
                        t_origin_epoch=t0)

    # ---- fragments
    fr = pd.concat(frags, ignore_index=True).groupby("ID", sort=False).agg(
        t_min=("t_min", "min"), t_max=("t_max", "max"), x_min=("x_min", "min"), x_max=("x_max", "max"),
        n=("n", "sum")).reset_index()
    if veh_info is not None:
        fr["base_id"] = np.asarray(_base_ids(fr["ID"]))
        fr = fr.merge(veh_info.drop_duplicates("ID").rename(columns={"ID": "base_id"}), on="base_id", how="left")
        fr = fr.drop(columns="base_id")
    span = fr.set_index("ID")[["t_min", "t_max"]]
    span = span[~span.index.duplicated()]
    (fr if a.fragment_ids else fr.drop(columns="ID")).to_csv(exp / "fragments.csv.gz", index=False, float_format="%.2f")

    # ---- joints (windows overlap by their padding, so a gap can be seen twice)
    n_joints = 0
    if joints:
        jn = pd.concat(joints, ignore_index=True).drop_duplicates(["ID", "t0"]).reset_index(drop=True)
        n_joints = len(jn)
        jn.to_csv(exp / "joints.csv.gz", index=False, float_format="%.2f")

    # ---- segments and nodes
    n_seg = 0
    wave_dir = d / f"extracted_wave_data{tag}"
    seg_rows = []
    for w in wins:
        stem = Path(w["file"]).stem
        f = wave_dir / f"all_connections_by_lane_{stem}.npy"
        if not f.exists():
            continue
        conns = np.load(f, allow_pickle=True).item()
        for lane_id, lst in conns.items():
            if not lst:
                continue
            arr = np.array(lst, dtype=float).reshape(-1, 4)
            arr = arr[(arr[:, 0] >= w["core_start"]) & (arr[:, 0] < w["core_end"])]
            if len(arr):
                df = pd.DataFrame(arr, columns=["t0", "x0", "t1", "x1"])
                df.insert(0, "lane", lane_id); df.insert(0, "window", stem)
                seg_rows.append(df)
    if seg_rows:
        seg = pd.concat(seg_rows, ignore_index=True)
        n_seg = len(seg)
        seg.to_csv(exp / "segments.csv.gz", index=False, float_format="%.2f")

    nodes = None
    node_file = d / f"wave_nodes{tag}.csv"
    if node_file.exists() and node_file.stat().st_size > 5:
        nodes = pd.read_csv(node_file)
        if len(nodes) and "v" not in nodes.columns and params is not None:
            # nodes written by an older extract: add slowdown speed / acceleration / vehicle ID
            from wave_extraction import ExtractionParams, annotate_nodes, slowdown_info
            p = ExtractionParams(**{k: v_ for k, v_ in params.items() if k != "spd_thresh"})
            parts = []
            for stem, nw in nodes.groupby("window", sort=False):
                s = pd.read_pickle(d / f"{stem}.pkl")
                for lane_id, nl in nw.groupby("lane", sort=False):
                    info = slowdown_info(s[s["lane-kf"] == lane_id], params["spd_thresh"], p)
                    parts.append(annotate_nodes(nl.copy(), info))
            nodes = pd.concat(parts).sort_index()
        if len(nodes) and "veh_id" in nodes.columns:
            # time between the node and the first / last sample of its vehicle's trajectory: generation or
            # absorption right at a trajectory end points to a wave chain cut by fragmentation
            vid = nodes["veh_id"].astype(str)
            nodes["t_from_traj_start"] = (nodes["t"] - span["t_min"].reindex(vid).to_numpy()).round(1)
            nodes["t_to_traj_end"] = (span["t_max"].reindex(vid).to_numpy() - nodes["t"]).round(1)
        cols = [c for c in nodes.columns if (a.fragment_ids or c != "veh_id")]
        nodes[cols].to_csv(exp / "wave_nodes.csv.gz", index=False, float_format="%.3f")

    # ---- full trajectories of the most eventful lane-windows
    samples = []
    if nodes is not None and len(nodes) and (a.n_samples > 0 or a.samples):
        per = nodes.groupby(["window", "lane"])["is_splitting"].agg(["sum", "size"])
        if a.samples:   # explicit "window:lane" pairs, e.g. win_006600:1,win_006600:2
            want = [(v.split(":")[0], int(v.split(":")[1])) for v in a.samples.split(",")]
            top = per.reindex(want).fillna(0)
        else:
            top = per.sort_values(["sum", "size"], ascending=False).head(a.n_samples)
        wmap = {Path(w["file"]).stem: w for w in wins}
        for (stem, lane_id), r in top.iterrows():
            if stem not in wmap:
                continue
            s = pd.read_pickle(d / f"{stem}.pkl")
            s = s[s["lane-kf"] == lane_id]
            step = max(1, int(a.sample_step))
            if step > 1:
                s = s[np.round(s["time"].to_numpy() / dt).astype(np.int64) % step == 0]
            codes, _ = pd.factorize(s["ID"])
            name = f"traj_sample_{stem}_lane{lane_id}.npz"
            filled = s["filled"].to_numpy(np.int8) if "filled" in s.columns else np.zeros(len(s), np.int8)
            np.savez_compressed(exp / name, id_code=codes.astype(np.int32), filled=filled,
                                time=s["time"].to_numpy(np.float64), dist=s["dist_cntr"].to_numpy(np.float32),
                                speed=s["speed-kf"].to_numpy(np.float32), lane=int(lane_id),
                                min_t=wmap[stem]["min_t"], max_t=wmap[stem]["max_t"],
                                core_start=wmap[stem]["core_start"], core_end=wmap[stem]["core_end"])
            samples.append({"file": name, "window": stem, "lane": int(lane_id), "n_splitting": int(r["sum"]),
                            "n_nodes": int(r["size"]), "rows": int(len(s))})

    summary = {
        "source": meta.get("source"), "direction": meta.get("direction"), "n_lanes": n_lanes,
        "lane_centres_ft": meta["lane_centres_ft"], "corridor_length_m": length, "x_ref_ft": meta["x_ref_ft"],
        "t_origin_epoch": t0, "core_start_epoch": T0 + t0, "core_end_epoch": T1 + t0,
        "n_core_rows": n_rows, "n_ids": int(len(fr)), "n_detectors": n_det, "agg_s": agg,
        "time_bin_origin": a.time_bin_origin, "edie_region_m": region, "loop_len_m": a.loop_len_m,
        "vehicle_length_source": "raw pickle" if len_by_id is not None else f"default {a.default_len_m} m",
        "extraction_params": params, "n_segments": n_seg, "n_joints_with_gap": n_joints,
        "n_nodes": int(len(nodes)) if nodes is not None else 0,
        "node_types": ({c: int(nodes[c].sum()) for c in
                        ("is_generation", "is_absorption", "is_merging", "is_splitting", "censored")}
                       if nodes is not None and len(nodes) else {}),
        "samples": samples, "runtime_s": round(_time.time() - t_start, 1),
    }
    json.dump(summary, open(exp / "summary.json", "w"), indent=1)
    print(json.dumps(summary, indent=1))
    print(f"exports written to {exp}")
