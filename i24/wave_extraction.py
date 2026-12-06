"""Shockwave segment extraction, ported from microscopic_extraction.ipynb.

The logic follows the notebook (Li et al., TR-B 2027) step by step:
  1. slowdown points per vehicle segment (local minimum of smoothed acceleration,
     negative and below the speed threshold),
  2. follower -> leader connections, with the crossing check,
  3. the notebook's topology cleaning,
  4. connections from ending nodes to followers (captures merging),
  5. degree-based filtering and clipping to the boundary box,
  6. event-node graph and paths between event nodes.

Differences from the notebook, all deliberate:
  * Snapshots (who is ahead of whom at time t) and candidate slowdown points are
    indexed by time step and by vehicle, and the crossing check only looks at
    connections whose time range overlaps. The result is the same; it is just
    fast enough for a 6.5 km x full-day I-24 run.
  * The slowdown-ID dictionary stores the ID of the vehicle at that point. The
    notebook (cell 11) stored the ID of the previous point (off by one).
  * The boundary box uses margin_t on the time axis (the notebook used margin_x;
    both are 25 so the notebook's output is unchanged).
  * No plotting.
  * Optional `min_decel` (default 0 = notebook behaviour): slowdown points weaker than this are ignored.
    The notebook accepts every negative local minimum of the smoothed acceleration, however small, so
    measurement noise alone produces slowdown points.
  * Optional `edge_s` and `skip_filled` (default off = notebook behaviour), for fragmented tracking data:
    no slowdown points at the very ends of a trajectory piece (where the smoothed acceleration is an edge
    artefact) or on samples that the stitcher interpolated across a gap.
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, asdict
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter1d, maximum_filter1d
from scipy.signal import argrelextrema
from shapely.geometry import LineString, box

Node = Tuple[float, float]  # (time [s], location [m])


@dataclass
class ExtractionParams:
    speed_pct: float = 80.0      # eta: percentile of all speeds used as speed threshold
    connect_t: float = 5.0       # dt_max [s]
    connect_x: float = 50.0      # dx_max [m]
    num_neis: int = 4            # N_nei: how many leaders/followers to look through
    min_wave_spd: float = -20.0  # u_min [m/s]
    sm_wd: float = 20.0          # Gaussian sigma (samples) for acceleration smoothing
    margin_t: float = 25.0       # [s] boundary margin, segments outside are censored
    margin_x: float = 25.0       # [m]
    dt: float = 0.1              # sampling step [s]
    min_veh_len: int = 20        # vehicles with fewer rows in the lane are skipped
    min_seg_len: int = 50        # continuous segments shorter than this are skipped
    path_smooth_wd: int = 50     # moving-window width for smoothing paths between event nodes
    min_decel: float = 0.0       # extension: slowdown points need smoothed deceleration >= this [m/s2]
    edge_s: float = 0.0          # extension: no slowdown points within this time of a trajectory piece's ends [s]
    skip_filled: bool = False    # extension: no slowdown points on samples interpolated by the stitcher

    def to_dict(self):
        return asdict(self)


# ----------------------------------------------------------------------------
# geometry helpers (identical to the notebook)
# ----------------------------------------------------------------------------
def _ccw(tA, xA, tB, xB, tC, xC):
    return (xC - xA) * (tB - tA) > (xB - xA) * (tC - tA)


def _check_crossing(conn, others: np.ndarray) -> bool:
    """conn = [(t1,x1),(t2,x2)]; others = array (4, n) of t3, x3, t4, x4."""
    if others.shape[1] == 0:
        return False
    (t1, x1), (t2, x2) = conn
    t3, x3, t4, x4 = others
    endpoint_match = (((t1 == t3) & (x1 == x3)) | ((t1 == t4) & (x1 == x4)) |
                      ((t2 == t3) & (x2 == x3)) | ((t2 == t4) & (x2 == x4)))
    cond1 = _ccw(t1, x1, t3, x3, t4, x4) != _ccw(t2, x2, t3, x3, t4, x4)
    cond2 = _ccw(t1, x1, t2, x2, t3, x3) != _ccw(t1, x1, t2, x2, t4, x4)
    return bool(np.any(cond1 & cond2 & ~endpoint_match))


class _ConnectionIndex:
    """Stores connections and answers crossing queries against those whose time span overlaps."""

    def __init__(self, bucket_s: float = 10.0):
        self.bucket_s = bucket_s
        self.conns: List[list] = []
        self.buckets: Dict[int, List[int]] = defaultdict(list)

    def _bucket_range(self, ta, tb):
        lo, hi = min(ta, tb), max(ta, tb)
        return range(int(np.floor(lo / self.bucket_s)), int(np.floor(hi / self.bucket_s)) + 1)

    def add(self, conn):
        idx = len(self.conns)
        self.conns.append(conn)
        for b in self._bucket_range(conn[0][0], conn[1][0]):
            self.buckets[b].append(idx)

    def crosses(self, conn) -> bool:
        cand = set()
        for b in self._bucket_range(conn[0][0], conn[1][0]):
            cand.update(self.buckets.get(b, ()))
        if not cand:
            return False
        arr = np.array([self.conns[i] for i in sorted(cand)], dtype=float).reshape(-1, 4).T
        return _check_crossing(conn, arr)


# ----------------------------------------------------------------------------
# step 1: slowdown points
# ----------------------------------------------------------------------------
def find_slowdowns(lane_data: pd.DataFrame, spd_thresh: float, p: ExtractionParams):
    ts, xs, vs, accs, ids = [], [], [], [], []
    gap = p.dt * 1.1
    e_steps = int(round(p.edge_s / p.dt))
    use_filled = bool(p.skip_filled)
    for vid, veh in lane_data.groupby("ID", sort=False):
        if len(veh) < p.min_veh_len:
            continue
        times = veh["time"].to_numpy()
        x = veh["dist_cntr"].to_numpy()
        spd = veh["speed-kf"].to_numpy()
        split_idxs = np.where(np.diff(times) > gap)[0] + 1
        filled = veh["filled"].to_numpy() if (use_filled and "filled" in veh.columns) else np.zeros(len(times), np.int8)
        for t_s, x_s, v_s, f_s in zip(np.split(times, split_idxs), np.split(x, split_idxs),
                                      np.split(spd, split_idxs), np.split(filled, split_idxs)):
            if len(x_s) < p.min_seg_len:
                continue
            sm_accs = gaussian_filter1d(np.gradient(v_s) / p.dt, sigma=p.sm_wd)
            local_min = argrelextrema(sm_accs, np.less)[0]
            if len(local_min) == 0:
                local_min = np.where(sm_accs == sm_accs.min())[0]
            sel = np.intersect1d(local_min, np.where(sm_accs < 0)[0])
            sel = np.intersect1d(sel, np.where(v_s < spd_thresh)[0])
            if p.min_decel > 0:   # not in the notebook: drop noise-level slowdowns
                sel = sel[sm_accs[sel] <= -p.min_decel]
            if e_steps > 0:       # not in the notebook: the ends of a piece are smoothing artefacts
                sel = sel[(sel >= e_steps) & (sel < len(v_s) - e_steps)]
            if use_filled and f_s.any():
                near = maximum_filter1d(f_s, size=11, mode="nearest")   # within 0.5 s of an interpolated sample
                sel = sel[near[sel] == 0]
            ts.append(t_s[sel]); xs.append(x_s[sel]); vs.append(v_s[sel]); accs.append(sm_accs[sel])
            ids.append(np.full(len(sel), vid, dtype=object))
    if not ts:
        e = np.array([])
        return e, e, e, e, np.array([], dtype=object)
    return (np.concatenate(ts), np.concatenate(xs), np.concatenate(vs),
            np.concatenate(accs), np.concatenate(ids))


def _snapshots(lane_data: pd.DataFrame, dt: float):
    """time-step index -> IDs sorted by location (ascending = upstream first)."""
    k = np.round(lane_data["time"].to_numpy() / dt).astype(np.int64)
    x = lane_data["dist_cntr"].to_numpy()
    idv = lane_data["ID"].to_numpy()
    order = np.lexsort((x, k))  # by k, then x (stable for ties as in argsort)
    k_s, id_s = k[order], idv[order]
    bounds = np.flatnonzero(np.diff(k_s)) + 1
    starts = np.r_[0, bounds]
    ends = np.r_[bounds, len(k_s)]
    return {int(k_s[a]): id_s[a:b] for a, b in zip(starts, ends)}


# ----------------------------------------------------------------------------
# full per-lane extraction
# ----------------------------------------------------------------------------
def extract_lane(lane_data: pd.DataFrame, spd_thresh: float, bounds: Tuple[float, float, float, float],
                 p: ExtractionParams):
    """Run the notebook's extraction for one lane.

    bounds = (min_t, max_t, min_x, max_x).
    Returns (connections, slowdown_info) where connections is the list the notebook
    stored in all_connections_by_lane[lane].
    """
    min_t, max_t, min_x, max_x = bounds
    max_wave_spd = spd_thresh

    lm_t, lm_x, lm_v, lm_a, lm_id = find_slowdowns(lane_data, spd_thresh, p)
    slow_v, slow_id, slow_a = {}, {}, {}
    for i in range(len(lm_t)):
        key = (lm_t[i], lm_x[i])
        slow_v[key] = lm_v[i]; slow_id[key] = lm_id[i]; slow_a[key] = lm_a[i]
    info = {"v": slow_v, "id": slow_id, "acc": slow_a}
    if len(lm_t) == 0:
        return [], info

    snaps = _snapshots(lane_data, p.dt)
    by_veh: Dict[object, np.ndarray] = {}
    for vid in pd.unique(lm_id):
        by_veh[vid] = np.flatnonzero(lm_id == vid)

    # ---- step 2: follower -> leader connections
    conn_idx = _ConnectionIndex()
    all_connections, all_leader_ids, all_follower_ids, candidate_follower_ids = [], [], [], []
    all_next_nodes: Dict[Node, List[Node]] = {}
    all_last_node: Dict[Node, Node] = {}

    for i in range(len(lm_t)):
        t, x, vid = lm_t[i], lm_x[i], lm_id[i]
        sorted_ids = snaps.get(int(round(t / p.dt)))
        if sorted_ids is None:
            continue
        pos = np.flatnonzero(sorted_ids == vid)
        if len(pos) == 0:
            continue
        id_idx = pos[0]
        leader_ids = sorted_ids[id_idx + 1:]
        follower_ids = sorted_ids[:id_idx]
        if len(leader_ids) < 1:
            continue
        it = 0
        while True:
            leader_id = leader_ids[it]
            cand = by_veh.get(leader_id)
            if cand is not None and len(cand):
                ct, cx = lm_t[cand], lm_x[cand]
                cs = (cx - x) / (ct - t + 0.01)
                m = ((ct - t < 0) & (t - ct < p.connect_t * (it + 1)) & (np.abs(cx - x) <= p.connect_x)
                     & (cs < max_wave_spd) & (cs > p.min_wave_spd))
                if m.any():
                    dmin = np.min(np.abs(t - ct[m]))
                    m2 = m & (np.abs(t - ct) == dmin)
                    j = cand[np.flatnonzero(m2)[0]]
                    leader_t, leader_x = lm_t[j], lm_x[j]
                    conn = [(leader_t, leader_x), (t, x)]
                    if not conn_idx.crosses([(t, x), (leader_t, leader_x)]):
                        all_connections.append(conn)
                        conn_idx.add(conn)
                        all_leader_ids.append(leader_id)
                        all_follower_ids.append(vid)
                        candidate_follower_ids.append(follower_ids)
                        all_next_nodes.setdefault((leader_t, leader_x), []).append((t, x))
                        all_last_node[(t, x)] = (leader_t, leader_x)
                        break
            it += 1
            if it >= len(leader_ids) or it >= p.num_neis:
                break

    # ---- step 3: cleaning (same branch order as the notebook)
    cleaned_connections, cleaned_leader_ids, cleaned_follower_ids, cleaned_ff_ids = [], [], [], []
    cleaned_last_nodes: Dict[Node, List[Node]] = {}
    cleaned_next_nodes: Dict[Node, List[Node]] = {}
    cleaned_follower_nodes, cleaned_nodes, all_veh_ids = [], [], []
    cleaned_nodes_set = set()
    nxt, last = all_next_nodes, all_last_node
    for i, connection in enumerate(all_connections):
        leader_id, follower_id, ff_ids = all_leader_ids[i], all_follower_ids[i], candidate_follower_ids[i]
        L, F = connection[0], connection[1]
        if (len(nxt[L]) > 1 or L not in last) and (F not in nxt):
            continue
        elif (L not in last and len(nxt[L]) == 1) and (F not in nxt or len(nxt[F]) > 1):
            continue
        elif (L not in last and len(nxt[L]) == 1) and (F in nxt):
            nn = nxt[F][0]
            if (nn in nxt and len(nxt[nn]) > 1) or (nn not in nxt):
                continue
        elif L in last and F in nxt and len(nxt[F]) > 1:
            ll = last[L]
            if (ll not in last) and len(nxt[ll]) == 1:
                continue
        elif L in nxt and len(nxt[L]) > 1 and F in nxt and len(nxt[F]) == 1:
            nn = nxt[F][0]
            if nn not in nxt:
                continue
        elif L in last and len(nxt[L]) == 1 and (F not in nxt):
            ll = last[L]
            if ((ll not in last) and len(nxt[ll]) == 1) or (len(nxt[ll]) > 1):
                continue

        cleaned_connections.append(connection)
        cleaned_follower_ids.append(follower_id)
        cleaned_leader_ids.append(leader_id)
        cleaned_ff_ids.append(ff_ids)
        cleaned_follower_nodes.append(F)
        cleaned_next_nodes.setdefault(L, []).append(F)
        cleaned_last_nodes.setdefault(F, []).append(L)
        if L not in cleaned_nodes_set:
            cleaned_nodes_set.add(L); cleaned_nodes.append(L); all_veh_ids.append(leader_id)
        if F not in cleaned_nodes_set:
            cleaned_nodes_set.add(F); cleaned_nodes.append(F); all_veh_ids.append(follower_id)

    if not cleaned_nodes:
        return [], info

    # ---- step 4: connect ending nodes to their followers (merging)
    wave_ts = np.array([n[0] for n in cleaned_nodes])
    wave_xs = np.array([n[1] for n in cleaned_nodes])
    wave_ids = np.array(all_veh_ids, dtype=object)
    wave_by_veh: Dict[object, np.ndarray] = {}
    for vid in pd.unique(wave_ids):
        wave_by_veh[vid] = np.flatnonzero(wave_ids == vid)
    clean_idx = _ConnectionIndex()
    for c in cleaned_connections:
        clean_idx.add(c)

    for i in range(len(cleaned_follower_ids)):
        node = cleaned_follower_nodes[i]
        if node in cleaned_next_nodes:
            continue
        t, x = node
        ff_ids = cleaned_ff_ids[i]
        if len(ff_ids) < 1:
            continue
        it = 0
        while True:
            ff_id = ff_ids[-(it + 1)]
            cand = wave_by_veh.get(ff_id)
            if cand is not None and len(cand):
                wt, wx = wave_ts[cand], wave_xs[cand]
                cs = (x - wx) / (t - wt + 0.01)
                m = ((wt - t > 0) & (wt - t < p.connect_t * (it + 1)) & (np.abs(wx - x) <= p.connect_x)
                     & (cs < max_wave_spd) & (cs > p.min_wave_spd))
                if m.any():
                    dmin = np.min(np.abs(wt[m] - t))
                    m2 = m & (np.abs(wt - t) == dmin)
                    j = cand[np.flatnonzero(m2)[0]]
                    ff_t, ff_x = wave_ts[j], wave_xs[j]
                    if not clean_idx.crosses([(t, x), (ff_t, ff_x)]):
                        conn = [(t, x), (ff_t, ff_x)]
                        cleaned_connections.append(conn)
                        clean_idx.add(conn)
                        cleaned_next_nodes.setdefault((t, x), []).append((ff_t, ff_x))
                        cleaned_last_nodes.setdefault((ff_t, ff_x), []).append((t, x))
                        break
            it += 1
            if it >= len(ff_ids) or it >= p.num_neis:
                break

    # ---- step 5: degree filtering + boundary clipping
    cn, cl = cleaned_next_nodes, cleaned_last_nodes
    deg, junc = {}, {}
    for node in cn:
        if node not in cl:
            deg[node] = len(cn[node]); junc[node] = int(len(cn[node]) > 1)
        else:
            deg[node] = len(cn[node]) + len(cl[node]); junc[node] = int(len(cn[node]) > 1 or len(cl[node]) > 1)
    for node in cl:
        if node in deg:
            continue
        if node in cn:
            deg[node] = len(cl[node]) + len(cn[node]); junc[node] = int(len(cn[node]) > 1 or len(cl[node]) > 1)
        else:
            deg[node] = len(cl[node]); junc[node] = int(len(cl[node]) > 1)

    def oob(t, x):
        return x < min_x + p.margin_x or x > max_x - p.margin_x or t < min_t + p.margin_t or t > max_t - p.margin_t

    rect = box(min_t + p.margin_t - 0.1, min_x + p.margin_x - 0.1, max_t - p.margin_t + 0.1, max_x - p.margin_x + 0.1)
    out = []
    for n0, n1 in cleaned_connections:
        valid = True
        if deg[n0] == 1 and junc[n1] == 1:
            valid = False
        elif deg[n1] == 1 and junc[n0] == 1:
            valid = False
        elif deg[n1] == 1 and deg[n0] == 1:
            valid = False
        elif (n0 not in cl) and deg[n1] == 2 and junc[n1] == 0:
            nn = cn[n1][0]
            if deg[nn] == 1 or junc[nn] == 1:
                valid = False
        elif deg[n0] == 2 and junc[n0] == 0 and junc[n1] == 1:
            ll = cl[n0][0]
            if deg[ll] == 1 or (ll not in cl):
                valid = False
        elif junc[n0] == 1 and junc[n1] == 0 and deg[n1] == 2:
            nn = cn[n1][0]
            if deg[nn] == 1 or (nn not in cn):
                valid = False
        elif junc[n0] == 0 and deg[n0] == 2 and (n1 not in cn):
            ll = cl[n0][0]
            if deg[ll] == 1 or junc[ll] == 1:
                valid = False
        if not valid:
            continue
        t0, x0 = n0
        t1, x1 = n1
        o0, o1 = oob(t0, x0), oob(t1, x1)
        if o0 and o1:
            continue
        if o0 or o1:
            inter = LineString([(t0, x0), (t1, x1)]).intersection(rect)
            coords = list(inter.coords)
            if not coords:
                continue
            if o0:
                t0, x0 = coords[0]
            else:
                t1, x1 = coords[1] if len(coords) > 1 else coords[0]
        out.append([(np.round(t0, 1), x0), (np.round(t1, 1), x1)])
    return out, info


# ----------------------------------------------------------------------------
# step 6: event-node graph (notebook cells 17-22)
# ----------------------------------------------------------------------------
def build_graph(connections):
    num_in, num_out, nxt, last = {}, {}, {}, {}
    for n0, n1 in connections:
        n0, n1 = tuple(n0), tuple(n1)
        for n in (n0, n1):
            num_out.setdefault(n, 0); num_in.setdefault(n, 0)
            nxt.setdefault(n, []); last.setdefault(n, [])
        num_out[n0] += 1
        num_in[n1] += 1
        nxt[n0].append(n1)
        last[n1].append(n0)
    return num_in, num_out, nxt, last


def find_next_event_nodes(start_node, nxt, last):
    paths = {}
    for ini in nxt[start_node]:
        traveled = [start_node]
        node = ini
        while len(nxt[node]) == 1 and len(last[node]) == 1:
            traveled.append(node)
            node = nxt[node][0]
        traveled.append(node)
        paths.setdefault(node, []).append(traveled)
    return paths


def paths_between_event_nodes(num_in, num_out, nxt, last):
    res = {}
    for node in num_out:
        if (num_in[node] != 1 and num_out[node] > 0) or num_out[node] > 1:
            res[node] = find_next_event_nodes(node, nxt, last)
    return res


def interpolate_path(path_ts, path_xs, dt=0.1, wd=20):
    new_ts = np.arange(path_ts[0], path_ts[-1] + dt, dt)
    new_xs = np.interp(new_ts, path_ts, path_xs)
    N = len(new_xs)
    if N > wd:
        th1, th2 = wd // 2, N - wd // 2
    else:
        th1 = th2 = N // 2
    sm = []
    for i in range(N):
        if i < th1:
            a, b = 0, min(N, 2 * i + 1)
        elif i >= th2:
            a, b = max(0, 2 * i - N + 1), N
        else:
            a, b = i - wd // 2, i + wd // 2 + 1
        sm.append(np.mean(new_xs[a:b]))
    return new_ts, sm


def classify_nodes(num_in, num_out, bounds, p: ExtractionParams, tol: float = 0.25):
    """One row per graph node with its process type.

    Types follow the event-node graph: generation (no incoming segment), absorption
    (no outgoing), merging (>1 incoming), splitting (>1 outgoing). A node can be both
    merging and splitting. Nodes on the margin box are flagged as censored.
    """
    min_t, max_t, min_x, max_x = bounds
    lo_t, hi_t = min_t + p.margin_t, max_t - p.margin_t
    lo_x, hi_x = min_x + p.margin_x, max_x - p.margin_x
    rows = []
    for node in num_out:
        t, x = node
        i, o = num_in[node], num_out[node]
        censored = (abs(t - lo_t) < tol or abs(t - hi_t) < tol or abs(x - lo_x) < tol or abs(x - hi_x) < tol)
        rows.append({
            "t": float(t), "x": float(x), "num_in": i, "num_out": o,
            "is_generation": int(i == 0 and o > 0),
            "is_absorption": int(o == 0 and i > 0),
            "is_merging": int(i > 1),
            "is_splitting": int(o > 1),
            "censored": int(censored),
        })
    return pd.DataFrame(rows)


def branch_sizes(nxt, last, cap: int = 60):
    """How substantial are the branches at splitting and merging nodes?

    For a node with several outgoing segments, the size of a branch is the number of nodes reachable
    through that segment (capped). Returns {node: (b2_out, b2_in)}: the size of the second-largest
    outgoing branch and of the second-largest incoming branch (0 if the node has fewer than two).
    A split whose second branch dies after a few vehicles is weak evidence of a wave that really divides.
    """
    def reach(start, graph):
        seen = {start}
        stack = [start]
        while stack and len(seen) < cap:
            u = stack.pop()
            for v in graph.get(u, ()):
                if v not in seen:
                    seen.add(v); stack.append(v)
        return len(seen)

    out = {}
    for node in set(nxt) | set(last):
        b_out = b_in = 0
        ch = nxt.get(node, ())
        if len(ch) > 1:
            b_out = sorted((reach(c, nxt) for c in ch), reverse=True)[1]
        pa = last.get(node, ())
        if len(pa) > 1:
            b_in = sorted((reach(c, last) for c in pa), reverse=True)[1]
        out[node] = (b_out, b_in)
    return out


def annotate_nodes(nodes: pd.DataFrame, info: dict) -> pd.DataFrame:
    """Add speed [m/s], smoothed acceleration [m/s2] and vehicle ID of the slowdown point behind each node.

    Nodes that were clipped to the boundary box are not slowdown points and get NaN / "".
    """
    keys = list(zip(nodes["t"].to_numpy().tolist(), nodes["x"].to_numpy().tolist()))
    nodes["v"] = [float(info["v"].get(k, np.nan)) for k in keys]
    nodes["acc"] = [float(info["acc"].get(k, np.nan)) for k in keys]
    nodes["veh_id"] = [str(info["id"].get(k, "")) for k in keys]
    return nodes


def slowdown_info(lane_data: pd.DataFrame, spd_thresh: float, p: ExtractionParams) -> dict:
    """The slowdown dictionaries of extract_lane without running the connection steps."""
    lm_t, lm_x, lm_v, lm_a, lm_id = find_slowdowns(lane_data, spd_thresh, p)
    info = {"v": {}, "id": {}, "acc": {}}
    for i in range(len(lm_t)):
        key = (float(lm_t[i]), float(lm_x[i]))
        info["v"][key] = lm_v[i]; info["id"][key] = lm_id[i]; info["acc"][key] = lm_a[i]
    return info


def extract_all_lanes(df: pd.DataFrame, bounds, p: ExtractionParams, spd_thresh: Optional[float] = None,
                      lanes=None):
    """Run the extraction on every lane of a window. Returns a dict of results."""
    if spd_thresh is None:
        spd_thresh = float(np.percentile(df["speed-kf"].to_numpy(), p.speed_pct))
    lanes = sorted(df["lane-kf"].unique()) if lanes is None else lanes
    res = {"spd_thresh": spd_thresh, "connections": {}, "slowdowns": {}, "paths": {}, "smoothed": {}, "nodes": []}
    for lane in lanes:
        ld = df[df["lane-kf"] == lane]
        conns, info = extract_lane(ld, spd_thresh, bounds, p)
        res["connections"][lane] = conns
        res["slowdowns"][lane] = info
        num_in, num_out, nxt, last = build_graph(conns)
        paths = paths_between_event_nodes(num_in, num_out, nxt, last)
        res["paths"][lane] = paths
        sm = {}
        for s, ends in paths.items():
            sm[s] = {}
            for e, plist in ends.items():
                sm[s][e] = []
                for path in plist:
                    pt = np.array(path)
                    nt, nx_ = interpolate_path(pt[:, 0], pt[:, 1], dt=p.dt, wd=p.path_smooth_wd)
                    sm[s][e].append((nt, np.round(nx_, 1)))
        res["smoothed"][lane] = sm
        nodes = classify_nodes(num_in, num_out, bounds, p)
        if len(nodes):
            nodes = annotate_nodes(nodes, info)
            bs = branch_sizes(nxt, last)
            keys = list(zip(nodes["t"].to_numpy().tolist(), nodes["x"].to_numpy().tolist()))
            nodes["b2_out"] = [bs.get(k, (0, 0))[0] for k in keys]
            nodes["b2_in"] = [bs.get(k, (0, 0))[1] for k in keys]
            nodes.insert(0, "lane", lane)
            res["nodes"].append(nodes)
    res["nodes"] = pd.concat(res["nodes"], ignore_index=True) if res["nodes"] else pd.DataFrame()
    return res
