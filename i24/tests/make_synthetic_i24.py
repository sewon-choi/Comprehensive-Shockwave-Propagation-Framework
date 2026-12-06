"""Make a small I-24-MOTION-like day pickle with stop-and-go waves, for testing the pipeline.

Each lane is a long platoon (IDM with driver heterogeneity and a little noise) that drives through a
2.5 km observed stretch. Near the downstream end a short zone restricts speed at irregular intervals
(as merging traffic at a ramp would), which sends stop-and-go waves upstream through the stretch;
a second, weaker zone mid-stretch starts waves inside the stretch, so that waves also meet. Output layout matches the I-24 MOTION
trajectory documents: one row per trajectory with arrays (timestamp [epoch s], x_position [ft],
y_position [ft]), westbound (direction = -1).

usage: python make_synthetic_i24.py <out.pkl> [--fragmented] [--seed N]
"""
import sys

import numpy as np
import pandas as pd

STRETCH_M = 2500.0
ZONE_M = (2300.0, 2420.0)      # main disturbance, near the downstream end
ZONE2_M = (1150.0, 1250.0)     # weaker, rarer disturbance mid-stretch (waves that start inside the stretch)


def idm_lane(n_veh, T, dt, rng, v_init=15.0):
    """Positions [steps, vehicles] (m along travel); vehicle 0 leads and starts just past the stretch."""
    s0, b, delta, L = 2.0, 1.5, 4, 5.0
    v0 = rng.uniform(28.0, 32.0, n_veh)
    Th = rng.uniform(1.0, 1.5, n_veh)
    a_max = rng.uniform(0.8, 1.3, n_veh)
    gap_eq = (s0 + v_init * Th) / np.sqrt(1.0 - (v_init / v0) ** delta)
    x = STRETCH_M + 100.0 - np.r_[0.0, np.cumsum(gap_eq[1:] + L)]
    v = np.full(n_veh, v_init)
    steps = int(T / dt)
    # speed restriction in the zone: open phases alternate with restricted phases
    vz = np.full(steps, np.inf)
    t = rng.uniform(20.0, 40.0)
    while t < T:
        dur = rng.uniform(6.0, 14.0)
        vz[int(t / dt):int((t + dur) / dt)] = rng.uniform(3.0, 9.0)
        t += dur + rng.uniform(40.0, 110.0)
    vz2 = np.full(steps, np.inf)
    t = rng.uniform(60.0, 150.0)
    while t < T:
        dur = rng.uniform(5.0, 10.0)
        vz2[int(t / dt):int((t + dur) / dt)] = rng.uniform(5.0, 10.0)
        t += dur + rng.uniform(80.0, 200.0)
    X = np.empty((steps, n_veh), dtype=np.float32)
    sq = 2.0 * np.sqrt(a_max * b)
    for k in range(steps):
        v_des = np.where((x >= ZONE_M[0]) & (x < ZONE_M[1]), np.minimum(v0, vz[k]), v0)
        v_des = np.where((x >= ZONE2_M[0]) & (x < ZONE2_M[1]), np.minimum(v_des, vz2[k]), v_des)
        gap = np.r_[1e6, x[:-1] - x[1:] - L]
        dv = np.r_[0.0, v[1:] - v[:-1]]
        s_star = s0 + np.maximum(0.0, v * Th + v * dv / sq)
        acc = a_max * (1.0 - (v / v_des) ** delta - (s_star / np.maximum(gap, 0.1)) ** 2)
        acc += rng.normal(0.0, 0.3, n_veh)
        acc = np.clip(acc, -4.0, 2.0)
        v = np.maximum(v + acc * dt, 0.0)
        x = x + v * dt
        X[k] = x
    return X


def fragment(df, rng, median_s=7.0, sigma=1.1, mean_gap_s=1.5, max_gap_s=6.0, p_overlap=0.16, offset_ft=1.0):
    """Cut every trajectory into pieces with new IDs, like raw tracking output.

    Piece durations are log-normal (median `median_s`), pieces are separated by unobserved gaps
    (exponential, mean `mean_gap_s`) or, with probability `p_overlap`, double-tracked for 0.3-1.5 s.
    Every piece gets its own small position offset. IDs are `<vehicle>_fNN`, so the truth is recoverable.
    """
    rows = []
    for _, r in df.iterrows():
        t, x, y = r["timestamp"], r["x_position"], r["y_position"]
        i, piece = 0, 0
        while i < len(t) - 3:
            dur = max(0.5, rng.lognormal(np.log(median_s), sigma))
            j = int(np.searchsorted(t, t[i] + dur))
            j = min(max(j, i + 3), len(t))
            rows.append({"_id": f"{r['_id']}_f{piece:02d}", "timestamp": t[i:j],
                         "x_position": x[i:j] + rng.normal(0, offset_ft),
                         "y_position": y[i:j] + rng.normal(0, 0.3), "direction": r["direction"],
                         "first_timestamp": t[i], "last_timestamp": t[j - 1]})
            if j >= len(t):
                break
            if rng.random() < p_overlap:
                nxt = t[j - 1] - rng.uniform(0.3, 1.5)
            else:
                nxt = t[j - 1] + min(max_gap_s, max(0.08, rng.exponential(mean_gap_s)))
            i = max(int(np.searchsorted(t, nxt)), i + 1)
            piece += 1
    return pd.DataFrame(rows)


def main(out_path, seed=0, fragmented=False, n_veh=650, T=900.0):
    rng = np.random.default_rng(seed)
    dt_sim = 0.04
    t0_epoch = 1669809600.0  # 2022-11-30 12:00 UTC (06:00 CST)
    rows = []
    x_start_ft = 62000.0
    for lane in (1, 2):
        X = idm_lane(n_veh, T, dt_sim, rng)
        t = t0_epoch + np.arange(X.shape[0]) * dt_sim
        y_c = -12.0 * lane + 6.0
        for j in range(X.shape[1]):
            s = X[:, j].astype(np.float64)
            on = (s >= 0) & (s <= STRETCH_M)
            if on.sum() < 50:
                continue
            idx = np.flatnonzero(on)
            ts, ss = t[idx], s[idx]
            rows.append({
                "_id": f"L{lane}_V{j:03d}", "timestamp": ts,
                "x_position": x_start_ft - ss / 0.3048,  # westbound: x decreases
                "y_position": y_c + rng.normal(0, 0.4, len(ts)),
                "direction": -1, "first_timestamp": ts[0], "last_timestamp": ts[-1],
            })
    df = pd.DataFrame(rows)
    if fragmented:
        df = fragment(df, rng)
    df.to_pickle(out_path)
    print(f"wrote {len(df)} trajectories to {out_path}")


if __name__ == "__main__":
    args = sys.argv[1:]
    seed = int(args[args.index("--seed") + 1]) if "--seed" in args else 0
    main(args[0], seed=seed, fragmented="--fragmented" in args)
