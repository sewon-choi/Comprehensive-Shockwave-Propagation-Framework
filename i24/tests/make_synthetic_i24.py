"""Make a small I-24-MOTION-like day pickle with stop-and-go waves, for testing the pipeline.

Each lane is a platoon following a lead vehicle that brakes a few times; vehicles follow
IDM with a little noise so that waves form, grow and sometimes split. Output layout matches
the I-24 MOTION trajectory documents: one row per trajectory with arrays
(timestamp [epoch s], x_position [ft], y_position [ft]), westbound (direction = -1).
"""
import sys

import numpy as np
import pandas as pd


def idm_lane(n_veh, T, dt, rng, brake_times, v0=30.0):
    s0, Th, a_max, b, delta, L = 2.0, 1.2, 1.0, 1.5, 4, 5.0
    gap0 = s0 + v0 * Th + L + 5
    x = -np.arange(n_veh) * gap0
    v = np.full(n_veh, 25.0)
    steps = int(T / dt)
    X = np.empty((steps, n_veh)); V = np.empty((steps, n_veh))
    for k in range(steps):
        t = k * dt
        lead_target = 25.0
        for tb, dur, vb in brake_times:
            if tb <= t < tb + dur:
                lead_target = vb
        acc = np.empty(n_veh)
        acc[0] = np.clip((lead_target - v[0]) * 0.5, -3, 1.5)
        gap = x[:-1] - x[1:] - L
        dv = v[1:] - v[:-1]
        s_star = s0 + np.maximum(0, v[1:] * Th + v[1:] * dv / (2 * np.sqrt(a_max * b)))
        acc[1:] = a_max * (1 - (v[1:] / v0) ** delta - (s_star / np.maximum(gap, 0.1)) ** 2)
        acc[1:] += rng.normal(0, 0.3, n_veh - 1)
        v = np.maximum(v + acc * dt, 0.0)
        x = x + v * dt
        X[k] = x; V[k] = v
    return X


def main(out_path, seed=0):
    rng = np.random.default_rng(seed)
    dt_sim, T = 0.04, 420.0
    t0_epoch = 1669809600.0  # 2022-11-30 12:00 UTC (06:00 CST)
    lanes = {1: [(40, 8, 4.0), (200, 6, 8.0)], 2: [(70, 10, 3.0), (260, 8, 6.0)]}
    rows = []
    x_start_ft = 62000.0
    for lane, brakes in lanes.items():
        X = idm_lane(220, T, dt_sim, rng, brakes)
        X = X - X[0, 0] + 2600.0  # leader starts just past the observed stretch
        t = t0_epoch + np.arange(X.shape[0]) * dt_sim
        y_c = -12.0 * lane + 6.0
        for j in range(X.shape[1]):
            s = X[:, j]
            on = (s >= 0) & (s <= 2500)  # observed stretch: 2.5 km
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
    df.to_pickle(out_path)
    print(f"wrote {len(df)} trajectories to {out_path}")


if __name__ == "__main__":
    main(sys.argv[1])
