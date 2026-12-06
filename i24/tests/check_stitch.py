"""Score the fragment linker against the truth on a synthetic fragmented day.

usage: python i24/tests/check_stitch.py <fragmented day.pkl made by make_synthetic_i24.py --fragmented>
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from stitch import StitchParams, build_frags, dedupe, find_links, merge  # noqa: E402


def main(path, max_gap_s=4.0):
    df = pd.read_pickle(path)
    dt = 0.1
    trajs = []
    for _, r in df.iterrows():
        t, x, y = r["timestamp"], r["x_position"], r["y_position"]
        k0, k1 = int(np.ceil(t[0] / dt)), int(np.floor(t[-1] / dt))
        if k1 - k0 < 2:
            continue
        kk = np.arange(k0, k1 + 1)
        trajs.append((r["_id"], kk, np.interp(kk * dt, t, x), np.interp(kk * dt, t, y)))
    x_ref = max(tr[2].max() for tr in trajs)
    p = StitchParams(max_gap_s=max_gap_s)
    fr = build_frags(trajs, lambda x: -(x - x_ref) * 0.3048)
    n0 = len(fr)
    fr, n_drop = dedupe(fr, p)
    print(f"{n0} fragments, {n_drop} duplicate samples dropped, {len(fr)} pieces")
    veh = lambda s: s.split("_f")[0]  # noqa: E731
    tot_links = good = 0
    for it in range(p.passes):
        links, st = find_links(fr, p)
        idx = np.flatnonzero(links >= 0)
        ok = sum(veh(fr.ids[i]) == veh(fr.ids[links[i]]) for i in idx)
        tot_links += len(idx); good += ok
        print(f"pass {it + 1}: {len(idx)} links, {len(idx) - ok} join different vehicles")
        if len(idx) == 0:
            break
        fr, _, _ = merge(fr, links, p)
    n_veh = len({veh(i) for i in fr.ids})
    print(f"after: {len(fr)} trajectories for {n_veh} vehicles; "
          f"link precision {good / max(tot_links, 1):.4f}; median duration {np.median(fr.n) * dt:.1f} s")


if __name__ == "__main__":
    main(sys.argv[1], *(float(v) for v in sys.argv[2:]))
