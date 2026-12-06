"""Check that wave_extraction.extract_lane gives the same segments as microscopic_extraction.ipynb.

Runs the notebook's own cells 7-11 (slowdowns, connections, cleaning, filtering) on one window
file written by `i24_pipeline.py convert`, then the ported code with the same bounds and
speed threshold, and compares the per-lane segment lists.

usage: python i24/tests/parity_with_notebook.py <window.pkl> <meta.json>
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "i24"))
from wave_extraction import ExtractionParams, extract_lane  # noqa: E402


def notebook_cells():
    nb = json.load(open(ROOT / "microscopic_extraction.ipynb"))
    return ["".join(c["source"]) for c in nb["cells"]]


def main(win_path, meta_path):
    meta = json.load(open(meta_path))
    w = next(x for x in meta["windows"] if x["file"] == Path(win_path).name)
    rel_data = pd.read_pickle(win_path)
    cells = notebook_cells()
    ns = {"rel_data": rel_data, "min_t": w["min_t"], "max_t": w["max_t"],
          "min_x": 0.0, "max_x": meta["dist_max_m"], "lanes": sorted(rel_data["lane-kf"].unique())}
    exec(cells[1], ns)                 # imports
    for i in (7, 8, 9, 10, 11):        # helpers, params, extraction
        exec(cells[i], ns)
    nb_conns = ns["all_connections_by_lane"]
    spd_thresh = ns["spd_thresh"]

    p = ExtractionParams()
    bounds = (w["min_t"], w["max_t"], 0.0, meta["dist_max_m"])
    ok = True
    for lane in ns["lanes"]:
        mine, _ = extract_lane(rel_data[rel_data["lane-kf"] == lane], spd_thresh, bounds, p)
        a = sorted((float(c[0][0]), round(float(c[0][1]), 6), float(c[1][0]), round(float(c[1][1]), 6)) for c in nb_conns[lane])
        b = sorted((float(c[0][0]), round(float(c[0][1]), 6), float(c[1][0]), round(float(c[1][1]), 6)) for c in mine)
        same = a == b
        ok &= same
        print(f"lane {lane}: notebook {len(a)} segments, port {len(b)} segments, identical={same}")
        if not same:
            sa, sb = set(a), set(b)
            print("  only notebook:", sorted(sa - sb)[:5])
            print("  only port:", sorted(sb - sa)[:5])
    print("PARITY OK" if ok else "PARITY FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1], sys.argv[2]))
