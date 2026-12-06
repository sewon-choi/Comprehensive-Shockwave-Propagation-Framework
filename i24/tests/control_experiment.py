"""Control experiment: what does trajectory fragmentation do to the extracted waves, and does stitching undo it?

The same synthetic traffic (make_synthetic_i24.py) is processed three ways:
  complete     every vehicle is one trajectory                      (reference)
  fragmented   trajectories cut into pieces like raw tracking output (no stitching)
  stitched     the fragmented data after `convert --stitch`

Nodes of the fragmented / stitched runs are matched to the reference (same lane, within 1 s and 10 m).
Results are printed and written to <workdir>/control_experiment.json.

usage: python i24/tests/control_experiment.py <workdir> [--seeds 0 1 2] [--min-decel 0.2]
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
import i24_pipeline  # noqa: E402
import make_synthetic_i24  # noqa: E402

TYPES = ["is_generation", "is_absorption", "is_merging", "is_splitting"]


def run(pkl, out, stitch, min_decel, quiet=True, extra=()):
    import contextlib
    import io
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf if quiet else sys.stdout):
        args = ["convert", str(pkl), "--out", str(out), "--lane-mode", "peaks"]
        if stitch:
            args += ["--stitch", "--stitch-eval", "300"]
        i24_pipeline.main(args)
        i24_pipeline.main(["extract", str(out), "--min-decel", str(min_decel), *extra])
    nodes = pd.read_csv(out / "wave_nodes.csv")
    meta = json.load(open(out / "meta.json"))
    return nodes, meta


def match_share(a, b, tt=1.0, tx=10.0):
    """Share of nodes in a that have a node of b in the same lane within tt seconds and tx metres."""
    if len(a) == 0:
        return float("nan")
    hit = 0
    for lane in sorted(set(a["lane"])):
        A = a[a["lane"] == lane][["t", "x"]].to_numpy() / [tt, tx]
        B = b[b["lane"] == lane][["t", "x"]].to_numpy() / [tt, tx]
        if len(A) and len(B):
            hit += int((cKDTree(B).query(A, distance_upper_bound=1.0, p=np.inf)[0] < np.inf).sum())
    return hit / len(a)


def chains(nodes):
    """Number of wave chains ~ generation nodes; mean nodes per chain."""
    g = int(nodes["is_generation"].sum())
    return g, (len(nodes) / g if g else float("nan"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("workdir")
    ap.add_argument("--seeds", type=int, nargs="*", default=[0, 1, 2])
    ap.add_argument("--min-decel", type=float, default=0.0)
    ap.add_argument("--min-branch", type=int, default=10)
    ap.add_argument("--edge-s", type=float, default=0.0)
    ap.add_argument("--skip-filled", action="store_true")
    ap.add_argument("--out-name", default=None)
    a = ap.parse_args()
    work = Path(a.workdir)
    work.mkdir(parents=True, exist_ok=True)
    rows = []
    for seed in a.seeds:
        d = work / f"seed{seed}"
        d.mkdir(exist_ok=True)
        if not (d / "complete.pkl").exists():
            make_synthetic_i24.main(str(d / "complete.pkl"), seed=seed)
            make_synthetic_i24.main(str(d / "fragmented.pkl"), seed=seed, fragmented=True)
        ref, _ = run(d / "complete.pkl", d / f"complete_md{a.min_decel}", False, a.min_decel)
        extra = (["--edge-s", str(a.edge_s)] if a.edge_s > 0 else []) + (["--skip-filled"] if a.skip_filled else [])
        for name, pkl, stitch in (("complete", "complete.pkl", False), ("fragmented", "fragmented.pkl", False),
                                  ("stitched", "fragmented.pkl", True)):
            # the reference is always the notebook's extraction on complete trajectories
            nodes, meta = (ref, None) if name == "complete" else run(d / pkl, d / f"{name}_md{a.min_decel}", stitch,
                                                                    a.min_decel, extra=extra)
            g, per = chains(nodes)
            row = {"seed": seed, "run": name, "n_nodes": len(nodes), **{t[3:]: int(nodes[t].sum()) for t in TYPES},
                   "nodes_per_chain": per,
                   "recall": match_share(ref, nodes), "precision": match_share(nodes, ref)}
            for t in ("is_merging", "is_splitting"):
                row[f"recall_{t[3:]}"] = match_share(ref[ref[t] == 1], nodes[nodes[t] == 1], tt=3.0, tx=30.0)
                row[f"precision_{t[3:]}"] = match_share(nodes[nodes[t] == 1], ref[ref[t] == 1], tt=3.0, tx=30.0)
            # sustained events: the second branch has at least MIN_BRANCH nodes
            for t, col in (("merging", "b2_in"), ("splitting", "b2_out")):
                r_s = ref[(ref[f"is_{t}"] == 1) & (ref[col] >= a.min_branch)]
                n_s = nodes[(nodes[f"is_{t}"] == 1) & (nodes[col] >= a.min_branch)]
                row[f"{t}_sus"] = len(n_s)
                row[f"recall_{t}_sus"] = match_share(r_s, n_s, tt=3.0, tx=30.0)
                row[f"precision_{t}_sus"] = match_share(n_s, r_s, tt=3.0, tx=30.0)
            if meta and meta.get("stitch"):
                st = meta["stitch"]
                row["n_fragments"] = st["n_before"]; row["n_trajectories"] = st["n_after"]
                row["cut_restored_4s"] = st["cut_test"]["4.0"]["restored"]
                row["cut_wrong_4s"] = st["cut_test"]["4.0"]["end_linked_elsewhere"]
            rows.append(row)
    df = pd.DataFrame(rows)
    pd.set_option("display.width", 320); pd.set_option("display.max_columns", 40)
    print(df.round(3).to_string(index=False))
    num = df.drop(columns=["seed"]).groupby("run", sort=False).mean(numeric_only=True)
    print("\nmean over seeds:\n" + num.round(3).to_string())
    out = work / (a.out_name or f"control_experiment_md{a.min_decel}.json")
    json.dump({"min_decel": a.min_decel, "min_branch": a.min_branch, "edge_s": a.edge_s,
               "skip_filled": a.skip_filled, "runs": rows, "mean": num.reset_index().to_dict("records")},
              open(out, "w"), indent=1, default=float)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
