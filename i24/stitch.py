"""Link tracking fragments that belong to the same vehicle.

The I-24 MOTION day pickles used here hold tracking fragments: a vehicle that crosses the
corridor appears as many short trajectories with different IDs (median about 10 s), with
gaps of a few seconds between them and short double-tracked stretches at camera hand-overs.
The shockwave extraction follows vehicles (slowdown points per vehicle, leader / follower by
ID), so fragments break wave chains.

Everything works on the common 0.1 s grid, after resampling:

  1. De-duplication. Two samples at the same time step within `dup_x_m` along the road and
     `dup_y_ft` laterally are the same vehicle tracked twice; the sample of the fragment that
     started later is dropped.
  2. Gap links. The end of fragment i is linked to the start of fragment j when j starts
     1..max_gap steps later, at the position predicted from the mean of the two end speeds
     (exact for constant acceleration), at the same lateral position, and when every vehicle
     that is observed at both times stays on the same side (no overtaking inside a lane).
     A link is accepted only if it is the best candidate for both the end and the start and
     clearly better than the runner-up on both sides.
  3. Merging. Linked fragments become one trajectory; the gap is filled with a cubic Hermite
     curve that matches position and speed on both sides (linear if that would move backwards).
     A position offset between the two tracks that the gap cannot explain (two cameras do not
     place a vehicle at exactly the same spot) is spread over up to `blend_steps` samples on
     both sides, so that the joint does not look like a sudden speed change.

`evaluate_cuts` measures link accuracy on the data itself: long fragments are cut, a gap of
known length is removed, and the linker is scored on whether it restores exactly those links.

Coordinates: s [m] increases along travel, y [ft] lateral, k = integer time step.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict

import numpy as np


@dataclass
class StitchParams:
    dt: float = 0.1
    dup_x_m: float = 3.5         # same time step, closer than this along the road ...
    dup_y_ft: float = 4.0        # ... and laterally: the same vehicle tracked twice
    max_gap_s: float = 4.0       # longest unobserved gap that may be bridged
    tol_x0_m: float = 2.0        # longitudinal tolerance at zero gap
    tol_x_acc: float = 0.5       # extra tolerance per s^2 of gap [m/s^2]
    tol_y_ft: float = 5.0        # lateral tolerance
    tol_v0: float = 2.0          # speed mismatch tolerance at zero gap [m/s]
    tol_v_acc: float = 2.0       # extra speed tolerance per second of gap [m/s^2]
    v_max: float = 45.0          # no vehicle is faster than this [m/s]
    order_slack_m: float = 1.0   # slack in the keep-your-order test
    order_reach_m: float = 120.0  # how far ahead / behind persisting neighbours are looked for
    ratio: float = 2.0           # runner-up cost must exceed ratio * best + ratio_abs
    ratio_abs: float = 0.25
    end_window: int = 10         # steps used for the speed / lateral position at fragment ends
    min_len: int = 3             # pieces shorter than this many steps are dropped
    passes: int = 3
    blend_steps: int = 100       # a position offset at a joint is spread over this many steps per side
    blend_acc: float = 0.5       # offset a gap may absorb itself: 0.5 * blend_acc * gap^2 [m]

    def to_dict(self):
        return asdict(self)


class _Frags:
    """Fragments on the grid, stored flat. Fragment f owns rows lo[f]:hi[f] (consecutive time steps)."""

    def __init__(self, ids, k0, lengths, S, Y, M=None):
        self.ids = list(ids)
        self.k0 = np.asarray(k0, dtype=np.int64)
        self.n = np.asarray(lengths, dtype=np.int64)
        self.lo = np.r_[0, np.cumsum(self.n)[:-1]].astype(np.int64) if len(self.n) else np.zeros(0, np.int64)
        self.hi = self.lo + self.n
        self.k1 = self.k0 + self.n - 1
        self.S = np.asarray(S, dtype=np.float64)
        self.Y = np.asarray(Y, dtype=np.float32)
        # 1 where the sample was interpolated across a gap (not observed)
        self.M = np.zeros(len(self.S), dtype=np.uint8) if M is None else np.asarray(M, dtype=np.uint8)

    def __len__(self):
        return len(self.ids)

    def rows(self):
        """Flat arrays K (time step) and F (fragment index) aligned with S and Y."""
        F = np.repeat(np.arange(len(self.ids), dtype=np.int64), self.n)
        K = np.arange(len(self.S), dtype=np.int64) - np.repeat(self.lo, self.n) + np.repeat(self.k0, self.n)
        return K, F

    def pos(self, f, k):
        return self.S[self.lo[f] + (k - self.k0[f])]


def build_frags(trajs, to_s):
    """trajs: list of (id, k [int array], x, y). Pieces are split where time steps are not consecutive."""
    ids, k0, n, S, Y = [], [], [], [], []
    for vid, kk, x, y in trajs:
        s = to_s(np.asarray(x, dtype=np.float64))
        cuts = np.flatnonzero(np.diff(kk) != 1) + 1
        bounds = np.r_[0, cuts, len(kk)]
        for a, b in zip(bounds[:-1], bounds[1:]):
            if b - a < 2:
                continue
            ids.append(vid if len(bounds) == 2 else f"{vid}#{a}")
            k0.append(int(kk[a])); n.append(int(b - a))
            S.append(s[a:b]); Y.append(np.asarray(y[a:b], dtype=np.float32))
    return _Frags(ids, k0, n, np.concatenate(S) if S else [], np.concatenate(Y) if Y else [])


def dedupe(fr: _Frags, p: StitchParams):
    """Drop double-tracked samples; returns (new fragments, number of dropped samples)."""
    K, F = fr.rows()
    order = np.lexsort((fr.S, K))
    Ks, Ss, Ys, Fs = K[order], fr.S[order], fr.Y[order], F[order]
    start = fr.k0[Fs]
    length = fr.n[Fs]
    drop_sorted = np.zeros(len(Ks), dtype=bool)
    for off in (1, 2, 3, 4):
        same = (Ks[off:] == Ks[:-off]) & ((Ss[off:] - Ss[:-off]) <= p.dup_x_m) \
            & (np.abs(Ys[off:] - Ys[:-off]) <= p.dup_y_ft) & (Fs[off:] != Fs[:-off])
        idx = np.flatnonzero(same)
        if len(idx) == 0:
            continue
        a, b = idx, idx + off
        # drop the sample of the fragment that started later (tie: the shorter one, then the higher index)
        later_b = (start[b] > start[a]) | ((start[b] == start[a]) & ((length[b] < length[a]) |
                                                                    ((length[b] == length[a]) & (Fs[b] > Fs[a]))))
        drop_sorted[np.where(later_b, b, a)] = True
    n_drop = int(drop_sorted.sum())
    if n_drop == 0:
        return fr, 0
    drop = np.zeros(len(Ks), dtype=bool)
    drop[order] = drop_sorted
    keep = ~drop
    # contiguous kept runs inside each fragment become the new fragments
    brk = np.ones(len(keep), dtype=bool)
    brk[1:] = (F[1:] != F[:-1]) | (~keep[:-1])
    run_start = np.flatnonzero(keep & brk)
    nxt_drop_or_end = np.flatnonzero(keep & np.r_[(F[1:] != F[:-1]) | (~keep[1:]), True])
    ids, k0, n, S, Y, M = [], [], [], [], [], []
    count = {}
    for a, b in zip(run_start, nxt_drop_or_end + 1):
        if b - a < p.min_len:
            continue
        f = int(F[a])
        c = count.get(f, 0)
        count[f] = c + 1
        ids.append(fr.ids[f] if c == 0 else f"{fr.ids[f]}~{c}")
        k0.append(int(K[a])); n.append(int(b - a)); S.append(fr.S[a:b]); Y.append(fr.Y[a:b]); M.append(fr.M[a:b])
    return _Frags(ids, k0, n, np.concatenate(S), np.concatenate(Y), np.concatenate(M)), n_drop


class _Snapshots:
    """All samples sorted by (time step, position): rows of step k are off[k-kmin]:off[k-kmin+1]."""

    def __init__(self, fr: _Frags):
        K, F = fr.rows()
        order = np.lexsort((fr.S, K))
        self.S = fr.S[order].astype(np.float32)
        self.Y = fr.Y[order]
        self.F = F[order].astype(np.int32)
        Ks = K[order]
        self.kmin = int(Ks[0]) if len(Ks) else 0
        kmax = int(Ks[-1]) if len(Ks) else 0
        self.off = np.searchsorted(Ks, np.arange(self.kmin, kmax + 2))

    def at(self, k):
        i = k - self.kmin
        if i < 0 or i + 1 >= len(self.off):
            return 0, 0
        return int(self.off[i]), int(self.off[i + 1])


def _end_states(fr: _Frags, p: StitchParams):
    nf = len(fr)
    w = np.minimum(p.end_window, fr.n - 1)
    w = np.maximum(w, 1)
    se = fr.S[fr.hi - 1]; ss = fr.S[fr.lo]
    ve = (se - fr.S[fr.hi - 1 - w]) / (w * p.dt)
    vs = (fr.S[fr.lo + w] - ss) / (w * p.dt)
    ye = np.empty(nf, dtype=np.float32); ys = np.empty(nf, dtype=np.float32)
    for f in range(nf):
        ye[f] = np.median(fr.Y[fr.hi[f] - 1 - w[f]:fr.hi[f]])
        ys[f] = np.median(fr.Y[fr.lo[f]:fr.lo[f] + w[f] + 1])
    return ss, se, vs, ve, ys, ye


def _order_ok(fr, snap, i, j, ke, ks, se, ss, ye, p):
    """Vehicles seen at both ke and ks, in the same lane, must stay on the same side of the linked vehicle."""
    a, b = snap.at(ke)
    if b <= a:
        return True
    S = snap.S[a:b]
    pos = int(np.searchsorted(S, se))
    for direction in (1, -1):
        found = 0
        r = pos if direction == 1 else pos - 1
        while 0 <= r < len(S) and found < 2:
            ds = float(S[r]) - se
            if abs(ds) > p.order_reach_m:
                break
            m = int(snap.F[a + r])
            if m != i and m != j and abs(float(snap.Y[a + r]) - ye) <= p.tol_y_ft and fr.k1[m] >= ks and \
                    ((ds >= 0) == (direction == 1)):
                sm = fr.pos(m, ks)
                if direction == 1 and sm < ss - p.order_slack_m:
                    return False
                if direction == -1 and sm > ss + p.order_slack_m:
                    return False
                found += 1
            r += direction
    return True


def find_links(fr: _Frags, p: StitchParams):
    """links[i] = fragment continuing fragment i (or -1), with statistics of the accepted links."""
    nf = len(fr)
    ss, se, vs, ve, ys, ye = _end_states(fr, p)
    snap = _Snapshots(fr)
    gmax = int(round(p.max_gap_s / p.dt))
    order = np.argsort(fr.k0, kind="stable")
    k0_sorted = fr.k0[order]

    pi, pj, pc, pgap, pres = [], [], [], [], []
    for i in range(nf):
        ke = int(fr.k1[i])
        lo = np.searchsorted(k0_sorted, ke + 1, side="left")
        hi = np.searchsorted(k0_sorted, ke + gmax + 1, side="right")   # up to gmax missing steps
        if hi <= lo:
            continue
        cand = order[lo:hi]
        gap = (fr.k0[cand] - ke) * p.dt
        adv = ss[cand] - se[i]
        res = adv - 0.5 * (ve[i] + vs[cand]) * gap
        dy = ys[cand] - ye[i]
        dv = vs[cand] - ve[i]
        tol_x = p.tol_x0_m + p.tol_x_acc * gap ** 2
        tol_v = p.tol_v0 + p.tol_v_acc * gap
        ok = (np.abs(res) <= tol_x) & (np.abs(dy) <= p.tol_y_ft) & (np.abs(dv) <= tol_v) \
            & (adv >= -p.order_slack_m) & (adv <= p.v_max * gap + p.tol_x0_m)
        if not ok.any():
            continue
        for c in np.flatnonzero(ok):
            j = int(cand[c])
            if not _order_ok(fr, snap, i, j, ke, int(fr.k0[j]), float(se[i]), float(ss[j]), float(ye[i]), p):
                continue
            cost = (res[c] / tol_x[c]) ** 2 + (dy[c] / p.tol_y_ft) ** 2 + (dv[c] / tol_v[c]) ** 2 \
                + 0.25 * gap[c] / p.max_gap_s
            pi.append(i); pj.append(j); pc.append(float(cost)); pgap.append(float(gap[c])); pres.append(float(res[c]))

    links = np.full(nf, -1, dtype=np.int64)
    stats = {"n_fragments": int(nf), "n_candidate_pairs": len(pi), "n_links": 0}
    if not pi:
        return links, stats
    pi = np.array(pi); pj = np.array(pj); pc = np.array(pc); pgap = np.array(pgap); pres = np.array(pres)

    k0, k1 = fr.k0, fr.k1

    def choose(rows, other, for_end):
        """Pick the partner for one fragment end (for_end) or start among its candidate pairs `rows`.

        Candidates that overlap in time are alternatives (different vehicles): the best one must beat them
        clearly. Candidates that follow one another in time may be pieces of the same vehicle: the nearest
        in time is taken, so that a chain A -> B -> C is linked as A-B and B-C, never A-C.
        """
        cost = pc[rows]
        cand = other[rows]
        b = int(np.argmin(cost))

        def clear(c):
            ov = (k0[cand] <= k1[cand[c]]) & (k0[cand[c]] <= k1[cand])
            ov[c] = False
            return not np.any(cost[ov] < p.ratio * cost[c] + p.ratio_abs)

        if not clear(b):
            return -1
        if for_end:
            seq = np.flatnonzero(k1[cand] < k0[cand[b]])          # starts that also end before b starts
            if len(seq):
                e = int(seq[np.argmin(k0[cand[seq]])])
                return int(rows[e]) if clear(e) else -1
        else:
            seq = np.flatnonzero(k0[cand] > k1[cand[b]])          # ends of fragments that began after b ended
            if len(seq):
                e = int(seq[np.argmax(k1[cand[seq]])])
                return int(rows[e]) if clear(e) else -1
        return int(rows[b])

    def groups(keys):
        o = np.argsort(keys, kind="stable")
        ks_ = keys[o]
        cuts = np.flatnonzero(np.diff(ks_)) + 1
        return np.split(o, cuts)

    pick_i = {}
    for rows in groups(pi):
        pick_i[int(pi[rows[0]])] = choose(rows, pj, True)
    acc = []
    for rows in groups(pj):
        r = choose(rows, pi, False)
        if r >= 0 and pick_i.get(int(pi[r]), -1) == r:
            links[pi[r]] = pj[r]
            acc.append(r)
    acc = np.array(acc, dtype=np.int64)
    q = lambda v: [float(x) for x in np.percentile(v, [5, 25, 50, 75, 95])] if len(v) else []  # noqa: E731
    stats.update({
        "n_links": int(len(acc)),
        "link_gap_s_q05_25_50_75_95": q(pgap[acc]),
        "link_residual_m_q05_25_50_75_95": q(pres[acc]),
    })
    return links, stats


def merge(fr: _Frags, links, p: StitchParams):
    """Concatenate linked fragments, filling the gaps. Returns (fragments, filled steps, joint offsets [m])."""
    nf = len(fr)
    has_prev = np.zeros(nf, dtype=bool)
    has_prev[links[links >= 0]] = True
    ids, k0, n, S, Y, M = [], [], [], [], [], []
    n_fill = 0
    offsets = []
    for i in range(nf):
        if has_prev[i]:
            continue
        ps = [fr.S[fr.lo[i]:fr.hi[i]]]; py = [fr.Y[fr.lo[i]:fr.hi[i]]]; pm = [fr.M[fr.lo[i]:fr.hi[i]]]
        cur, j = i, links[i]
        while j >= 0:
            g = int(fr.k0[j] - fr.k1[cur] - 1)   # missing steps
            sj = fr.S[fr.lo[j]:fr.hi[j]]; yj = fr.Y[fr.lo[j]:fr.hi[j]]
            s0, s1 = ps[-1][-1], sj[0]
            w0 = min(p.end_window, len(ps[-1]) - 1); w1 = min(p.end_window, len(sj) - 1)
            v0 = (s0 - ps[-1][-1 - w0]) / (w0 * p.dt) if w0 > 0 else 0.0
            v1 = (sj[w1] - s1) / (w1 * p.dt) if w1 > 0 else 0.0
            T = (g + 1) * p.dt
            # offset between the two tracks beyond what the gap itself can explain
            res = (s1 - s0) - 0.5 * (v0 + v1) * T
            exc = float(np.sign(res) * max(abs(res) - 0.5 * p.blend_acc * T * T, 0.0))
            offsets.append(exc)
            if abs(exc) > 0.05:
                b0 = min(p.blend_steps, len(ps[-1]) - 1); b1 = min(p.blend_steps, len(sj) - 1)
                if b0 > 0 and b1 > 0:
                    prev = ps[-1].copy()
                    prev[-b0:] += 0.5 * exc * np.arange(1, b0 + 1) / b0
                    ps[-1] = prev
                    sj = sj.copy()
                    sj[:b1] -= 0.5 * exc * (1.0 - np.arange(b1) / b1)
                    s0, s1 = ps[-1][-1], sj[0]
            if g > 0:
                u = np.arange(1, g + 1) / (g + 1)
                h = ((2 * u ** 3 - 3 * u ** 2 + 1) * s0 + (u ** 3 - 2 * u ** 2 + u) * T * v0
                     + (-2 * u ** 3 + 3 * u ** 2) * s1 + (u ** 3 - u ** 2) * T * v1)
                full = np.r_[s0, h, s1]
                if np.any(np.diff(full) < -1e-6):
                    h = s0 + (s1 - s0) * u
                ps.append(h); py.append((py[-1][-1] + (yj[0] - py[-1][-1]) * u).astype(np.float32))
                pm.append(np.ones(g, dtype=np.uint8))
                n_fill += g
            ps.append(sj); py.append(yj); pm.append(fr.M[fr.lo[j]:fr.hi[j]])
            cur, j = j, links[j]
        s_all = np.concatenate(ps)
        ids.append(fr.ids[i]); k0.append(int(fr.k0[i])); n.append(len(s_all)); S.append(s_all); Y.append(np.concatenate(py))
        M.append(np.concatenate(pm))
    return _Frags(ids, k0, n, np.concatenate(S), np.concatenate(Y), np.concatenate(M)), n_fill, np.array(offsets)


def unlinked_report(fr: _Frags, links, p: StitchParams, n_sample=20000, seed=0):
    """Why do fragment ends stay unlinked? For a sample of them, look for the nearest start with relaxed gates.

    no_candidate        nothing starts nearby within 2 x max_gap: the vehicle was lost (coverage gap, exit)
    within_gates        a start passes the normal gates but lost on order / ambiguity / mutual choice
    within_2x_gates     a start passes only with doubled tolerances (would be gained by loosening)
    beyond_2x_gates     a start exists in the same lane within 2 x max_gap but does not fit
    """
    rng = np.random.default_rng(seed)
    ss, se, vs, ve, ys, ye = _end_states(fr, p)
    gmax = int(round(p.max_gap_s / p.dt))
    order = np.argsort(fr.k0, kind="stable")
    k0_sorted = fr.k0[order]
    k_last = int(fr.k1.max())
    idx = np.flatnonzero((links < 0) & (fr.k1 < k_last - 2 * gmax))
    if len(idx) == 0:
        return {}
    pick = rng.choice(idx, size=min(n_sample, len(idx)), replace=False)
    cls = {"no_candidate": 0, "within_gates": 0, "within_2x_gates": 0, "beyond_2x_gates": 0}
    best = []
    for i in pick:
        ke = int(fr.k1[i])
        lo = np.searchsorted(k0_sorted, ke + 1, side="left")
        hi = np.searchsorted(k0_sorted, ke + 2 * gmax + 1, side="right")
        cand = order[lo:hi]
        if len(cand) == 0:
            cls["no_candidate"] += 1
            continue
        gap = (fr.k0[cand] - ke) * p.dt
        adv = ss[cand] - se[i]
        res = adv - 0.5 * (ve[i] + vs[cand]) * gap
        dy = np.abs(ys[cand] - ye[i])
        dv = np.abs(vs[cand] - ve[i])
        tol_x = p.tol_x0_m + p.tol_x_acc * gap ** 2
        tol_v = p.tol_v0 + p.tol_v_acc * gap
        near = (dy <= 2 * p.tol_y_ft) & (adv >= -5.0) & (adv <= p.v_max * gap + 5.0)
        if not near.any():
            cls["no_candidate"] += 1
            continue
        score = np.maximum.reduce([np.abs(res) / tol_x, dy / p.tol_y_ft, dv / tol_v])
        score[~near] = np.inf
        c = int(np.argmin(score))
        if score[c] <= 1.0 and gap[c] <= p.max_gap_s + 1e-9:
            cls["within_gates"] += 1
        elif score[c] <= 2.0:
            cls["within_2x_gates"] += 1
        else:
            cls["beyond_2x_gates"] += 1
        best.append((gap[c], abs(res[c]), dy[c], dv[c]))
    tot = len(pick)
    out = {"n_unlinked_ends": int(len(idx)), "n_sampled": int(tot)}
    out.update({k: v / tot for k, v in cls.items()})
    if best:
        b = np.array(best)
        for name, col in (("gap_s", 0), ("abs_residual_m", 1), ("abs_dy_ft", 2), ("abs_dv_mps", 3)):
            out[f"nearest_start_{name}_q25_50_75_95"] = [float(v) for v in np.percentile(b[:, col], [25, 50, 75, 95])]
    # where along the road do trajectories end without a continuation? (500 m bins)
    edges = np.arange(0.0, max(float(se.max()), 500.0) + 500.0, 500.0)
    out["unlinked_end_position_hist_500m"] = np.histogram(se[idx], bins=edges)[0].tolist()
    out["all_end_position_hist_500m"] = np.histogram(se, bins=edges)[0].tolist()
    return out


def evaluate_cuts(fr: _Frags, p: StitchParams, n_cuts=3000, gaps_s=(0.5, 1.0, 2.0, 3.0, 4.0), seed=0):
    """Cut long fragments, remove a gap of known length, and score the linker on restoring the cuts."""
    rng = np.random.default_rng(seed)
    margin = 30
    gmax_steps = int(round(max(gaps_s) / p.dt))
    eligible = np.flatnonzero(fr.n >= 2 * margin + gmax_steps + 10)
    if len(eligible) == 0:
        return {}
    chosen = rng.choice(eligible, size=min(n_cuts, len(eligible)), replace=False)
    gap_of = {int(f): float(gaps_s[c % len(gaps_s)]) for c, f in enumerate(chosen)}
    ids, k0, n, S, Y = [], [], [], [], []
    truth = {}   # index of first piece -> (index of second piece, gap)
    for f in range(len(fr)):
        s = fr.S[fr.lo[f]:fr.hi[f]]; y = fr.Y[fr.lo[f]:fr.hi[f]]
        if f in gap_of:
            g = int(round(gap_of[f] / p.dt))
            c = int(rng.integers(margin, fr.n[f] - margin - g))
            truth[len(ids)] = (len(ids) + 1, gap_of[f])
            ids.append(f"{fr.ids[f]}|A"); k0.append(int(fr.k0[f])); n.append(c); S.append(s[:c]); Y.append(y[:c])
            ids.append(f"{fr.ids[f]}|B"); k0.append(int(fr.k0[f] + c + g)); n.append(len(s) - c - g)
            S.append(s[c + g:]); Y.append(y[c + g:])
        else:
            ids.append(fr.ids[f]); k0.append(int(fr.k0[f])); n.append(int(fr.n[f])); S.append(s); Y.append(y)
    cut = _Frags(ids, k0, n, np.concatenate(S), np.concatenate(Y))
    links, _ = find_links(cut, p)
    out = {}
    linked_to = {int(j): int(i) for i, j in enumerate(links) if j >= 0}
    for g in gaps_s:
        tot = ok = wrong = wrong_start = 0
        for a, (b, gg) in truth.items():
            if gg != g:
                continue
            tot += 1
            if links[a] == b:
                ok += 1
            elif links[a] >= 0:
                wrong += 1
            if linked_to.get(b, a) != a:
                wrong_start += 1
        if tot:
            out[f"{g:.1f}"] = {"n": tot, "restored": ok / tot, "end_linked_elsewhere": wrong / tot,
                               "start_linked_elsewhere": wrong_start / tot}
    return out


def choose_gap(cut_test: dict, max_wrong: float):
    """Largest tested gap up to which the cut test linked at most `max_wrong` of the cut ends to another vehicle."""
    best = None
    for g in sorted(cut_test, key=float):
        r = cut_test[g]
        if max(r["end_linked_elsewhere"], r["start_linked_elsewhere"]) > max_wrong:
            break
        best = float(g)
    return best


def stitch_grid(trajs, to_s, from_s, p: StitchParams | None = None, eval_cuts=0, max_wrong=None, log=print):
    """trajs: list of (id, k, x, y) on the grid. Returns (list of (id, k, x, y, filled), summary);
    filled is 1 where the sample was interpolated across a gap.

    With eval_cuts and max_wrong, the longest gap that is bridged is lowered to the largest gap that
    the cut test handled with at most `max_wrong` wrong links.
    """
    p = p or StitchParams()
    fr = build_frags(trajs, to_s)
    qs = [5, 25, 50, 75, 95, 99]
    dur0 = fr.n * p.dt
    summary = {"n_before": int(len(fr)), "samples_before": int(fr.n.sum()),
               "duration_s_before_q05_25_50_75_95_99": [float(v) for v in np.percentile(dur0, qs)]}
    fr, n_drop = dedupe(fr, p)
    summary["duplicate_samples_dropped"] = n_drop
    summary["n_after_dedupe"] = int(len(fr))
    log(f"  de-duplication: dropped {n_drop:,} samples; {len(fr):,} fragments")
    if eval_cuts:
        summary["cut_test"] = evaluate_cuts(fr, p, n_cuts=eval_cuts)
        log(f"  cut test: {summary['cut_test']}")
        if max_wrong is not None and summary["cut_test"]:
            g = choose_gap(summary["cut_test"], max_wrong)
            g = min(float(k) for k in summary["cut_test"]) if g is None else g
            if g < p.max_gap_s:
                log(f"  longest bridged gap lowered from {p.max_gap_s} s to {g} s (wrong links above {max_wrong:.0%})")
                p = StitchParams(**{**p.to_dict(), "max_gap_s": g})
    summary["params"] = p.to_dict()
    passes = []
    n_fill = 0
    offsets = []
    links = np.full(len(fr), -1, dtype=np.int64)
    for it in range(p.passes):
        links, st = find_links(fr, p)
        passes.append(st)
        log(f"  pass {it + 1}: {st['n_links']:,} links among {st['n_fragments']:,} fragments")
        if st["n_links"] == 0:
            break
        fr, nf, off = merge(fr, links, p)
        n_fill += nf
        offsets.append(off)
        links = np.full(len(fr), -1, dtype=np.int64)
    dur1 = fr.n * p.dt
    summary["unlinked_ends"] = unlinked_report(fr, links, p)
    off = np.abs(np.concatenate(offsets)) if offsets else np.zeros(0)
    summary["joint_offset_abs_m_q50_75_90_95_99"] = (
        [float(v) for v in np.percentile(off, [50, 75, 90, 95, 99])] if len(off) else [])
    summary["joints_blended"] = int((off > 0.05).sum())
    # a wrong link would send an interpolated path through another vehicle: count such coincidences
    _, n_overlap_after = dedupe(fr, p)
    summary["overlap_samples_after_merge"] = int(n_overlap_after)
    summary.update({
        "passes": passes, "n_after": int(len(fr)), "samples_after": int(fr.n.sum()), "samples_filled": int(n_fill),
        "duration_s_after_q05_25_50_75_95_99": [float(v) for v in np.percentile(dur1, qs)],
        "mean_duration_s_before": float(dur0.mean()), "mean_duration_s_after": float(dur1.mean()),
    })
    out = []
    for f in range(len(fr)):
        kk = fr.k0[f] + np.arange(fr.n[f], dtype=np.int64)
        out.append((fr.ids[f], kk, from_s(fr.S[fr.lo[f]:fr.hi[f]]), fr.Y[fr.lo[f]:fr.hi[f]], fr.M[fr.lo[f]:fr.hi[f]]))
    return out, summary
