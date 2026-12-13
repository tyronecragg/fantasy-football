# -*- coding: utf-8 -*-
"""Does squad ROTATION pay? Replay past weeks with the optimiser's own objective.

    env/Scripts/python tools/rotation_replay.py [--hold 4] [--pool 25] [--out FILE]

For every archived week W (2025-26 GW16+, 2026-27 GW1+) build a from-scratch 15 (wildcard-style, same
budget for every variant) under each VARIANT of the optimiser's objective, using only the F1-F8 XP
archived at W. Then HOLD that squad for --hold weeks and score it on the points players REALLY scored:
each week the XI, bench order and captain are picked from THAT week's archived F1 XP (fresh team news,
as you would), with FPL autosubs (formation-valid, bench order) and vice-captain cover.

Variants (all with the live fixture weights = ownership x reliability, F1 = 1):
  rotate   live objective: a separate best XI + captain for EVERY fixture, bench slots (.25,.05,.01),
           backup keeper .05. A 15th good player earns value in the weeks he would start.
  fixed    the SAME 11 starters for all 8 fixtures (captain still per fixture): no credit for rotation,
           so the solver prefers 11 strong starters + cheap backups.
  slots17  rotate, with the measured bench slots (.17,.03,.01).
  fodder   fixed XI and the bench worth NOTHING: the solver spends the minimum on it (throwaway bench).
Reports actual points per variant, paired by start week, plus squad shape (bench cost, XP)."""
import argparse
import glob
import os
import re
import sys

import numpy as np
import pandas as pd
import pulp

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from fpl_pipeline import config  # noqa: E402

DATA = os.path.dirname(config.FPL_DATA_DIR.rstrip("\\/"))
FC = [f"F{k} XP" for k in range(1, 9)]
OWN = [1.0, 0.92, 0.846, 0.78, 0.716, 0.66, 0.606, 0.56]
REL = [1.0, 0.826, 0.735, 0.675, 0.637, 0.605, 0.595, 0.563]       # live (measured 2026-12-10)
W = [o * r for o, r in zip(OWN, REL)]
SQUAD = {"GK": 2, "DEF": 5, "MID": 5, "FWD": 3}
XI_MIN = {"GK": 1, "DEF": 3, "MID": 2, "FWD": 1}
XI_MAX = {"GK": 1, "DEF": 5, "MID": 5, "FWD": 3}
VARIANTS = {"rotate": dict(fixed=False, slots=(0.25, 0.05, 0.01), gk=0.05),
            "fixed": dict(fixed=True, slots=(0.25, 0.05, 0.01), gk=0.05),
            "slots17": dict(fixed=False, slots=(0.17, 0.03, 0.01), gk=0.05),
            "fodder": dict(fixed=True, slots=(0.0, 0.0, 0.0), gk=0.0)}
BUDGET = 101.0


def load():
    a = pd.read_csv(os.path.join(ROOT, "inputs", "historical_player_data.csv"), low_memory=False,
                    usecols=["Season", "Gameweek", "player_id", "Player Name", "Position", "Team", "Cost"] + FC)
    a = a.dropna(subset=["player_id", "F1 XP"]).drop_duplicates(["Season", "Gameweek", "player_id"])
    a["player_id"] = a.player_id.astype(int)
    act = []
    for s in a.Season.unique():
        for p in glob.glob(os.path.join(DATA, s, "By Gameweek", "GW*", "player_gameweek_stats.csv")):
            gw = int(re.search(r"GW(\d+)", p).group(1))
            g = pd.read_csv(p, usecols=["id", "total_points", "minutes"]).groupby("id", as_index=False).sum()
            act.append(g.assign(Season=s, Gameweek=gw))
    act = pd.concat(act).rename(columns={"id": "player_id"})
    done = set()                                     # gameweeks whose PL matches have ALL finished
    for s in a.Season.unique():
        for p in glob.glob(os.path.join(DATA, s, "By Gameweek", "GW*", "matches.csv")):
            m = pd.read_csv(p)
            m = m[m["match_id"].astype(str).str.contains("-prem-")]
            if len(m) and (m["finished"].astype(str).str.lower() == "true").all():
                done.add((s, int(re.search(r"GW(\d+)", p).group(1))))
    return a, act[[(s, g) in done for s, g in zip(act.Season, act.Gameweek)]]


def solve(d, variant, pool):
    """From-scratch 15 maximising the weighted per-fixture XI + captain + bench objective."""
    v = VARIANTS[variant]
    d = d.copy()
    d["_flat"] = sum(w * d[c].fillna(0) for w, c in zip(W, FC))
    keep = []
    for pos in SQUAD:
        keep += list(d[d.Position == pos].nlargest(pool, "_flat").index)
    d = d.loc[keep]
    idx = list(d.index)
    xp = {f: d[FC[f]].fillna(0).to_dict() for f in range(8)}
    pos = d.Position.to_dict()
    out = [i for i in idx if pos[i] != "GK"]
    prob = pulp.LpProblem("rr", pulp.LpMaximize)
    sq = {i: pulp.LpVariable(f"q{i}", cat="Binary") for i in idx}
    st = {f: {i: pulp.LpVariable(f"s{f}_{i}", cat="Binary") for i in idx} for f in range(8)}
    cp = {f: {i: pulp.LpVariable(f"c{f}_{i}", cat="Binary") for i in idx} for f in range(8)}
    bn = {f: {i: pulp.LpVariable(f"b{f}_{i}", cat="Binary") for i in idx} for f in range(8)}
    obj = []
    w1, w2, w3 = v["slots"]
    for f in range(8):
        for i in idx:
            obj += [xp[f][i] * W[f] * st[f][i], xp[f][i] * W[f] * cp[f][i]]
            if pos[i] == "GK":
                obj.append(xp[f][i] * W[f] * v["gk"] * bn[f][i])
        t1 = {i: pulp.LpVariable(f"t1_{f}_{i}", 0, 1) for i in out}
        t2 = {i: pulp.LpVariable(f"t2_{f}_{i}", 0, 1) for i in out}
        for i in out:
            prob += t1[i] <= bn[f][i]
            prob += t2[i] <= bn[f][i]
            obj += [xp[f][i] * W[f] * w3 * bn[f][i], xp[f][i] * W[f] * (w1 - w2) * t1[i],
                    xp[f][i] * W[f] * (w2 - w3) * t2[i]]
        prob += pulp.lpSum(t1.values()) <= 1
        prob += pulp.lpSum(t2.values()) <= 2
        for i in idx:
            prob += st[f][i] + bn[f][i] == sq[i]
            prob += cp[f][i] <= st[f][i]
            if v["fixed"] and f > 0:
                prob += st[f][i] == st[0][i]
        prob += pulp.lpSum(cp[f].values()) == 1
        for p_, mn in XI_MIN.items():
            ss = pulp.lpSum(st[f][i] for i in idx if pos[i] == p_)
            prob += ss >= mn
            prob += ss <= XI_MAX[p_]
        prob += pulp.lpSum(st[f].values()) == 11
    prob += pulp.lpSum(obj)
    prob += pulp.lpSum(sq.values()) == 15
    prob += pulp.lpSum(d.loc[i, "Cost"] * sq[i] for i in idx) <= BUDGET
    for p_, n in SQUAD.items():
        prob += pulp.lpSum(sq[i] for i in idx if pos[i] == p_) == n
    for t in d.Team.dropna().unique():
        tt = [i for i in idx if d.loc[i, "Team"] == t]
        prob += pulp.lpSum(sq[i] for i in tt) <= 3
        prob += pulp.lpSum(sq[i] for i in tt if pos[i] in ("GK", "DEF")) <= 3
    prob.solve(pulp.PULP_CBC_CMD(msg=0, timeLimit=120, gapRel=0.002))
    chosen = [i for i in idx if (sq[i].value() or 0) > 0.5]
    bench0 = [i for i in chosen if (bn[0][i].value() or 0) > 0.5]
    return chosen, bench0


def pick(sq, xp, pos):
    """Best formation-valid XI by this week's XP; bench = GK2 + outfield by XP; captain/vice by XP."""
    best = None
    by = {p: sorted([i for i in sq if pos[i] == p], key=lambda i: -xp.get(i, 0)) for p in SQUAD}
    for nd in range(3, 6):
        for nm in range(2, 6):
            nf = 10 - nd - nm
            if not 1 <= nf <= 3:
                continue
            xi = by["GK"][:1] + by["DEF"][:nd] + by["MID"][:nm] + by["FWD"][:nf]
            val = sum(xp.get(i, 0) for i in xi)
            if best is None or val > best[0]:
                best = (val, xi)
    xi = best[1]
    bench_out = sorted([i for i in sq if i not in xi and pos[i] != "GK"], key=lambda i: -xp.get(i, 0))
    gk2 = [i for i in sq if i not in xi and pos[i] == "GK"]
    cap = sorted(xi, key=lambda i: -xp.get(i, 0))[:2]
    return xi, gk2 + bench_out, cap


def score(xi, bench, cap, pts, mins, pos):
    """Real FPL points with autosubs (formation-valid, bench order) and vice-captain cover."""
    xi = list(xi)
    played = lambda i: mins.get(i, 0) > 0
    gk2, outb = bench[0], bench[1:]
    if not played(xi[0]) and played(gk2):
        xi[0] = gk2
    for i in [j for j in xi[1:] if not played(j)]:
        for b in list(outb):
            if not played(b):
                continue
            trial = [b if j == i else j for j in xi]
            cnt = {p: sum(pos[j] == p for j in trial) for p in SQUAD}
            if all(cnt[p] >= XI_MIN[p] for p in XI_MIN):
                xi, outb = trial, [x for x in outb if x != b]
                break
    total = sum(pts.get(i, 0) for i in xi)
    c, vc = cap
    if played(c):
        total += pts.get(c, 0)
    elif vc in xi and played(vc):
        total += pts.get(vc, 0)
    return total


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hold", type=int, default=4)
    ap.add_argument("--pool", type=int, default=25)
    ap.add_argument("--out", default=None)
    ap.add_argument("--variants", default=",".join(VARIANTS))
    a = ap.parse_args()
    arch, act = load()
    weeks = sorted(set(map(tuple, arch[["Season", "Gameweek"]].drop_duplicates().values.tolist())))
    played_weeks = set(map(tuple, act[act.total_points.notna()].groupby(["Season", "Gameweek"]).minutes.sum()
                           .loc[lambda s: s > 0].index.tolist()))
    rows = []
    for season, w0 in weeks:
        span = [(season, w0 + k) for k in range(a.hold)]
        if not all(s in weeks and s in played_weeks for s in span):
            continue
        d = arch[(arch.Season == season) & (arch.Gameweek == w0)].set_index("player_id")
        for var in a.variants.split(","):
            sq, bench0 = solve(d, var, a.pool)
            pos = d.Position.to_dict()
            pts_total = 0.0
            for s, u in span:
                du = arch[(arch.Season == s) & (arch.Gameweek == u)].set_index("player_id")
                xpu = du["F1 XP"].to_dict()
                pu = act[(act.Season == s) & (act.Gameweek == u)].set_index("player_id")
                xi, bench, cap = pick(sq, xpu, pos)
                pts_total += score(xi, bench, cap, pu.total_points.to_dict(), pu.minutes.to_dict(), pos)
            rows.append({"season": season, "start_gw": w0, "variant": var, "actual_pts": pts_total,
                         "bench_cost": round(d.loc[bench0, "Cost"].sum(), 1),
                         "xi_cost": round(d.loc[[i for i in sq if i not in bench0], "Cost"].sum(), 1),
                         "f1_bench_xp": round(d.loc[bench0, "F1 XP"].sum(), 2)})
            print(f"{season} GW{w0:>2} {var:<8} {pts_total:6.1f} pts | bench £{rows[-1]['bench_cost']}m", flush=True)
    R = pd.DataFrame(rows)
    if a.out:
        R.to_csv(a.out, index=False)
    P = R.pivot_table(index=["season", "start_gw"], columns="variant", values="actual_pts")
    print(f"\nreal points over {a.hold}-week holds, per start week:\n{P.round(1).to_string()}")
    print("\nmean:", P.mean().round(2).to_dict())
    print("squad shape (mean):\n" + R.groupby("variant")[["bench_cost", "xi_cost", "f1_bench_xp"]].mean().round(2).to_string())
    rng = np.random.default_rng(0)
    for v in [c for c in P.columns if c != "rotate"]:
        dlt = (P[v] - P["rotate"]).dropna().values
        bs = [rng.choice(dlt, len(dlt)).mean() for _ in range(5000)]
        print(f"{v} - rotate: {dlt.mean():+.2f} pts per {a.hold}-week hold (n={len(dlt)}), "
              f"{(np.array(bs) > 0).mean():.0%} of resamples favour {v}; by season: "
              f"{ {s: round(float((P.loc[s, v] - P.loc[s, 'rotate']).mean()), 2) for s in P.index.get_level_values(0).unique()} }")


if __name__ == "__main__":
    main()
