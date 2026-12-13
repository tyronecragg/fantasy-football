"""DefCon opponent index: does last season's index help early in the season? (2026-12-13)
Live (config.DC_OPPONENT_STRENGTH) builds each team's 'DefCon conceded' index from THIS season only, shrunk toward
average with 6 pseudo-matches. Challenger: shrink toward last season's figure instead,
target = 1 + r * (last season - 1), with k pseudo-matches. Promoted teams have no last-season figure -> 1.0.
(r, k, strength) chosen walk-forward on squared error. Reads outputs/dc_threeseason/ (run dc_threeseason_build.py first).
"""
import os, sys, itertools, warnings
import numpy as np, pandas as pd
from scipy.stats import norm
warnings.filterwarnings("ignore")
ROOT = r"C:\Users\Tyrone\Documents\FPL"; os.chdir(ROOT); sys.path.insert(0, ROOT)
from fpl_pipeline import config, model  # noqa

S = os.path.join(ROOT, "outputs", "dc_threeseason")
R = pd.read_csv(os.path.join(S, "dc4_rows.csv"))
P = pd.read_pickle(os.path.join(S, "dc4_pms.pkl"))
PRM = pd.read_csv(os.path.join(config.INPUTS_DIR, "dc_params.csv")).set_index("position")
SEAS = {"2024-2025": 0, "2025-2026": 1, "2026-2027": 2}
PREV = {"2025-2026": "2024-2025", "2026-2027": "2025-2026"}
R["t"] = R.season.map(SEAS) * 100 + R.gw
P["t"] = P.season.map(SEAS) * 100 + P.gw
R["thr"] = R.pos.map(PRM["threshold"]); R["sd"] = R.pos.map(PRM["sd"])
R["hit"] = (R.dc_fpl >= R.thr).astype(float)
R["mult"] = model.dc_favourite_multiplier(R.win, R.pos).values
R["sub"] = R.pos.map(config.DC_SUB_MINUTES)

TM = P[P.mins > 0]
agg = TM.groupby(["season", "t", "match_id", "team", "opp", "pos"]).agg(dc=("dc_proxy", "sum"), m=("mins", "sum")).reset_index()


def raw_index(a, pos):
    """(index per opponent, matches per opponent) from per-match aggregates a."""
    x = a[a.pos == pos]
    lg = x.dc.sum() / max(x.m.sum(), 1) * 90
    vs = x.groupby("opp").agg(dc=("dc", "sum"), m=("m", "sum"), n=("match_id", "nunique"))
    return (vs.dc / vs.m * 90) / lg, vs.n


# last season's full-season index, and how well it carries over
FULL = {(s, pos): raw_index(agg[agg.season == s], pos)[0] for s in SEAS for pos in ["DEF", "MID"]}
print("How well last season's index matches this season's (teams in both seasons, correlation):")
for s, p in PREV.items():
    for pos in ["DEF", "MID"]:
        a, b = FULL[(p, pos)], FULL[(s, pos)]
        j = a.index.intersection(b.index)
        print(f"  {p} -> {s} {pos}: r = {np.corrcoef(a[j], b[j])[0, 1]:.2f} over {len(j)} teams")

RS, KS = [0, 0.25, 0.5, 0.75, 1.0], [6, 10, 15]
cols = {}
for (season, t), grp in R.groupby(["season", "t"]):
    a = agg[(agg.season == season) & (agg.t < t)]
    for pos in ["DEF", "MID"]:
        g = grp[grp.pos == pos]
        idx, n = raw_index(a, pos)
        prior = FULL.get((PREV.get(season), pos), pd.Series(dtype=float))
        ic = g.opp.map(idx).fillna(1.0).values; nc = g.opp.map(n).fillna(0).values
        pr_ = g.opp.map(prior).fillna(1.0).values
        for r, k in itertools.product(RS, KS):
            tgt = 1 + r * (pr_ - 1)
            cols.setdefault((r, k), {}).update(dict(zip(g.index, (nc * ic + k * tgt) / (nc + k))))
IDX = {key: pd.Series(v).reindex(R.index) for key, v in cols.items()}


def pr(rate, sd, thr):
    return 1.0 - norm.cdf(np.asarray(thr, float), np.asarray(rate, float), np.asarray(sd, float))


def live_with(f):
    rm = R.rate * R.mult * f
    return R.p90 * pr(rm, R.sd, R.thr) + (1 - R.p90) * pr(rm * R["sub"] / 90, R.sd, R.thr)


B = [0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5]
PC = {(r, k, b): live_with(IDX[(r, k)] ** b).values for r, k in IDX for b in B}
TS = sorted(R.t.unique()); hit = R.hit.values; tv = R.t.values; pv = R.pos.values


def walk(keys, neutral):
    out = np.full(len(R), np.nan); chosen = []
    for t in TS:
        for pos in ["DEF", "MID"]:
            tr = (tv < t) & (pv == pos); m = (tv == t) & (pv == pos)
            key = neutral if tr.sum() < 500 else min(keys, key=lambda kk: ((PC[kk][tr] - hit[tr]) ** 2).mean())
            out[m] = PC[key][m]; chosen.append((t, pos) + key)
    return out, pd.DataFrame(chosen, columns=["t", "pos", "r", "k", "b"])


R["p_live"] = live_with(1.0)
R["p_cur"], _ = walk([(0, 6, b) for b in B], (0, 6, 0))                          # live now: this season only
R["p_prior"], ch = walk(list(PC), (0, 6, 0))                                       # with last season
print("\nchosen (r = weight on last season, k = pseudo-matches, b = strength), last weeks:")
print(ch[ch.t >= 210].drop_duplicates(["pos", "r", "k", "b"]).to_string(index=False))

rng = np.random.default_rng(0)
E = R[(R.t >= 10) & (R.season != "2024-2025")]     # 2024-25 has no last season in the data


def report(e, lab):
    rows = []
    for name, c in [("live before today (no opponent)", "p_live"), ("this season only (live now)", "p_cur"),
                    ("with last season", "p_prior")]:
        br = (e[c] - e.hit) ** 2
        d = (br - (e.p_cur - e.hit) ** 2).groupby(e.name).sum(); pl = e.name.unique()
        bs = [d.reindex(rng.choice(pl, len(pl))).sum() for _ in range(1000)]
        rows.append({"variant": name, "brier": round(br.mean(), 5), "change vs live now (x1e-5)": round((br.mean() - ((e.p_cur - e.hit) ** 2).mean()) * 1e5),
                     "P(better than live now)": round(np.mean(np.array(bs) < 0), 2)})
    print(f"\n== {lab}: {len(e)} starts ==\n" + pd.DataFrame(rows).to_string(index=False))


for lab, e in [("ALL, 2025-26 + 2026-27", E), ("EARLY GW2-12", E[E.gw <= 12]), ("LATER GW13+", E[E.gw > 12])]:
    report(e, lab)
for s in ["2025-2026", "2026-2027"]:
    report(E[(E.season == s) & (E.gw <= 12)], f"{s} GW2-12")
for pos in ["DEF", "MID"]:
    report(E[(E.pos == pos) & (E.gw <= 12)], f"{pos} GW2-12")
