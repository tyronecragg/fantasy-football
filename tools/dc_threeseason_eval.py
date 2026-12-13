"""Three-season DefCon walk-forward harness (2026-12-13), step 2 of 2: scores live vs challengers (minutes pattern, opponent
DefCon-allowed, possession, favourite curve off/refit, sd refit, GBMs). Reads outputs/dc_threeseason/.
"""
import os, sys, warnings
import numpy as np, pandas as pd
warnings.filterwarnings("ignore")
ROOT = r"C:\Users\Tyrone\Documents\FPL"; os.chdir(ROOT); sys.path.insert(0, ROOT)
from fpl_pipeline import config, model  # noqa
import lightgbm as lgb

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


def pr(rate, sd, thr):
    from scipy.stats import norm
    return 1.0 - norm.cdf(np.asarray(thr, float), np.asarray(rate, float), np.asarray(sd, float))


R["p_live"] = R.p90 * pr(R.rate * R.mult, R.sd, R.thr) + (1 - R.p90) * pr(R.rate * R.mult * R["sub"] / 90, R.sd, R.thr)

# ---------- (1) full minutes pattern ----------
ST = P[P.starter & P.pos.isin(["DEF", "MID"]) & P.mins.notna()][["season", "t", "name", "pos", "mins", "team"]]
BINS = np.array([20, 50, 57.5, 62.5, 67.5, 72.5, 77.5, 82.5, 87, 90])
EDGES = np.array([0, 45, 55, 60, 65, 70, 75, 80, 85, 89, 91])


def binned(m):
    return np.bincount(np.digitize(np.clip(m, 0, 90), EDGES[1:-1]), minlength=len(BINS)).astype(float)


p_min, mean_min, sh60 = [], [], []
for (season, t), grp in R.groupby(["season", "t"]):
    cur = ST[(ST.season == season) & (ST.t < t)]
    pri = ST[ST.season == PREV[season]] if season in PREV else ST.iloc[0:0]
    hist = {}
    for pos in ["DEF", "MID"]:
        allp = pd.concat([cur[cur.pos == pos], pri[pri.pos == pos]])
        posd = binned(allp.mins.values); posd /= posd.sum()
        hist[pos] = posd
    cg = {n: binned(g.mins.values) for n, g in cur.groupby("name")}
    pg = {n: binned(g.sort_values("t").mins.values[-10:]) for n, g in pri.groupby("name")}
    for i, r in grp.iterrows():
        w = 2 * cg.get(r["name"], np.zeros(len(BINS))) + pg.get(r["name"], np.zeros(len(BINS))) + 7 * hist[r.pos]
        w = w / w.sum()
        pm = pr(r.rate * r.mult * BINS / 90, np.full(len(BINS), r.sd), np.full(len(BINS), r.thr))
        p_min.append((i, float((w * pm).sum()), float((w * BINS).sum()), float(w[:3].sum())))
pm = pd.DataFrame(p_min, columns=["i", "p", "mm", "s60"]).set_index("i")
R["p_minutes"] = pm.p; R["exp_mins"] = pm.mm; R["share_lt60"] = pm.s60

# ---------- (2) opponent style, as-of ----------
TM = P[P.mins > 0].copy()
TM["dc90"] = TM.dc_proxy
agg = TM.groupby(["season", "t", "match_id", "team", "opp", "pos"]).agg(dc=("dc90", "sum"), m=("mins", "sum")).reset_index()
poss = P.drop_duplicates(["match_id", "team"])[["season", "t", "match_id", "team", "own_poss"]]
opp_idx, opp_poss, sched = [], [], []
W_CUR = config.DC_CURRENT_SEASON_WEIGHT
HIST = P[(P.mins > 0) & P.pos.isin(["DEF", "MID"])][["season", "t", "name", "pos", "opp", "mins"]]
for (season, t), grp in R.groupby(["season", "t"]):
    a = agg[(agg.season == season) & (agg.t < t)]
    pp = poss[(poss.season == season) & (poss.t < t)]
    team_poss = pp.groupby("team").own_poss.agg(["sum", "size"])
    for pos in ["DEF", "MID"]:
        x = a[a.pos == pos]
        lg = x.dc.sum() / max(x.m.sum(), 1) * 90
        # DefCon per 90 that players of this position produce AGAINST each team (team = their opponent)
        vs = x.groupby("opp").agg(dc=("dc", "sum"), m=("m", "sum"), n=("match_id", "nunique"))
        idx = (vs.dc / vs.m * 90) / lg if lg > 0 else vs.dc * 0 + 1
        shr = (vs.n * idx + 6 * 1.0) / (vs.n + 6)
        g = grp[grp.pos == pos]
        for i, r in g.iterrows():
            opp_idx.append((i, float(shr.get(r.opp, 1.0))))
        # SCHEDULE so far: minutes-weighted average opponent index of the teams each player has already faced
        # this season (as-of index), blended toward 1.0 by his prior-season evidence (opponents roughly average out)
        h = HIST[(HIST.season == season) & (HIST.t < t) & (HIST.pos == pos) & HIST.name.isin(g.name)]
        h = h.assign(ix=h.opp.map(shr).fillna(1.0), n90=h.mins / 90.0)
        agg_h = h.assign(w=h.ix * h.n90).groupby("name").agg(w=("w", "sum"), n90=("n90", "sum"))
        for i, r in g.iterrows():
            if r["name"] in agg_h.index:
                cur90, wsum = agg_h.at[r["name"], "n90"], agg_h.at[r["name"], "w"]
            else:
                cur90, wsum = 0.0, 0.0
            pri90 = max(float(r.nineties) - cur90, 0.0)
            den = W_CUR * cur90 + pri90
            sched.append((i, (W_CUR * wsum + pri90) / den if den > 0 else 1.0))
    for i, r in grp.iterrows():
        tp = team_poss.loc[r.opp] if r.opp in team_poss.index else None
        op = (tp["sum"] + 6 * 50) / (tp["size"] + 6) if tp is not None else 50.0
        tp2 = team_poss.loc[r.team] if r.team in team_poss.index else None
        ow = (tp2["sum"] + 6 * 50) / (tp2["size"] + 6) if tp2 is not None else 50.0
        opp_poss.append((i, op, ow))
R["opp_idx"] = pd.DataFrame(opp_idx).set_index(0)[1]
R["sched"] = pd.DataFrame(sched).set_index(0)[1]
print("schedule factor spread (10/50/90%):", R.sched.quantile([.1, .5, .9]).round(3).to_dict())
_op = pd.DataFrame(opp_poss).set_index(0); R["opp_poss"] = _op[1]; R["own_poss"] = _op[2]


def ll(p, y):
    p = np.clip(p, 1e-4, 1 - 1e-4); return -(y * np.log(p) + (1 - y) * np.log(1 - p))


def live_with(rate_mult_extra, r=R):
    rm = r.rate * r.mult * rate_mult_extra
    return r.p90 * pr(rm, r.sd, r.thr) + (1 - r.p90) * pr(rm * r["sub"] / 90, r.sd, r.thr)


TS = sorted(R.t.unique())
EVAL_FROM = 10   # 2024-25 GW10 onward (walk-forward choices need >= 500 earlier rows)
grid = [0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0]
precomp = {("idx", b): live_with(R.opp_idx ** b) for b in grid}
precomp.update({("idx2", b): live_with((R.opp_idx / R.sched) ** b) for b in grid})     # both ways
precomp.update({("hist", b): live_with((1.0 / R.sched) ** b) for b in grid})          # history correction only
precomp.update({("fav", b): live_with(R.mult ** (b - 1)) for b in grid})          # b=1 live, b=0 curve off


def live_sd(k, r=R):
    rm = r.rate * r.mult
    return r.p90 * pr(rm, r.sd * k, r.thr) + (1 - r.p90) * pr(rm * r["sub"] / 90, r.sd * k, r.thr)


SDG = [0.8, 0.9, 1.0, 1.1, 1.2, 1.3]
precomp.update({("sd", k): live_sd(k) for k in SDG})
R["p_nofav"] = live_with(1.0 / R.mult)
precomp.update({("poss", b): live_with((R.opp_poss / 50.0) ** b) for b in grid})
for v in ["idx", "idx2", "hist", "poss", "fav", "sd"]:
    out = pd.Series(np.nan, index=R.index); chosen = []
    G_ = SDG if v == "sd" else grid
    neutral = 1.0 if v in ("fav", "sd") else 0
    for t in TS:
        cur = R.t == t
        for pos in ["DEF", "MID"]:
            tr = (R.t < t) & (R.pos == pos)
            if tr.sum() < 500:
                b = neutral
            else:
                b = min(G_, key=lambda b: ((precomp[(v, b)][tr] - R.hit[tr]) ** 2).mean())
            m = cur & (R.pos == pos); out[m] = precomp[(v, b)][m]; chosen.append((t, pos, b))
    R[f"p_opp_{v}"] = out
    ch = pd.DataFrame(chosen, columns=["t", "pos", "b"]); print(v, "chosen strength, last 5 weeks:\n", ch.tail(10).pivot(index="t", columns="pos", values="b").to_string())

# control: walk-forward recalibration of live (Platt) - shows whether gains are just a level fix
def logit(p):
    p = np.clip(p, 1e-4, 1 - 1e-4); return np.log(p / (1 - p))


from sklearn.linear_model import LogisticRegression
R["p_recal"] = np.nan
for t in TS:
    for pos in ["DEF", "MID"]:
        tr = (R.t < t) & (R.pos == pos); m = (R.t == t) & (R.pos == pos)
        if tr.sum() < 500:
            R.loc[m, "p_recal"] = R.p_live[m]; continue
        lr = LogisticRegression(C=1e6).fit(logit(R.p_live[tr]).values.reshape(-1, 1), R.hit[tr])
        R.loc[m, "p_recal"] = lr.predict_proba(logit(R.p_live[m]).values.reshape(-1, 1))[:, 1]

# ---------- (3) learned model on top of live ----------
R["home"] = R.is_home.astype(float); R["is_mid"] = (R.pos == "MID").astype(float)
R["lp_live"] = logit(R.p_live)
FEAT = ["lp_live", "rate", "mult", "win", "home", "p90", "nineties", "exp_mins", "share_lt60", "opp_idx", "opp_poss", "own_poss", "is_mid"]
PRM_L = dict(objective="binary", learning_rate=0.03, num_leaves=7, min_data_in_leaf=80, feature_fraction=0.8,
             bagging_fraction=0.8, bagging_freq=1, lambda_l2=5.0, verbose=-1, seed=1)
R["p_gbm"] = np.nan; R["p_gbm_full"] = np.nan
for t in TS:
    tr = R.t < t; m = R.t == t
    if tr.sum() < 1500:
        R.loc[m, ["p_gbm", "p_gbm_full"]] = np.c_[R.p_live[m], R.p_live[m]]; continue
    X, y = R.loc[tr, FEAT], R.hit[tr]
    d = lgb.Dataset(X, y, init_score=R.lp_live[tr]); b = lgb.train(PRM_L, d, num_boost_round=150)
    R.loc[m, "p_gbm"] = 1 / (1 + np.exp(-(b.predict(R.loc[m, FEAT], raw_score=True) + R.lp_live[m])))
    b2 = lgb.train(PRM_L, lgb.Dataset(X, y), num_boost_round=300)
    R.loc[m, "p_gbm_full"] = b2.predict(R.loc[m, FEAT])

R.to_csv(os.path.join(S, "dc4_scored.csv"), index=False)
# ---------- scoring ----------
E = R[R.t >= EVAL_FROM].copy()
V = {"live": "p_live", "recalibrated live (control)": "p_recal", "1 minutes pattern": "p_minutes",
     "2a opponent DefCon-allowed": "p_opp_idx", "2c opponent, both ways": "p_opp_idx2", "2d history correction only": "p_opp_hist",
     "2b opponent possession": "p_opp_poss",
     "4a favourite curve OFF": "p_nofav", "4b favourite curve strength refit": "p_opp_fav", "5 spread (sd) refit": "p_opp_sd",
     "3a learned, on top of live": "p_gbm", "3b learned, from scratch": "p_gbm_full"}
from sklearn.metrics import roc_auc_score
rng = np.random.default_rng(0)
print(f"\neval: {E.t.nunique()} gameweeks, {len(E)} starts (DEF {int((E.pos=='DEF').sum())}, MID {int((E.pos=='MID').sum())})")
for pos in ["DEF", "MID", "ALL"]:
    e = E if pos == "ALL" else E[E.pos == pos]
    players_ = e.name.unique()
    rows = []
    for lab, c in V.items():
        br = (e[c] - e.hit) ** 2
        d = (br - (e.p_live - e.hit) ** 2).groupby(e.name).sum()
        bs = [d.reindex(rng.choice(players_, len(players_))).sum() for _ in range(1000)]
        rows.append({"variant": lab, "pred/actual": round(e[c].mean() / e.hit.mean(), 2), "brier": round(br.mean(), 5),
                     "logloss": round(ll(e[c], e.hit).mean(), 4), "ranking (AUC)": round(roc_auc_score(e.hit, e[c]), 4),
                     "P(better than live)": round(np.mean(np.array(bs) < 0), 2)})
    print(f"\n== {pos} ==\n" + pd.DataFrame(rows).to_string(index=False))
print("\nBrier change vs live by season (negative = better), and pred/actual of live:")
for s in SEAS:
    e = E[E.season == s]
    if e.empty:
        continue
    base = ((e.p_live - e.hit) ** 2).mean()
    print(f"  {s} n={len(e)} live {base:.5f} pred/actual {e.p_live.mean() / e.hit.mean():.2f}  " +
          ", ".join(f"{k.split()[0]} {(((e[c] - e.hit) ** 2).mean() - base) * 1e5:+.0f}" for k, c in V.items() if c != "p_live") + "  (x1e-5)")
for pos in ["DEF", "MID"]:
    e = E[E.pos == pos]
    print(f"  {pos} by season pred/actual live:", {s: round(g.p_live.mean() / g.hit.mean(), 2) for s, g in e.groupby("season")})
