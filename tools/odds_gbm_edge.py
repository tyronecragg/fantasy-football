# -*- coding: utf-8 -*-
"""Can LightGBM, starting FROM the odds, learn corrections from many form inputs at once and
predict real goals / assists better than the odds alone?

    env/Scripts/python tools/odds_gbm_edge.py

Rows: archived F1 player-weeks with a real price (2025-26 GW16-29 + 2026-27 GW1-), outfield,
60+ minutes played (start probability drops out, as in tools/goal_assist_edge.py). Target = scored
(assisted) that gameweek, FPL-scored.

Model: LightGBM binary with init_score = logit(served price), so trees only learn CORRECTIONS to
the odds. Zero trees = the odds exactly. Inputs: the price itself, our xG/xA model (goal_assist_edge),
position, and form as of the gameweek's first kickoff: last 3 / 6 / 38 matches goals, assists, xG,
xA per 90, minutes, starts, penalties, days since last match, team xG last 6, and the player's
trailing (actual - served) gap over his previous 3 / 6 priced weeks.

Walk-forward by gameweek. For each test week: fit on all weeks before the last 3, early-stop and
pick hyperparameters (grid) on those 3 VALIDATION weeks; if no setting beats the plain odds on
validation, use zero trees. Then refit on every earlier week with the chosen tree count and
predict the test week. Scored against the served price and a re-fitted odds-only logistic, on log
loss, Brier, top-10 picks per week, with a player bootstrap.

RESULT (2026-12-15, data to 2026-27 GW15; scored on the 11 weeks GW5-15 where every model exists):
NO EDGE. Goals: log loss .29627 vs served .29505, better in 25% of resamples; top-10 picks 3.36 vs
3.64 a week. Assists: .32235 vs .32100, 20%; top-10 2.00 vs 2.36. Validation picked some trees in
nearly every week (the trees fit the validation weeks), but none of it carried forward. Re-run ~GW19 / season end.
"""
import itertools
import os
import sys
import warnings

import numpy as np
import pandas as pd
import lightgbm as lgb

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tools"))
import goal_assist_edge as gae  # noqa: E402

warnings.filterwarnings("ignore")
VAL_WEEKS, MIN_TRAIN_WEEKS = 3, 8
GRID = [dict(learning_rate=lr, num_leaves=nl, min_data_in_leaf=md, lambda_l2=l2)
        for lr, nl, md, l2 in itertools.product([0.02, 0.05], [3, 7], [60, 200], [5.0, 30.0])]
BASE = dict(objective="binary", feature_fraction=0.7, bagging_fraction=0.8, bagging_freq=1,
            verbose=-1, seed=1, num_threads=4)


def _logit(p):
    p = np.clip(np.asarray(p, float), 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))


def form_features(d, cutoffs):
    """Per (season, gw) cutoff: each player's form from matches strictly before it."""
    d = d.sort_values("date")
    tm = d.groupby(["team", "match_id", "date"], as_index=False)["xg"].sum().sort_values("date")
    out = []
    for (season, gw), cut in cutoffs.items():
        prev = d[d["date"] < cut]
        if prev.empty:
            continue
        g = prev.groupby("player_code")
        f = pd.DataFrame(index=g.size().index)
        for n in (3, 6, 38):
            t = g.tail(n).groupby("player_code")
            m = t["minutes"].sum().clip(lower=1)
            for c in ("goals", "assists", "xg", "xa"):
                f[f"{c}90_{n}"] = t[c].sum() / m * 90
            f[f"mins_{n}"] = t["minutes"].mean()
            f[f"starts_{n}"] = t["minutes"].apply(lambda s: (s >= 60).mean())
            f[f"g_minus_xg_{n}"] = t["goals"].sum() - t["xg"].sum()
            f[f"a_minus_xa_{n}"] = t["assists"].sum() - t["xa"].sum()
        f["pens_6"] = g.tail(6).groupby("player_code")["pens"].sum()
        f["days_since"] = (cut - g["date"].max()).dt.days
        last_team = g["team"].last()
        tprev = tm[tm["date"] < cut].groupby("team").tail(6).groupby("team")["xg"].mean()
        f["team_xg6"] = last_team.map(tprev).values
        f["season"], f["gw"] = season, gw
        out.append(f.reset_index())
    return pd.concat(out, ignore_index=True)


def add_gap(s):
    """Trailing (actual - served) over the player's previous 3 / 6 priced 60+ weeks."""
    s = s.sort_values(["season", "gw"]).copy()
    s["gap"] = s["y"] - s["served"]
    g = s.groupby("player_code")["gap"]
    s["gap3"] = g.transform(lambda x: x.shift().rolling(3, min_periods=1).mean())
    s["gap6"] = g.transform(lambda x: x.shift().rolling(6, min_periods=1).mean())
    s["n_prior"] = g.cumcount()
    return s.drop(columns="gap")


def _ll(p, y):
    return gae.logloss(p, y).mean()


def walk(s, feats):
    order = s[["season", "gw"]].drop_duplicates().sort_values(["season", "gw"]).apply(tuple, axis=1).tolist()
    rank = {w: i for i, w in enumerate(order)}
    ri = np.array([rank[x] for x in zip(s["season"], s["gw"])])
    X, y, base = s[feats].astype(float).values, s["y"].values, _logit(s["served"].values)
    pred, chosen = np.full(len(s), np.nan), []
    for i in range(MIN_TRAIN_WEEKS + VAL_WEEKS, len(order)):
        te = ri == i
        if not te.any():
            continue
        tr, va, full = ri < i - VAL_WEEKS, (ri >= i - VAL_WEEKS) & (ri < i), ri < i
        dtr = lgb.Dataset(X[tr], y[tr], init_score=base[tr], free_raw_data=False)
        dva = lgb.Dataset(X[va], y[va], init_score=base[va], reference=dtr)
        best = (_ll(1 / (1 + np.exp(-base[va])), y[va]), None, 0)    # zero trees = the odds
        for prm in GRID:
            b = lgb.train({**BASE, **prm}, dtr, 1500, valid_sets=[dva],
                          callbacks=[lgb.early_stopping(60, verbose=False)])
            n = b.best_iteration or 0
            if n == 0:
                continue
            p = 1 / (1 + np.exp(-(base[va] + b.predict(X[va], num_iteration=n, raw_score=True))))
            ll = _ll(p, y[va])
            if ll < best[0]:
                best = (ll, prm, n)
        _, prm, n = best
        chosen.append((order[i], n, prm))
        if n == 0:
            pred[te] = s["served"].values[te]
            continue
        b = lgb.train({**BASE, **prm}, lgb.Dataset(X[full], y[full], init_score=base[full]),
                      int(round(n * full.sum() / tr.sum())))
        pred[te] = 1 / (1 + np.exp(-(base[te] + b.predict(X[te], raw_score=True))))
    s = s.assign(gbm=pred).dropna(subset=["gbm"])
    imp = None
    last = [c for c in chosen if c[1] > 0]
    if last:
        _, n, prm = last[-1]
        full = np.ones(len(X), bool)
        b = lgb.train({**BASE, **prm}, lgb.Dataset(X, y, init_score=base), n)
        imp = pd.Series(b.feature_importance("gain"), index=feats).sort_values(ascending=False)
    return s, chosen, imp


def score(s, col):
    p, y = s[col].values, s["y"].values
    top = s.sort_values(col, ascending=False).groupby(["season", "gw"]).head(10)["y"].sum() / s.groupby(["season", "gw"]).ngroups
    return _ll(p, y), ((p - y) ** 2).mean(), top


def boot(s, a, b):
    return gae.boot_better(s[["player_code", "y"]].assign(p=s[a].values),
                           s[["player_code", "y"]].assign(p=s[b].values), 1000)


def main():
    d = gae.load_player_matches()
    r = gae.build_stage2_rows(d, gae.STAGE1_BEST)
    r = r[(r["h"] == "F1") & (r["minutes"].fillna(0) >= gae.MIN_MINUTES)].copy()
    cut = {}
    for (season, gw), wk in d.groupby(["season", "gw"]):
        cut[(season, int(gw))] = wk["date"].min()
    ff = form_features(d, {k: v for k, v in cut.items() if (k[0], k[1]) in set(zip(r["season"], r["gw"]))})
    r = r.merge(ff, on=["season", "gw", "player_code"], how="left")
    r["pos_n"] = r["pos"].map({"DEF": 1, "MID": 2, "FWD": 3})
    for stat in ("goals", "assists"):
        s = r[r["stat"] == stat].copy()
        s["y"] = (s[stat] > 0).astype(float)
        s = add_gap(s)
        s["L_raw"], s["L_xg"] = _logit(s["raw"]), _logit(s["pxg"])
        feats = ["L_raw", "L_xg", "pos_n", "gap3", "gap6", "n_prior", "pens_6", "days_since", "team_xg6"] + \
                [c for c in ff.columns if any(c.startswith(p) for p in ("goals90", "assists90", "xg90", "xa90", "mins_", "starts_", "g_minus", "a_minus"))]
        s, chosen, imp = walk(s, feats)            # GBM first, on every priced week
        s = gae.walk_forward(s, kinds=("odds",), min_weeks=6)
        wk = s[["season", "gw"]].drop_duplicates()
        print(f"\n=== F1 {stat}: {len(s):,} player-games (60+ min), {len(wk)} test weeks "
              f"({wk.iloc[0].season[:4]} GW{wk.iloc[0].gw} -> {wk.iloc[-1].season[:4]} GW{wk.iloc[-1].gw}), {len(feats)} inputs ===")
        print(f"  {'model':<30}{'log loss':>10}{'Brier':>10}{'top10/GW':>10}{'P(beats served)':>17}{'P(beats refit)':>16}")
        for col, lab in (("served", "odds as served"), ("odds", "odds, curve re-fitted"), ("gbm", "LightGBM on top of odds")):
            ll, br, top = score(s, col)
            b1 = "" if col == "served" else f"{boot(s, 'served', col):.0%}"
            b2 = "" if col != "gbm" else f"{boot(s, 'odds', col):.0%}"
            print(f"  {lab:<30}{ll:>10.5f}{br:>10.5f}{top:>10.2f}{b1:>17}{b2:>16}")
        nz = [c for c in chosen if c[1] > 0]
        print(f"  weeks where validation picked ANY trees: {len(nz)}/{len(chosen)}; "
              f"median trees when picked: {int(np.median([c[1] for c in nz])) if nz else 0}")
        for w, n, prm in chosen:
            print(f"    {w[0][:4]} GW{w[1]:>2}: {n:>4} trees {'' if prm is None else prm}")
        if imp is not None:
            print("  top inputs (gain, last fit):", ", ".join(f"{k} {v:.0f}" for k, v in imp.head(8).items()))
        s.to_csv(os.path.join(ROOT, "outputs", f"odds_gbm_edge_{stat}.csv"), index=False)


if __name__ == "__main__":
    main()
