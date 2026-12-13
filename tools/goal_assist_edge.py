"""Can an xG/xA model, stacked with the bookmaker odds, predict F1/F2 goals and assists better
than the odds alone?

    env/Scripts/python tools/goal_assist_edge.py            # full report
    env/Scripts/python tools/goal_assist_edge.py --stage1   # xG model + fixture-curve test only

STAGE 1 (no odds needed; 2024-25 onward, ~20k starts). Each player has an underlying xG (xA)
rate per 90, estimated from every past match with exponential time decay, after dividing out how
easy each fixture was, and pulled toward his position's average when the sample is thin. The
next match's expected xG = rate x fixture curve x minutes. Fixture strength = the team's
log(P(win)/P(lose)) from de-margined closing 1X2 prices (football-data). Three curve versions are
compared on held-out matches (2025-26 + 2026-27, walk-forward by gameweek):
    shared    one curve for everyone (log-linear, plus a 10-bucket win-probability variant)
    group     one curve per position / penalty taker / possession-vs-counter team
    player    a curve per player, shrunk toward his group's
Scored on real outcomes of players who played 60+ minutes.

STAGE 2 (the odds window: 2025-26 GW16-29 + 2026-27 GW1-). Logistic stack fitted walk-forward
by gameweek on earlier weeks only:
    odds-only   logit(y) ~ logit(raw odds) + logit(raw odds)^2   (a re-fitted tail curve)
    stack       ... + logit(xG model)
against the pipeline as served (current longshot curve applied to the raw price). F1 = this
week's price vs this week's outcome; F2 = the archived next-week value vs next week's outcome.
Judged on squared error, log loss, rank match and top-5 pick shortfall, split by odds band.

Odds are unconditional on starting; the xG model is per start. Both are compared on 60+ minute
rows only, so start probability drops out of the comparison.

RESULT (2026-11-29, data to 2026-27 GW11). Stage 1: the fixture curve matters a lot (beats "no
curve" in 100% of resamples); group and per-player curves add nothing (goals 15-37%, assists
28-58% vs shared). Tuned: half-life 730 days, k = 8 (goals) / 20 (assists). Stage 2: NO EDGE on the
current pipeline. Fitted on 2026-27 only (same bookmaker), the stack lost to the served price on
F1 and F2 goals and assists (stack better in 13-49% of resamples). The xG model alone ranks scorers
as well as the odds (F1 goals AUC .783 vs .782) but carries the same information. Assists: the odds
rank clearly better than xA (.665 vs .631). The big pooled F2 gain came from 2025-26, when the archived
F2 numbers came from the old workbook - not a current edge. Tails: the existing longshot curve
already beats a re-fitted one. Re-run at season end.
"""
import argparse
import glob
import os
import re
import sys

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from fpl_pipeline import config, markets, names, rating  # noqa: E402

DATA = os.path.join(ROOT, "fpl_data", "FPL-Core-Insights", "data")
SEASONS = ["2024-2025", "2025-2026", "2026-2027"]
POS = {"Goalkeeper": "GK", "Defender": "DEF", "Midfielder": "MID", "Forward": "FWD"}
MIN_MINUTES = 60


# ----------------------------------------------------------------------------- loading
def _gw(path):
    return int(re.search(r"GW(\d+)", path).group(1))


def _season_files(season, name):
    """[(gw, path)] for one per-gameweek file name in a season (two folder layouts)."""
    pats = [os.path.join(DATA, season, "By Gameweek", "GW*", f"{name}.csv"),
            os.path.join(DATA, season, name, "GW*", f"{name}.csv")]
    out = []
    for p in pats:
        out += [(_gw(f), f) for f in glob.glob(p)]
    return sorted(out)


def _teams(season):
    fs = _season_files(season, "teams") or [(0, os.path.join(DATA, season, "teams", "teams.csv"))]
    t = pd.concat([pd.read_csv(f, usecols=["code", "name"]) for _, f in fs]).drop_duplicates("code")
    t["team"] = names.apply_team_names(t["name"].replace(rating.FOOTBALL_DATA_NAMES))
    return dict(zip(t["code"], t["team"]))


def load_matches(season):
    """PL matches with canonical team names (deduplicated: some GW folders repeat other weeks)."""
    tm = _teams(season)
    fr = []
    for _, f in _season_files(season, "matches"):
        m = pd.read_csv(f)
        if "tournament" in m.columns:
            m = m[m["tournament"].fillna("prem") == "prem"]
        fr.append(m)
    m = pd.concat(fr).drop_duplicates("match_id")
    m = m[m["finished"].astype(str).str.lower() == "true"] if "finished" in m.columns else m
    out = pd.DataFrame({
        "season": season, "match_id": m["match_id"].values,
        "gw": pd.to_numeric(m["gameweek"], errors="coerce").values,
        "date": pd.to_datetime(m["kickoff_time"], utc=True, format="mixed").dt.tz_localize(None).values,
        "home": m["home_team"].map(tm).values, "away": m["away_team"].map(tm).values,
        "home_score": m["home_score"].values, "away_score": m["away_score"].values,
        "home_poss": pd.to_numeric(m.get("home_possession"), errors="coerce").values,
    })
    return out.dropna(subset=["gw", "home", "away"])


def load_closing():
    """De-margined closing 1X2 per match (football-data), keyed (season, home, away)."""
    c = rating.load_matches([rating.season_code(s) for s in SEASONS])
    return c[["season", "HomeTeam", "AwayTeam", "p_home", "p_away"]].rename(
        columns={"HomeTeam": "home", "AwayTeam": "away"}).drop_duplicates(["season", "home", "away"])


def _players(season):
    """FPL id -> (player_code, team, position) per gameweek snapshot (team moves mid-season)."""
    fs = _season_files(season, "players")
    if not fs:
        fs = [(0, os.path.join(DATA, season, "players", "players.csv"))]
    tm = _teams(season)
    fr = []
    for gw, f in fs:
        p = pd.read_csv(f, usecols=["player_code", "player_id", "web_name", "team_code", "position"])
        p["snap_gw"] = gw
        fr.append(p)
    p = pd.concat(fr)
    p["team"] = p["team_code"].map(tm)
    p["pos"] = p["position"].map(POS)
    return p


def load_player_matches():
    """One row per player per PL match he appeared in: xG, xA, goals, assists, minutes, his team,
    the opponent, venue, and the fixture strength d = log(P(team wins)/P(team loses))."""
    closing = load_closing()
    rows = []
    for season in SEASONS:
        mt = load_matches(season).merge(closing, on=["season", "home", "away"], how="left")
        pl = _players(season)
        pm = pd.concat([pd.read_csv(f, usecols=lambda c: c in {
            "player_id", "match_id", "minutes_played", "goals", "assists", "xg", "xa",
            "team_goals_conceded", "penalties_scored", "penalties_missed"}) for _, f in _season_files(season, "playermatchstats")])
        pm = pm.drop_duplicates(["player_id", "match_id"]).merge(mt, on="match_id", how="inner")
        # team at the time: nearest players.csv snapshot at or before the match gameweek
        pl = pl.dropna(subset=["player_id"]).astype({"player_id": "int64", "snap_gw": float}).sort_values("snap_gw")
        pm = pm.dropna(subset=["player_id"]).astype({"player_id": "int64", "gw": float}).sort_values("gw")
        pm = pd.merge_asof(pm, pl[["player_id", "snap_gw", "player_code", "web_name", "team", "pos"]].rename(
            columns={"snap_gw": "gw"}), on="gw", by="player_id", direction="backward")
        miss = pm["team"].isna()
        if miss.any():   # before the first snapshot: take the earliest one
            first = pl.drop_duplicates("player_id")[["player_id", "player_code", "web_name", "team", "pos"]]
            fill = pm.loc[miss, ["player_id"]].merge(first, on="player_id", how="left")
            for c in ["player_code", "web_name", "team", "pos"]:
                pm.loc[miss, c] = fill[c].values
        # a transferred player whose snapshot team is not in this match: resolve by goals conceded
        bad = ~((pm["team"] == pm["home"]) | (pm["team"] == pm["away"]))
        if "team_goals_conceded" in pm.columns:
            conc = pm["team_goals_conceded"]
            is_home = (conc == pm["away_score"]) & (conc != pm["home_score"])
            is_away = (conc == pm["home_score"]) & (conc != pm["away_score"])
            pm.loc[bad & is_home, "team"] = pm.loc[bad & is_home, "home"]
            pm.loc[bad & is_away, "team"] = pm.loc[bad & is_away, "away"]
            bad = ~((pm["team"] == pm["home"]) | (pm["team"] == pm["away"]))
        pm = pm[~bad].copy()
        home = pm["team"] == pm["home"]
        pm["venue"] = np.where(home, "H", "A")
        pm["opp"] = np.where(home, pm["away"], pm["home"])
        pm["p_win"] = np.where(home, pm["p_home"], pm["p_away"])
        pm["p_lose"] = np.where(home, pm["p_away"], pm["p_home"])
        pm["poss"] = np.where(home, pm["home_poss"], 100 - pm["home_poss"])
        pm["season"] = season
        rows.append(pm)
    d = pd.concat(rows, ignore_index=True)
    d = d.rename(columns={"minutes_played": "minutes"})
    for c in ["minutes", "goals", "assists", "xg", "xa", "penalties_scored", "penalties_missed"]:
        d[c] = pd.to_numeric(d.get(c), errors="coerce").fillna(0.0)
    d["d"] = np.log(d["p_win"] / d["p_lose"])
    d["pens"] = d["penalties_scored"] + d["penalties_missed"]
    return d.dropna(subset=["d", "pos", "player_code"]).sort_values("date").reset_index(drop=True)


# ----------------------------------------------------------------------------- stage 1: xG model
STAT_COLS = {"goals": ("xg", "goals"), "assists": ("xa", "assists")}
POS_IDX = {"GK": 0, "DEF": 1, "MID": 2, "FWD": 3}


class Fitted:
    """Player rates + fixture curve fitted on matches before a cutoff."""

    def __init__(self, rate, r0, beta, delta, bucket, c, code_ix, groups):
        self.rate, self.r0, self.beta, self.delta = rate, r0, beta, delta
        self.bucket, self.c, self.code_ix, self.groups = bucket, c, code_ix, groups

    def mu(self, codes, pos, d, minutes90, gkey, bk=None):
        """Expected xG (xA) for rows; unseen players get their position average."""
        ix = np.array([self.code_ix.get(c, -1) for c in codes])
        known = ix >= 0
        r = np.where(known, self.rate[np.maximum(ix, 0)], self.r0[pos])
        if self.bucket is not None:
            f = np.exp(self.bucket[bk])
        else:
            gi = np.array([self.groups.get(g, -1) for g in gkey])
            b = np.where(gi >= 0, self.beta[np.maximum(gi, 0)], self.beta.mean())
            dl = np.where(known, self.delta[np.maximum(ix, 0)], 0.0)
            f = np.exp((b + dl) * d)
        return r * f * minutes90

    def prob(self, mu):
        return 1 - np.exp(-self.c * mu)


def group_keys(rows, train, cutoff, scheme):
    """Curve-group label per row. scheme: '' (shared), or any of 'pos', 'pen', 'style' joined by +."""
    keys = scheme.split("+") if scheme else []
    parts = []
    recent = train[train["date"] >= cutoff - pd.Timedelta(days=365)]
    if "pos" in keys:
        parts.append(rows["pos"].astype(str).values)
    if "pen" in keys:
        takers = set(recent.loc[recent["pens"] > 0, "player_code"])
        parts.append(np.where(rows["player_code"].isin(takers), "pen", "nopen"))
    if "style" in keys:
        poss = recent.drop_duplicates(["match_id", "team"]).groupby("team")["poss"].mean()
        parts.append(np.where(rows["team"].map(poss).fillna(50) >= 50, "poss", "counter"))
    if not parts:
        return np.full(len(rows), "all", dtype=object)
    out = parts[0].astype(object)
    for p in parts[1:]:
        out = out + "|" + p
    return out


def fit(train, stat, cutoff, tau, k, scheme="", lam=None, buckets=None, iters=6):
    """Poisson fit of xG = rate_player x exp(beta_group x d [+ delta_player x d]) x minutes/90 with
    exponential time decay (half-life tau days) and k 90s of shrinkage to the position mean.
    buckets: bucket id per train row -> a step-function curve instead of log-linear."""
    xcol, ycol = STAT_COLS[stat]
    x, m, d = train[xcol].values, train["minutes"].values / 90, train["d"].values
    w = 0.5 ** ((cutoff - train["date"]).dt.days.values / tau)
    uniq, pi = np.unique(train["player_code"].values, return_inverse=True)
    n = len(uniq)
    posv = train["pos"].map(POS_IDX).values
    ppos = np.zeros(n, dtype=int)
    ppos[pi] = posv                                      # latest row wins (train is date-sorted)
    gu, gi = np.unique(group_keys(train, train, cutoff, scheme), return_inverse=True)
    beta, delta = np.zeros(len(gu)), np.zeros(n)
    bucket = np.zeros(int(buckets.max()) + 1) if buckets is not None else None

    def curve():
        return np.exp(bucket[buckets]) if bucket is not None else np.exp(beta[gi] * d + delta[pi] * d)

    for _ in range(iters):
        e = curve()
        r0 = np.bincount(posv, w * x, 4) / np.maximum(np.bincount(posv, w * m * e, 4), 1e-9)
        rate = (np.bincount(pi, w * x, n) + k * r0[ppos]) / (np.bincount(pi, w * m * e, n) + k)
        if bucket is not None:
            nb = len(bucket)
            base = rate[pi] * m
            bucket = np.log(np.maximum(np.bincount(buckets, w * x, nb), 1e-9)
                            / np.maximum(np.bincount(buckets, w * base, nb), 1e-9))
            bucket -= np.average(bucket, weights=np.maximum(np.bincount(buckets, w, nb), 1e-9))
            continue
        mu = rate[pi] * m * e
        beta += np.bincount(gi, w * d * (x - mu), len(gu)) / np.maximum(np.bincount(gi, w * d * d * mu, len(gu)), 1e-9)
        if lam is not None:
            mu = rate[pi] * m * curve()
            delta += (np.bincount(pi, w * d * (x - mu), n) - lam * delta) / (np.bincount(pi, w * d * d * mu, n) + lam)
    # calibration: P(event) = 1 - exp(-c * mu), c matched on last year's 60+ minute rows
    mu = rate[pi] * m * curve()
    sel = (train["minutes"].values >= MIN_MINUTES) & ((cutoff - train["date"]).dt.days.values < 365)
    y = (train[ycol].values[sel] > 0).mean()
    lo, hi = 0.1, 5.0
    for _ in range(40):
        c = (lo + hi) / 2
        lo, hi = (c, hi) if (1 - np.exp(-c * mu[sel])).mean() < y else (lo, c)
    return Fitted(rate, r0, beta, delta, bucket, (lo + hi) / 2, dict(zip(uniq, range(n))),
                  dict(zip(gu, range(len(gu)))))


def logloss(p, y):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return -(y * np.log(p) + (1 - y) * np.log(1 - p))


def stage1(d, stat, tau, k, scheme="", lam=None, use_buckets=False, seasons=("2025-2026", "2026-2027"), edges=None):
    """Walk-forward by gameweek: fit on everything before the gameweek's first kickoff, predict
    that gameweek's 60+ minute outfield rows (with their actual minutes)."""
    xcol, ycol = STAT_COLS[stat]
    bk_all = np.digitize(d["p_win"].values, edges) if use_buckets else None
    out = []
    for (season, gw), wk in d[d["season"].isin(seasons)].groupby(["season", "gw"]):
        test = wk[(wk["minutes"] >= MIN_MINUTES) & (wk["pos"] != "GK")]
        if test.empty:
            continue
        cutoff = wk["date"].min()
        tr = (d["date"] < cutoff).values
        train = d[tr]
        f = fit(train, stat, cutoff, tau, k, scheme, lam, bk_all[tr] if use_buckets else None)
        mu = f.mu(test["player_code"].values, test["pos"].map(POS_IDX).values, test["d"].values,
                  test["minutes"].values / 90, group_keys(test, train, cutoff, scheme),
                  bk_all[test.index.values] if use_buckets else None)
        out.append(pd.DataFrame({"season": season, "gw": gw, "player_code": test["player_code"].values,
                                 "pos": test["pos"].values, "p": f.prob(mu),
                                 "y": (test[ycol].values > 0).astype(float)}))
    return pd.concat(out, ignore_index=True)


def score(pr):
    """Mean log loss, Brier, and goals (assists) landed by each gameweek's top-10 picks."""
    ll = logloss(pr["p"].values, pr["y"].values).mean()
    br = ((pr["p"] - pr["y"]) ** 2).mean()
    top = pr.sort_values("p", ascending=False).groupby(["season", "gw"]).head(10)["y"].sum() / pr.groupby(["season", "gw"]).ngroups
    return ll, br, top


def boot_better(a, b, n=400, seed=0):
    """Share of player-bootstrap resamples in which b has a lower log loss than a (paired rows)."""
    df = pd.DataFrame({"c": a["player_code"].values,
                       "diff": logloss(a["p"].values, a["y"].values) - logloss(b["p"].values, b["y"].values)})
    g = df.groupby("c")["diff"].agg(["sum", "size"])
    s, z = g["sum"].values, g["size"].values
    rng = np.random.default_rng(seed)
    wins = sum(s[ix].sum() / z[ix].sum() > 0 for ix in (rng.integers(0, len(g), len(g)) for _ in range(n)))
    return wins / n


def run_stage1(d):
    edges = np.quantile(d["p_win"], np.linspace(0.1, 0.9, 9))
    flat = d.copy()
    flat["d"] = 0.0                                        # fixture strength ignored
    for stat in ["goals", "assists"]:
        print(f"\n=== STAGE 1 · {stat}: xG model, walk-forward, 60+ min outfield rows ===")
        best = None
        print("  tuning on 2025-26 (shared curve):   half-life     k   log loss   top-10/GW")
        for tau in [180, 365, 730]:
            for k in [3, 8, 20]:
                ll, _, top = score(stage1(d, stat, tau, k, seasons=("2025-2026",)))
                print(f"  {'':35}{tau:>8}d {k:>5}   {ll:.5f}   {top:.2f}")
                if best is None or ll < best[0]:
                    best = (ll, tau, k)
        _, tau, k = best
        print(f"  -> half-life {tau} days, shrinkage k = {k}")
        res = {"no fixture curve": stage1(flat, stat, tau, k),
               "shared log-linear": stage1(d, stat, tau, k),
               "shared 10 win-prob buckets": stage1(d, stat, tau, k, use_buckets=True, edges=edges),
               "group: position": stage1(d, stat, tau, k, scheme="pos"),
               "group: position+penalty": stage1(d, stat, tau, k, scheme="pos+pen"),
               "group: position+style": stage1(d, stat, tau, k, scheme="pos+style"),
               "group: pos+pen+style": stage1(d, stat, tau, k, scheme="pos+pen+style")}
        for lam in [3.0, 10.0, 30.0]:
            res[f"player curves (shrink {lam:g})"] = stage1(d, stat, tau, k, scheme="pos", lam=lam)
        base = res["shared log-linear"]
        print(f"\n  {'version':<32}{'25-26 ll':>10}{'26-27 ll':>10}{'Brier':>9}{'top10/GW':>10}{'beats shared':>14}")
        for name, pr in res.items():
            s1, s2 = pr["season"] == "2025-2026", pr["season"] == "2026-2027"
            l1 = logloss(pr.loc[s1, "p"].values, pr.loc[s1, "y"].values).mean()
            l2 = logloss(pr.loc[s2, "p"].values, pr.loc[s2, "y"].values).mean()
            ll, br, top = score(pr)
            b = "" if pr is base else f"{boot_better(base, pr):.0%}"
            print(f"  {name:<32}{l1:>10.5f}{l2:>10.5f}{br:>9.5f}{top:>10.2f}{b:>14}")


# ----------------------------------------------------------------------------- stage 2: vs the odds
ODDS_COL = {"goals": "Score 1+", "assists": "Assist"}


def fpl_outcomes():
    """FPL-scored goals/assists/minutes per (season, FPL id, gameweek) - what actually pays."""
    fr = []
    for season in SEASONS[1:]:
        for gw, f in _season_files(season, "player_gameweek_stats"):
            try:
                g = pd.read_csv(f, usecols=["id", "gw", "minutes", "goals_scored", "assists"])
            except ValueError:
                continue
            g = g[pd.to_numeric(g["gw"], errors="coerce") == gw].drop_duplicates("id")
            g["season"] = season
            fr.append(g)
    o = pd.concat(fr, ignore_index=True).rename(columns={"id": "player_id", "goals_scored": "goals"})
    return o.astype({"player_id": "int64", "gw": "int64"})


def single_match_teams():
    """(season, gw, team) for teams with exactly one PL match that gameweek (no doubles/blanks)."""
    fr = []
    for season in SEASONS[1:]:
        m = load_matches(season)
        t = pd.concat([m[["gw", "home"]].rename(columns={"home": "team"}), m[["gw", "away"]].rename(columns={"away": "team"})])
        c = t.groupby(["gw", "team"]).size().reset_index(name="n")
        c["season"] = season
        fr.append(c[c["n"] == 1])
    return pd.concat(fr)[["season", "gw", "team"]].astype({"gw": "int64"})


def raw_price(arch, stat):
    """Archived F1 probability back to the raw de-margined price (odds / MARGIN_PLAYER), undoing
    whichever longshot curve that week was archived under. 2025-26 was archived without one."""
    col = f"F1 {ODDS_COL[stat]}"
    p = arch[col].astype(float).copy()
    cur = arch["Season"] == "2026-2027"
    if stat == "goals":
        p[cur] = markets.recalibrate(p[cur], config.LONGSHOT_CALIBRATION, [])
        return p
    done = pd.Series(False, index=arch.index)
    for season, g0, g1, knots in config.ASSIST_CURVE_REGIMES:
        m = (arch["Season"] == season) & arch["Gameweek"].between(g0, g1)
        p[m] = markets.recalibrate(p[m], knots, [])
        done |= m
    m = cur & ~done
    p[m] = markets.recalibrate(p[m], config.LONGSHOT_CALIBRATION_ASSIST, [])
    return p


def served(raw, stat):
    """The current pipeline's probability for a raw price (today's longshot curve)."""
    knots = config.LONGSHOT_CALIBRATION if stat == "goals" else config.LONGSHOT_CALIBRATION_ASSIST
    return markets.longshot_calibrate(pd.Series(raw), knots=knots).values


def build_stage2_rows(d, params, scheme=""):
    """One row per archived player-week with a real price: raw price, served probability, xG-model
    probability (rates as of that gameweek's first kickoff), for F1 (this week) and F2 (next week),
    joined to the FPL outcome of the target gameweek."""
    cols = ["Season", "Gameweek", "player_id", "Player Name", "Position", "Team",
            "F1 Score 1+", "F1 Assist", "F1 Win", "F1 Opponent Win",
            "F2 Score 1+", "F2 Assist", "F2 Win", "F2 Opponent Win"]
    arch = pd.read_csv(os.path.join(config.INPUTS_DIR, "historical_player_data.csv"), usecols=cols, low_memory=False)
    arch = arch.dropna(subset=["player_id"]).astype({"player_id": "int64", "Gameweek": "int64"})
    arch = arch[arch["Position"] != "GK"]
    codes = pd.concat([_players(s).assign(season=s) for s in SEASONS[1:]])
    codes = codes.dropna(subset=["player_id"]).astype({"player_id": "int64"}).drop_duplicates(["season", "player_id"], keep="last")
    arch = arch.merge(codes[["season", "player_id", "player_code"]].rename(columns={"season": "Season"}),
                      on=["Season", "player_id"], how="left")
    out_df, singles = fpl_outcomes(), single_match_teams()
    pos_ix = arch["Position"].map(POS_IDX).fillna(2).astype(int).values
    rows = []
    for stat in ["goals", "assists"]:
        raw1 = raw_price(arch, stat)
        tau, k = params[stat]
        for (season, gw), wk in arch.groupby(["Season", "Gameweek"]):
            sm = d[(d["season"] == season) & (d["gw"] == gw)]
            cutoff = sm["date"].min() if len(sm) else d.loc[d["season"] == season, "date"].max() + pd.Timedelta(days=3)
            train = d[d["date"] < cutoff]
            f = fit(train, stat, cutoff, tau, k, scheme)
            # expected minutes when he plays 60+ (decayed mean, shrunk to 85)
            t60 = train[train["minutes"] >= MIN_MINUTES]
            w60 = 0.5 ** ((cutoff - t60["date"]).dt.days.values / tau)
            mins = ((t60["minutes"] * w60).groupby(t60["player_code"]).sum() + 5 * 85) / (pd.Series(w60, index=t60.index).groupby(t60["player_code"]).sum() + 5)
            pc = wk["player_code"].values
            m90 = pd.Series(pc).map(mins).fillna(85).values / 90
            gkey = group_keys(pd.DataFrame({"pos": wk["Position"].values, "player_code": pc, "team": wk["Team"].values}),
                              train, cutoff, scheme)
            for h, tgw in (("F1", gw), ("F2", gw + 1)):
                pw, po = wk[f"{h} Win"].astype(float).values, wk[f"{h} Opponent Win"].astype(float).values
                dd = np.log(np.clip(pw, 0.01, 0.99) / np.clip(po, 0.01, 0.99))
                pxg = f.prob(f.mu(pc, pos_ix[wk.index], dd, m90, gkey))
                odds = raw1[wk.index].values if h == "F1" else wk[f"F2 {ODDS_COL[stat]}"].astype(float).values
                rows.append(pd.DataFrame({
                    "stat": stat, "h": h, "season": season, "gw": gw, "tgw": tgw,
                    "player_id": wk["player_id"].values, "player_code": pc, "name": wk["Player Name"].values,
                    "team": wk["Team"].values, "pos": wk["Position"].values,
                    "raw": odds, "served": served(odds, stat) if h == "F1" else odds, "pxg": pxg}))
    r = pd.concat(rows, ignore_index=True)
    r = r.dropna(subset=["raw", "pxg"])
    r = r[(r["raw"] > 0) & (r["raw"] < 1)]
    r = r.merge(singles.rename(columns={"gw": "tgw"}), on=["season", "tgw", "team"], how="inner")
    r = r.merge(out_df.rename(columns={"gw": "tgw"}), on=["season", "tgw", "player_id"], how="left")
    return r


def _logit(p):
    p = np.clip(np.asarray(p, dtype=float), 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))


def _design(r, kind):
    L = _logit(r["raw"].values)
    X = _logit(r["pxg"].values)
    cols = {"odds": [L, L ** 2], "stack": [L, L ** 2, X], "stack+": [L, L ** 2, X, L * X], "xg": [X, X ** 2]}[kind]
    return np.column_stack(cols)


def walk_forward(r, kinds=("odds", "stack", "stack+", "xg"), min_weeks=6):
    """Fit each logistic on all EARLIER weeks (both seasons) and predict the next week."""
    from sklearn.linear_model import LogisticRegression
    order = r[["season", "gw"]].drop_duplicates().sort_values(["season", "gw"]).apply(tuple, axis=1).tolist()
    key = list(zip(r["season"], r["gw"]))
    rank = {wk: i for i, wk in enumerate(order)}
    ri = np.array([rank[x] for x in key])
    out = {kd: np.full(len(r), np.nan) for kd in kinds}
    for i in range(min_weeks, len(order)):
        tr, te = ri < i, ri == i
        if not te.any():
            continue
        y = r["y"].values[tr]
        for kd in kinds:
            Xtr, Xte = _design(r[tr], kd), _design(r[te], kd)
            mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-9
            lr = LogisticRegression(C=1.0, max_iter=500).fit((Xtr - mu) / sd, y)
            out[kd][te] = lr.predict_proba((Xte - mu) / sd)[:, 1]
    for kd in kinds:
        r[kd] = out[kd]
    return r.dropna(subset=list(kinds))


def _rows_score(r, col):
    p, y = r[col].values, r["y"].values
    top = r.sort_values(col, ascending=False).groupby(["season", "gw"]).head(10)["y"].sum() / r.groupby(["season", "gw"]).ngroups
    return logloss(p, y).mean(), ((p - y) ** 2).mean(), top


def _boot(r, a, b, n=400):
    pa = r[["player_code", "y"]].assign(p=r[a].values)
    pb = r[["player_code", "y"]].assign(p=r[b].values)
    return boot_better(pa, pb, n)


STAGE1_BEST = {"goals": (730, 8), "assists": (730, 20)}   # half-life days, shrinkage k (2025-26 tuning)


def run_stage2(d, params=STAGE1_BEST, scheme=""):
    r = build_stage2_rows(d, params, scheme)
    r = r[r["minutes"].fillna(0) >= MIN_MINUTES].copy()
    for stat in ["goals", "assists"]:
        for h in ["F1", "F2"]:
            s = r[(r["stat"] == stat) & (r["h"] == h)].copy()
            s["y"] = (s[stat] > 0).astype(float)
            s = walk_forward(s)
            wk = s[["season", "gw"]].drop_duplicates()
            print(f"\n=== STAGE 2 · {h} {stat}: {len(s):,} player-games of 60+ min, {len(wk)} test weeks "
                  f"({wk.iloc[0].season[:4]} GW{wk.iloc[0].gw} -> {wk.iloc[-1].season[:4]} GW{wk.iloc[-1].gw}) ===")
            print(f"  {'model':<34}{'log loss':>10}{'Brier':>10}{'top10/GW':>10}{'beats served':>14}{'beats odds refit':>18}")
            names_ = {"served": "pipeline as served", "odds": "odds, tail curve re-fitted",
                      "stack": "odds + xG model (stack)", "stack+": "stack + interaction", "xg": "xG model alone"}
            for col, label in names_.items():
                ll, br, top = _rows_score(s, col)
                b1 = "" if col == "served" else f"{_boot(s, 'served', col):.0%}"
                b2 = "" if col in ("served", "odds") else f"{_boot(s, 'odds', col):.0%}"
                print(f"  {label:<34}{ll:>10.5f}{br:>10.5f}{top:>10.2f}{b1:>14}{b2:>18}")
            edges = [0, .05, .10, .15, .25, .40, 1.01]
            print(f"\n  by price band   {'n':>6}{'served':>9}{'refit':>8}{'stack':>8}{'actual':>8}")
            band = pd.cut(s["served"], edges, right=False)
            for b, g in s.groupby(band, observed=True):
                print(f"  {str(b):<16}{len(g):>6}{g["served"].mean():>9.1%}{g["odds"].mean():>8.1%}{g["stack"].mean():>8.1%}{g["y"].mean():>8.1%}")
            s.to_csv(os.path.join(SCRATCH, f"stage2_{h}_{stat}.csv"), index=False)


SCRATCH = os.environ.get("GA_EDGE_OUT", os.path.join(ROOT, "outputs"))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true", help="loader sanity check only")
    ap.add_argument("--stage1", action="store_true", help="xG model + fixture-curve comparison only")
    a = ap.parse_args()
    d = load_player_matches()
    if a.stage1:
        run_stage1(d)
        sys.exit()
    if not a.check:
        run_stage2(d)
        sys.exit()
    print(d.groupby("season").agg(rows=("xg", "size"), matches=("match_id", "nunique"),
                                  xg=("xg", "sum"), goals=("goals", "sum"), xa=("xa", "sum"),
                                  assists=("assists", "sum"), d_na=("d", lambda s: s.isna().sum())))
