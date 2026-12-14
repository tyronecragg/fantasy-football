"""Keeper saves on 10 seasons (2026-12-14): would a longer history improve our 3+/6+ saves chances?

Data (cached under fpl_data/research/ - NOT fpl_data/football_data, which the live rating loads wholesale):
  vaastav/Fantasy-Premier-League per-GW FPL stats 2016-17..2025-26 (keeper saves, minutes),
  football-data.co.uk E0 closing odds + shots on target for the same seasons.
Target per team-match: the keeper with the most minutes made 3+ (6+) saves.
Walk-forward by season (train on every earlier season, test on the next), test seasons 2019-20..2025-26.
  A  live formula  model.baseline("saves3"/"saves6", win, opp, GK, home)
  B  logistic on win, opp, home                 (same info, refit on all earlier seasons)
  B2 same, trained on the previous 2 seasons only (what "more data" buys)
  C  B + market-implied goals for/against (1X2 + over/under 2.5)
  D  C + as-of shots-on-target rates (team's SOT conceded, opponent's SOT for; season-to-date shrunk to last season)
  E  LightGBM on D's features
Run: env/Scripts/python tools/saves_history_test.py
"""
import io, os, sys, warnings
import numpy as np, pandas as pd, requests
warnings.filterwarnings("ignore")
ROOT = r"C:\Users\Tyrone\Documents\FPL"; os.chdir(ROOT); sys.path.insert(0, ROOT)
from fpl_pipeline import model, names, rating  # noqa

CACHE = os.path.join(ROOT, "fpl_data", "research"); os.makedirs(CACHE, exist_ok=True)
SEASONS = [f"{y}-{str(y + 1)[2:]}" for y in range(2016, 2027)]   # 2026-27 = season to date
VA = "https://raw.githubusercontent.com/vaastav/Fantasy-Premier-League/master/data/"


def get(url, path):
    if not os.path.exists(path):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        r = requests.get(url, timeout=60); r.raise_for_status()
        open(path, "wb").write(r.content)
    return path


MTL = pd.read_csv(get(VA + "master_team_list.csv", os.path.join(CACHE, "vaastav", "master_team_list.csv")))
rows = []
for s in SEASONS:
    d = os.path.join(CACHE, "vaastav", s)
    gw = pd.read_csv(get(VA + f"{s}/gws/merged_gw.csv", os.path.join(d, "merged_gw.csv")), encoding="latin-1", low_memory=False)
    pr = pd.read_csv(get(VA + f"{s}/players_raw.csv", os.path.join(d, "players_raw.csv")), encoding="latin-1", low_memory=False)
    if (MTL.season == s).any():
        tm = MTL[MTL.season == s].set_index("team")["team_name"]
    else:                                   # master list stops at 2023-24
        tm = pd.read_csv(get(VA + f"{s}/teams.csv", os.path.join(d, "teams.csv"))).set_index("id")["name"]
    gk_ids = set(pr.loc[pr.element_type == 1, "id"])
    g = gw[gw.element.isin(gk_ids) & (gw.minutes > 0)].copy()
    g["was_home"] = g.was_home.astype(str).str.lower().isin(["true", "1"])
    try:                                    # fixture -> own team (handles mid-season moves); 2016-17 has no fixtures file
        fx = pd.read_csv(get(VA + f"{s}/fixtures.csv", os.path.join(d, "fixtures.csv")))
        g = g.merge(fx[["id", "team_h", "team_a"]], left_on="fixture", right_on="id", how="left", suffixes=("", "_fx"))
        g["team"] = np.where(g.was_home, g.team_h, g.team_a)
    except requests.HTTPError:
        g["team"] = g.element.map(pr.set_index("id")["team"])
    g = g.sort_values("minutes").drop_duplicates(["fixture", "team"], keep="last")        # main keeper per team-match
    opp_id = g.opponent_team
    rows.append(pd.DataFrame({"season": s, "home": g.was_home.values, "team": names.apply_team_names(g.team.map(tm)).values,
                              "opp": names.apply_team_names(opp_id.map(tm)).values, "saves": g.saves.values, "mins": g.minutes.values}))
K = pd.concat(rows, ignore_index=True)

FD = []
for s in SEASONS:
    code = s[2:4] + s[5:7]
    fdp = (os.path.join(rating.FOOTBALL_DATA_DIR, f"E0_{code}.csv") if code == "2627"     # live season: read the pipeline's cache
           else get(rating.URL.format(season=code), os.path.join(CACHE, "football_data_old", f"E0_{code}.csv")))
    raw = pd.read_csv(io.StringIO(open(fdp,
                                       encoding="utf-8-sig", errors="ignore").read()))
    ch = [c for c in (("AvgCH", "AvgCD", "AvgCA"), ("PSCH", "PSCD", "PSCA"), ("B365H", "B365D", "B365A")) if c[0] in raw]
    h, dr, a = ch[0]
    raw = raw.dropna(subset=[h, dr, a, "HomeTeam"])
    inv = 1 / raw[h] + 1 / raw[dr] + 1 / raw[a]
    ov = next((raw[c] for c in ("AvgC>2.5", "PC>2.5", "Avg>2.5", "BbAv>2.5") if c in raw), None)
    un = next((raw[c] for c in ("AvgC<2.5", "PC<2.5", "Avg<2.5", "BbAv<2.5") if c in raw), None)
    p_over = ((1 / ov) / (1 / ov + 1 / un)).fillna(0.52).values if ov is not None else np.full(len(raw), 0.52)
    ph, pa = ((1 / raw[h]) / inv).values, ((1 / raw[a]) / inv).values
    lh, la = rating.implied_goals(ph, pa, p_over)
    FD.append(pd.DataFrame({"season": s, "date": pd.to_datetime(raw.Date, dayfirst=True),
                            "HomeTeam": names.apply_team_names(raw.HomeTeam.replace(rating.FOOTBALL_DATA_NAMES)).values,
                            "AwayTeam": names.apply_team_names(raw.AwayTeam.replace(rating.FOOTBALL_DATA_NAMES)).values,
                            "ph": ph, "pa": pa, "lh": lh, "la": la, "HST": raw.HST.values, "AST": raw.AST.values}))
FD = pd.concat(FD, ignore_index=True)

# team-perspective long frame + as-of shots-on-target rates
L = pd.concat([pd.DataFrame({"season": FD.season, "date": FD.date, "team": FD.HomeTeam, "opp": FD.AwayTeam, "home": True, "win": FD.ph,
                             "oppw": FD.pa, "lam_for": FD.lh, "lam_ag": FD.la, "sot_for": FD.HST, "sot_ag": FD.AST}),
               pd.DataFrame({"season": FD.season, "date": FD.date, "team": FD.AwayTeam, "opp": FD.HomeTeam, "home": False, "win": FD.pa,
                             "oppw": FD.ph, "lam_for": FD.la, "lam_ag": FD.lh, "sot_for": FD.AST, "sot_ag": FD.HST})]).sort_values("date")
LG = L.groupby("season").sot_for.mean()


def asof(col):
    """Season-to-date mean of `col` before this match, shrunk (8 pseudo-matches) toward the team's last-season mean
    (promoted / no history -> league mean)."""
    prev = L.groupby(["season", "team"])[col].mean()
    g = L.groupby(["season", "team"])[col]
    cum = g.cumsum() - L[col]; n = g.cumcount()
    ps = [SEASONS[SEASONS.index(s) - 1] if SEASONS.index(s) > 0 else None for s in L.season]
    prior = np.array([prev.get((p, t), np.nan) if p else np.nan for p, t in zip(ps, L.team)])
    prior = np.where(np.isnan(prior), L.season.map(LG).values, prior)
    return (cum.values + 8 * prior) / (n.values + 8)


L["sot_ag_rate"] = asof("sot_ag"); L["sot_for_rate"] = asof("sot_for")
L = L.merge(L[["season", "date", "team", "sot_for_rate"]].rename(columns={"team": "opp", "sot_for_rate": "opp_sot_for_rate"}),
            on=["season", "date", "opp"], how="left")
D = K.merge(L, on=["season", "team", "opp", "home"], how="inner")
print(f"keeper team-matches: {len(K)}, matched to odds: {len(D)} ({len(D) / len(K):.1%})")
print(D.groupby("season").agg(n=("saves", "size"), avg_saves=("saves", "mean"), p3=("saves", lambda x: (x >= 3).mean()),
                              p6=("saves", lambda x: (x >= 6).mean())).round(3).to_string())

from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
import lightgbm as lgb

FB = ["win", "oppw", "home"]; FC = FB + ["lam_for", "lam_ag"]; FD_ = FC + ["sot_ag_rate", "opp_sot_for_rate"]
D["home"] = D.home.astype(float)
TEST = SEASONS[3:]
rng = np.random.default_rng(0)
for thr, stat in [(3, "saves3"), (6, "saves6")]:
    D["y"] = (D.saves >= thr).astype(float)
    D["A"] = model.baseline(stat, D.win, D.oppw, pd.Series("GK", index=D.index), D.home.astype(bool)).clip(0.001, 0.999)
    for c in ["B", "B2", "C", "D", "E"]:
        D[c] = np.nan
    for s in TEST:
        i = SEASONS.index(s); tr = D.season.isin(SEASONS[:i]); tr2 = D.season.isin(SEASONS[max(0, i - 2):i]); te = D.season == s
        for c, f, m in [("B", FB, tr), ("B2", FB, tr2), ("C", FC, tr), ("D", FD_, tr)]:
            lr = LogisticRegression(C=1.0, max_iter=1000).fit(D.loc[m, f], D.y[m])
            D.loc[te, c] = lr.predict_proba(D.loc[te, f])[:, 1]
        b = lgb.train(dict(objective="binary", learning_rate=0.03, num_leaves=7, min_data_in_leaf=100, verbose=-1, seed=1),
                      lgb.Dataset(D.loc[tr, FD_], D.y[tr]), num_boost_round=200)
        D.loc[te, "E"] = b.predict(D.loc[te, FD_])
    E = D[D.season.isin(TEST)]
    print(f"\n===== {thr}+ saves: {len(E)} keeper-matches, test seasons {TEST[0]}..{TEST[-1]} =====")
    grp = E.season + "|" + E.team
    out = []
    for c, lab in [("A", "live formula"), ("B", "refit win/opp/home, all past seasons"), ("B2", "same, last 2 seasons only"),
                   ("C", "+ market goals for/against"), ("D", "+ shots-on-target rates"), ("E", "learned model (GBM)")]:
        br = (E[c] - E.y) ** 2; d = (br - (E.A - E.y) ** 2).groupby(grp).sum(); u = d.index.values
        bs = [d.reindex(rng.choice(u, len(u))).sum() for _ in range(1000)]
        out.append({"model": lab, "pred/actual": round(E[c].mean() / E.y.mean(), 3), "brier": round(br.mean(), 5),
                    "ranking (AUC)": round(roc_auc_score(E.y, E[c]), 4), "P(better than live formula)": round(np.mean(np.array(bs) < 0), 2)})
    print(pd.DataFrame(out).to_string(index=False))
    print("by season, Brier change vs live formula (x1e-4, negative = better):")
    for s, e in E.groupby("season"):
        base = ((e.A - e.y) ** 2).mean()
        print(f"  {s} n={len(e)} pred/actual live {e.A.mean() / e.y.mean():.2f}  " +
              "  ".join(f"{c} {(((e[c] - e.y) ** 2).mean() - base) * 1e4:+.0f}" for c in ["B", "B2", "C", "D", "E"]))
    D[f"D_{stat}"] = D["D"]; D[f"A_{stat}"] = D["A"]
D.to_csv(os.path.join(CACHE, "saves_history_rows.csv"), index=False)
