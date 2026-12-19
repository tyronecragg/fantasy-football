"""tools/bonus_features.py - Can FPL's own stats predict bonus better than the live share? Pooled 2025-26 GW16-29 + 2026-27 GW1-15,
leave-one-gameweek-out. Trailing stats use only EARLIER gameweeks of the same season (no leakage)."""
import glob, os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); os.chdir(ROOT); sys.path.insert(0, ROOT)
import numpy as np, pandas as pd
from fpl_pipeline import config, model
GPTS = {"GK": 12, "DEF": 12, "MID": 18, "FWD": 24}

# ---- actuals + trailing features per season
fr = []
for p in glob.glob("fpl_data/FPL-Core-Insights/data/*/By Gameweek/GW*/player_gameweek_stats.csv"):
    d = pd.read_csv(p, usecols=["id", "gw", "bonus", "bps", "starts", "minutes", "goals_scored", "assists", "clean_sheets",
                                "saves", "penalties_order", "corners_and_indirect_freekicks_order", "direct_freekicks_order",
                                "threat", "creativity", "influence", "defensive_contribution"])
    d["Season"] = p.replace("\\", "/").split("/")[3]; fr.append(d)
act = pd.concat(fr).drop_duplicates(["Season", "id", "gw"]).rename(columns={"id": "player_id", "gw": "Gameweek"})
for c in ["player_id", "Gameweek"]:
    act[c] = pd.to_numeric(act[c], errors="coerce")
act = act.dropna(subset=["player_id", "Gameweek"]).sort_values(["Season", "player_id", "Gameweek"])

a = pd.read_csv("inputs/historical_player_data.csv", low_memory=False)
for c in ["Gameweek", "player_id", "F1 XP Pre", "F1 Start", "F1 Win", "F1 Opponent Win", "F1 Score 1+", "F1 Score 2+",
          "F1 Score 3+", "F1 Assist", "F1 Clean Sheet", "F1 Defensive Contribution - DEF", "F1 Defensive Contribution - MID", "F1 3+ Saves"]:
    a[c] = pd.to_numeric(a[c], errors="coerce")
a = a.dropna(subset=["Gameweek", "player_id", "F1 XP Pre", "F1 Win"])
a = a[a["F1 Start"] > 0]
pos_of = a.drop_duplicates(["Season", "player_id"]).set_index(["Season", "player_id"])["Position"]

act["Position"] = pos_of.reindex(list(zip(act.Season, act.player_id))).values
act["base_bps"] = (act["bps"] - act["goals_scored"] * act["Position"].map(GPTS).fillna(18) - 9 * act["assists"]
                   - 12 * act["clean_sheets"] * act["Position"].isin(["GK", "DEF"]))
st = act[act["starts"] == 1].copy()
for col in ["base_bps", "bps", "bonus", "threat", "creativity"]:
    g = st.groupby(["Season", "player_id"])[col]
    st[f"cum_{col}"] = g.cumsum() - st[col]                 # strictly earlier starts
st["n_prior"] = st.groupby(["Season", "player_id"]).cumcount()
# attach "as of gameweek M" trailing sums (last start before M) to every archive row
key = ["Season", "player_id"]
trail = st[key + ["Gameweek", "n_prior", "cum_base_bps", "cum_bps", "cum_bonus", "cum_threat", "cum_creativity",
                  "base_bps", "bps", "bonus", "threat", "creativity"]].copy()
for col in ["base_bps", "bps", "bonus", "threat", "creativity"]:
    trail[f"cum_{col}"] += trail[col]                       # inclusive of that start, used for LATER gameweeks
trail["n_prior"] += 1
trail = trail.drop(columns=["base_bps", "bps", "bonus", "threat", "creativity"]).rename(columns={"Gameweek": "asof"})
d = a.merge(act.drop(columns=["Position"]), on=["Season", "player_id", "Gameweek"], how="left")
d["bonus"] = d["bonus"].fillna(0.0)
d = d[d.groupby("Season")["Gameweek"].transform(lambda s: s.isin(act[act.Season == s.name].Gameweek.unique()))]
d = d.sort_values("Gameweek")
trail = trail.sort_values("asof")
d["asof_gw"] = (d["Gameweek"] - 1).astype(float)
trail["asof"] = trail["asof"].astype(float); trail["player_id"] = trail["player_id"].astype(float); d["player_id"] = d["player_id"].astype(float)
d = pd.merge_asof(d, trail, left_on="asof_gw", right_on="asof", by=key, direction="backward")
d["n_prior"] = d["n_prior"].fillna(0)
for col in ["base_bps", "bps", "bonus", "threat", "creativity"]:
    d[f"cum_{col}"] = d[f"cum_{col}"].fillna(0)
K = 4
for col in ["base_bps", "bonus", "threat", "creativity"]:
    pm = (d.groupby("Position")[f"cum_{col}"].sum() / d.groupby("Position")["n_prior"].sum())
    d[f"tr_{col}"] = (d[f"cum_{col}"] + K * d["Position"].map(pm)) / (d["n_prior"] + K)   # shrunk per-start mean

s = d["F1 Start"]
d["eg"] = d["F1 Score 1+"].fillna(0) + d["F1 Score 2+"].fillna(0) + d["F1 Score 3+"].fillna(0)
d["ea"] = d["F1 Assist"].fillna(0); d["cs"] = d["F1 Clean Sheet"].fillna(0)
d["pen"] = (d["penalties_order"] == 1).astype(float)
d["setp"] = ((d["corners_and_indirect_freekicks_order"] == 1) | (d["direct_freekicks_order"] == 1)).astype(float)
d["key"] = d["Season"] + ":" + d["Gameweek"].astype(int).astype(str) + ":" + d["Team"]
d["fold"] = d["Season"] + ":" + d["Gameweek"].astype(int).astype(str)
pw, pl = d["F1 Win"].fillna(0).clip(0, 1), d["F1 Opponent Win"].fillna(0).clip(0, 1)
d["pot"] = pw * model.BONUS_BY_RESULT["win"] + (1 - pw - pl).clip(0, 1) * model.BONUS_BY_RESULT["draw"] + pl * model.BONUS_BY_RESULT["lose"]
# live (deployed)
w = (d["F1 XP Pre"] - 2 * s).clip(lower=0) * d["Position"].map(config.BONUS_POSITION_WEIGHT).fillna(0)
gk = (config.BONUS_GK_PER_START * s).where(d["Position"] == "GK", 0.0)
d["live"] = model.bonus_points_odds(w, d["key"], d["F1 Win"], d["F1 Opponent Win"], reserve=gk) + gk

SETS = {
 "odds only":            ["eg", "ea", "cs"],
 "+ past base BPS":      ["eg", "ea", "cs", "tr_base_bps"],
 "+ past bonus":         ["eg", "ea", "cs", "tr_bonus"],
 "+ base BPS + pens/set pieces": ["eg", "ea", "cs", "tr_base_bps", "pen", "setp"],
 "+ threat/creativity":  ["eg", "ea", "cs", "tr_base_bps", "tr_threat", "tr_creativity"],
 "+ win prob":           ["eg", "ea", "cs", "tr_base_bps", "win"],
}
d["win"] = pw
def design(df, feats):
    X = np.column_stack([s.loc[df.index]] + [s.loc[df.index] * df[f] for f in feats])   # all per-start, x start prob
    return X
def fit_predict(feats, to_pot):
    out = pd.Series(np.nan, index=d.index)
    for f in d["fold"].unique():
        tr, te = d["fold"] != f, d["fold"] == f
        for p in ["GK", "DEF", "MID", "FWD"]:
            m_tr, m_te = tr & (d.Position == p), te & (d.Position == p)
            if not m_te.any(): continue
            beta, *_ = np.linalg.lstsq(design(d[m_tr], feats), d.loc[m_tr, "bonus"].values, rcond=None)
            out[m_te] = np.clip(design(d[m_te], feats) @ beta, 0, None)
    if to_pot:   # keep the odds-anchored team pot, share it by the prediction (pot x 0.79 coverage-free: rescale per team)
        sh = out / out.groupby(d["key"]).transform("sum")
        scale = (d.loc[d.fold.isin(d.fold.unique()), "bonus"].sum() / (d["pot"] * sh).sum())
        out = d["pot"] * sh * scale
    return out
def rmse(x, m=None):
    m = slice(None) if m is None else m
    return float(np.sqrt(((d.loc[m, x] - d.loc[m, "bonus"]) ** 2).mean()))
print(f"{len(d)} player-weeks, {d.fold.nunique()} gameweeks (2025-26: {d[d.Season=='2025-2026'].Gameweek.nunique()}, 2026-27: {d[d.Season=='2026-2027'].Gameweek.nunique()})")
print(f"actual bonus per player-week {d.bonus.mean():.3f}")
cols = ["live"]
for name, feats in SETS.items():
    d[name] = fit_predict(feats, False); cols.append(name)
d["odds only -> pot"] = fit_predict(SETS["odds only"], True); cols.append("odds only -> pot")
d["+ past base BPS -> pot"] = fit_predict(SETS["+ past base BPS"], True); cols.append("+ past base BPS -> pot")
rows = []
for c in cols:
    r = {"model": c, "RMSE all": rmse(c)}
    for se in ["2025-2026", "2026-2027"]:
        r[f"RMSE {se[:4]}"] = rmse(c, d.Season == se)
    for p in ["GK", "DEF", "MID", "FWD"]:
        r[f"{p} exp/act"] = f"{d.loc[d.Position==p, c].mean():.2f}/{d.loc[d.Position==p,'bonus'].mean():.2f}"
    rows.append(r)
pd.set_option("display.width", 250)
print(pd.DataFrame(rows).round(4).to_string(index=False))
# coefficients for the best feature set, full data
for p in ["MID", "FWD", "DEF"]:
    m = d.Position == p
    beta, *_ = np.linalg.lstsq(design(d[m], SETS["+ past base BPS"]), d.loc[m, "bonus"].values, rcond=None)
    print(p, "coefs [start, eg, ea, cs, base_bps]:", np.round(beta, 3))

