"""Three-season DefCon walk-forward harness (2026-12-13), step 1 of 2. Run: env/Scripts/python tools/dc_threeseason_build.py, then tools/dc_threeseason_eval.py.
2024-25 is rebuilt from per-match components (FPL definition, no scaling - matches FPL exactly in clean weeks) into FPL file format
so the LIVE ingest reads it as the prior for 2025-26. 2025-26 GW2-10 defender per-GW DefCon is corrected (dataset bug: recoveries
included; FPL's per_90 and points were always right). Outputs -> outputs/dc_threeseason/.
"""
import glob, os, re, shutil, sys, tempfile, pickle
import numpy as np, pandas as pd

ROOT = r"C:\Users\Tyrone\Documents\FPL"
os.chdir(ROOT); sys.path.insert(0, ROOT)
from fpl_pipeline import config, ingest, model, players, rating  # noqa

OUT = os.path.join(ROOT, "outputs", "dc_threeseason"); os.makedirs(OUT, exist_ok=True)
DATA = os.path.dirname(config.FPL_DATA_DIR.rstrip("\\/"))
PRM = pd.read_csv(os.path.join(config.INPUTS_DIR, "dc_params.csv")).set_index("position")
LIVE = dict(mins=config.DC_MINUTES_PER_START, curve=dict(config.DC_FAVOURITE_CURVE), neutral=config.DC_NEUTRALISE_FIXTURE_MIX)
MATCHES = rating.load_matches([rating.season_code(s) for s in ["2024-2025", "2025-2026", "2026-2027"]])
TMP = tempfile.mkdtemp(prefix="dc3_")
SEASONS = ["2024-2025", "2025-2026", "2026-2027"]
FIX_ON = os.environ.get("DC_FIX", "1") == "1"
OLD = os.path.join(DATA, "2024-2025")
EXT_PRIOR = config.EXTERNAL_DC_PRIOR


def _old_pms():
    """2024-25 per-match rows, PL only, with start flag, minutes and FPL-definition DefCon count."""
    pl = pd.read_csv(os.path.join(OLD, "players", "players.csv"))
    pos = dict(zip(pl.player_id, pl.position.map(config.POSITION_MAP)))
    fr = []
    for p in glob.glob(os.path.join(OLD, "playermatchstats", "GW*", "playermatchstats.csv")):
        gw = int(re.search(r"GW(\d+)", p).group(1))
        d = pd.read_csv(p)
        fr.append(d[d.match_id.astype(str).str.contains("-prem-")].assign(gw=gw))
    d = pd.concat(fr).drop_duplicates(["player_id", "match_id"])
    d = d[d.minutes_played > 0].copy()
    d["pos"] = d.player_id.map(pos)
    d["mins"] = d.minutes_played.clip(0, 90)
    d["start"] = (d.start_min.fillna(99) <= 0).astype(int)
    cbit = d[["clearances", "blocks", "interceptions", "tackles"]].fillna(0).sum(axis=1)
    # match-data CBIT runs ~12% under FPL's official count for DEFENDERS (2025-26 overlap: level 1.122,
    # hit rate .254 -> .329 vs FPL .339 after x1.12); MID matches FPL (level 1.001), left as is
    d["dc"] = np.where(d.pos == "DEF", cbit, cbit + d.recoveries.fillna(0))   # no scaling: matches FPL in clean weeks
    return d


OLD_PMS = _old_pms()
OLD_GW = (OLD_PMS.groupby(["player_id", "gw"]).agg(minutes=("mins", "sum"), starts=("start", "sum"),
                                                    defensive_contribution=("dc", "sum")).reset_index())


def make_2425(dst, upto=None):
    """FPL-format copy of 2024-25 (players/teams/playerstats/By Gameweek) that ingest reads unchanged."""
    if os.path.isdir(dst):
        shutil.rmtree(dst)
    os.makedirs(dst)
    shutil.copy(os.path.join(OLD, "players", "players.csv"), dst)
    _t = pd.read_csv(os.path.join(OLD, "teams", "teams.csv"))
    _t["name"] = _t["name"].replace({"Ipswich": "Ipswich Town"})       # match the odds / 2026-27 naming
    _t.to_csv(os.path.join(dst, "teams.csv"), index=False)
    g = OLD_GW if upto is None else OLD_GW[OLD_GW.gw < upto]
    tot = g.groupby("player_id").agg(gw=("gw", "max"), minutes=("minutes", "sum"), dc=("defensive_contribution", "sum")).reset_index()
    tot["defensive_contribution_per_90"] = (tot.dc / tot.minutes * 90).where(tot.minutes > 0).round(2)
    tot.rename(columns={"player_id": "id"})[["id", "gw", "minutes", "defensive_contribution_per_90"]].to_csv(
        os.path.join(dst, "playerstats.csv"), index=False)
    for gw, gg in g.groupby("gw"):
        d = os.path.join(dst, "By Gameweek", f"GW{gw}")
        os.makedirs(d, exist_ok=True)
        gg.rename(columns={"player_id": "id"})[["id", "gw", "minutes", "starts", "defensive_contribution"]].to_csv(
            os.path.join(d, "player_gameweek_stats.csv"), index=False)


_PL2526 = pd.read_csv(os.path.join(DATA, "2025-2026", "players.csv")).set_index("player_id")["position"].map(config.POSITION_MAP)
_FIX = []
for _p in glob.glob(os.path.join(DATA, "2025-2026", "By Gameweek", "GW*", "player_gameweek_stats.csv")):
    _g = pd.read_csv(_p, usecols=["id", "minutes", "tackles", "clearances_blocks_interceptions", "recoveries", "defensive_contribution"]).drop_duplicates("id")
    _g["gw"] = int(re.search(r"GW(\d+)", _p).group(1))
    _FIX.append(_g)
FIX2526 = pd.concat(_FIX)
FIX2526["pos"] = FIX2526.id.map(_PL2526)
FIX2526["dc_ok"] = np.where(FIX2526.pos == "DEF", FIX2526.tackles + FIX2526.clearances_blocks_interceptions,
                            FIX2526.defensive_contribution)
print("2025-26 DEF per-GW dc changed by fix:", int(((FIX2526.pos == "DEF") & (FIX2526.dc_ok != FIX2526.defensive_contribution)).sum()))


def _fix_ps_2526(ps):
    """Recompute 2025-26 cumulative defensive_contribution_per_90 from the corrected per-GW counts."""
    f = FIX2526.sort_values("gw").copy()
    f["cum_dc"] = f.groupby("id").dc_ok.cumsum()
    f["cum_min"] = f.groupby("id").minutes.cumsum()
    out = ps.merge(f[["id", "gw", "cum_dc", "cum_min"]], on=["id", "gw"], how="left")
    fixed = (out.cum_dc / out.cum_min * 90).where(out.cum_min > 0)
    out["defensive_contribution_per_90"] = fixed.round(2).fillna(out["defensive_contribution_per_90"])
    return out.drop(columns=["cum_dc", "cum_min"])


def copy_season(season, dst, upto=None):
    src = os.path.join(DATA, season)
    if os.path.isdir(dst):
        shutil.rmtree(dst)
    os.makedirs(dst)
    for f in ["players.csv", "teams.csv"]:
        shutil.copy(os.path.join(src, f), dst)
    ps = pd.read_csv(os.path.join(src, "playerstats.csv"), low_memory=False)
    if upto is not None:
        ps = ps[ps["gw"] < upto]
    if season == "2025-2026" and FIX_ON:
        ps = _fix_ps_2526(ps)
    ps.to_csv(os.path.join(dst, "playerstats.csv"), index=False)
    for p in glob.glob(os.path.join(src, "By Gameweek", "GW*", "player_gameweek_stats.csv")):
        gw = int(re.search(r"GW(\d+)", p).group(1))
        if upto is None or gw < upto:
            d = os.path.join(dst, "By Gameweek", f"GW{gw}")
            os.makedirs(d, exist_ok=True)
            shutil.copy(p, d)


def names_by_id(season):
    pl = pd.read_csv(os.path.join(DATA, season, "players", "players.csv") if season == "2024-2025" else os.path.join(DATA, season, "players.csv"))
    nm = ingest._apply_name_changes(pl["first_name"] + " " + pl["second_name"])
    return (dict(zip(pl["player_id"], nm)), dict(zip(pl["player_id"], pl["position"].map(config.POSITION_MAP))),
            dict(zip(pl["player_id"], pl["team_code"])))


# ---- per-match tables (all GWs, both seasons) ----
PMS, MT = [], []
for s in SEASONS:
    old = s == "2024-2025"
    tm = pd.read_csv(os.path.join(DATA, s, "teams", "teams.csv") if old else os.path.join(DATA, s, "teams.csv")).set_index("code")["name"].to_dict()
    tm = {k: ("Ipswich Town" if v == "Ipswich" else v) for k, v in tm.items()}
    gdirs = glob.glob(os.path.join(DATA, s, "matches", "GW*")) if old else glob.glob(os.path.join(DATA, s, "By Gameweek", "GW*"))
    for gdir in gdirs:
        gw = int(re.search(r"GW(\d+)", gdir).group(1))
        mp = os.path.join(gdir, "matches.csv")
        pp = os.path.join(DATA, s, "playermatchstats", f"GW{gw}", "playermatchstats.csv") if old else os.path.join(gdir, "playermatchstats.csv")
        if not (os.path.exists(mp) and os.path.exists(pp)):
            continue
        m = pd.read_csv(mp)
        m = m[m["match_id"].astype(str).str.contains("-prem-") & (m["finished"].astype(str).str.lower() == "true")]
        if m.empty:
            continue
        m = m.assign(season=s, gw=gw, home=m["home_team"].map(tm), away=m["away_team"].map(tm),
                     home_code=m["home_team"], away_code=m["away_team"],
                     date=pd.to_datetime(m["kickoff_time"], utc=True, format="mixed").dt.tz_localize(None))
        MT.append(m[["season", "gw", "match_id", "date", "home", "away", "home_code", "away_code", "home_possession", "away_possession"]])
        p = pd.read_csv(pp, usecols=["player_id", "match_id", "minutes_played", "start_min", "finish_min", "tackles", "interceptions", "blocks", "clearances", "recoveries"])
        PMS.append(p[p["match_id"].isin(m["match_id"])].assign(season=s, gw=gw))
MT = pd.concat(MT).drop_duplicates("match_id")
PMS = pd.concat(PMS).drop_duplicates(["player_id", "match_id", "season"])
# player -> team/pos per season
info = {}
for s in SEASONS:
    i2n, i2p, i2t = names_by_id(s)
    info[s] = (i2n, i2p, i2t)
PMS["name"] = [info[s][0].get(i) for s, i in zip(PMS.season, PMS.player_id)]
PMS["pos"] = [info[s][1].get(i) for s, i in zip(PMS.season, PMS.player_id)]
PMS["team_code"] = [info[s][2].get(i) for s, i in zip(PMS.season, PMS.player_id)]
PMS = PMS.merge(MT, on=["season", "gw", "match_id"], how="left")
PMS["is_home"] = PMS.team_code == PMS.home_code
PMS["is_away"] = PMS.team_code == PMS.away_code
PMS = PMS[PMS.is_home | PMS.is_away].copy()
PMS["team"] = np.where(PMS.is_home, PMS.home, PMS.away)
PMS["opp"] = np.where(PMS.is_home, PMS.away, PMS.home)
PMS["own_poss"] = np.where(PMS.is_home, PMS.home_possession, PMS.away_possession)
# FPL per-GW stats are the truth for starts/minutes/DefCon; per-match file only for match identity
G = [OLD_GW.assign(season="2024-2025").rename(columns={"minutes": "fpl_minutes"})]
for s_ in SEASONS[1:]:
    if s_ == "2025-2026" and FIX_ON:
        G.append(FIX2526[["id", "gw", "minutes", "dc_ok"]].rename(columns={"id": "player_id", "minutes": "fpl_minutes", "dc_ok": "defensive_contribution"})
                 .merge(pd.concat([pd.read_csv(p, usecols=["id", "starts"]).assign(gw=int(re.search(r"GW(\d+)", p).group(1)))
                                   for p in glob.glob(os.path.join(DATA, s_, "By Gameweek", "GW*", "player_gameweek_stats.csv"))])
                        .drop_duplicates(["id", "gw"]).rename(columns={"id": "player_id"}), on=["player_id", "gw"]).assign(season=s_))
        continue
    for p in glob.glob(os.path.join(DATA, s_, "By Gameweek", "GW*", "player_gameweek_stats.csv")):
        gw_ = int(re.search(r"GW(\d+)", p).group(1))
        g = pd.read_csv(p, usecols=["id", "starts", "minutes", "defensive_contribution"]).drop_duplicates("id")
        G.append(g.assign(season=s_, gw=gw_).rename(columns={"id": "player_id", "minutes": "fpl_minutes"}))
G = pd.concat(G)
PMS["n_m"] = PMS.groupby(["season", "gw", "player_id"])["match_id"].transform("size")
PMS = PMS.merge(G, on=["season", "gw", "player_id"], how="left")
_h = (PMS.minutes_played >= 89) | ((PMS.finish_min == 0) & (PMS.minutes_played > 0))
_h = np.where(PMS.season == "2025-2026", _h, (PMS.start_min.fillna(99) <= 0) & (PMS.minutes_played > 0))   # 2024-25 start_min is good
single = PMS.n_m == 1
PMS["starter"] = np.where(single, PMS.starts.fillna(0) >= 1, _h)
PMS["mins"] = np.where(single, PMS.fpl_minutes, PMS.minutes_played).clip(0, 90)
PMS["dc_fpl"] = np.where(single, PMS.defensive_contribution, np.nan)
comp = PMS[["tackles", "interceptions", "blocks", "clearances"]].fillna(0).sum(axis=1)
PMS["dc_proxy"] = comp + np.where(PMS.pos == "MID", PMS.recoveries.fillna(0), 0)
_c = PMS[PMS.starter].groupby(["season", "match_id", "team"]).size()
print("starters per team-match:", _c.groupby(level=0).agg(["mean", "min", "max"]).to_string())
print("per-match player rows:", len(PMS), "starters:", int(PMS.starter.sum()))
_v = PMS[single & PMS.starter & PMS.pos.isin(["DEF", "MID"])]
print("proxy vs FPL DefCon corr:", _v.groupby(["season", "pos"]).apply(lambda d: round(d.dc_proxy.corr(d.dc_fpl), 3)).to_string())

# closing-odds win prob per (season, home, away)
W = MATCHES[["season", "HomeTeam", "AwayTeam", "p_home", "p_away", "date"]].rename(columns={"HomeTeam": "home", "AwayTeam": "away"})
PMS = PMS.merge(W[["season", "home", "away", "p_home", "p_away"]], on=["season", "home", "away"], how="left")
PMS["win"] = np.where(PMS.is_home, PMS.p_home, PMS.p_away)
print("starter rows with no closing odds:", PMS[PMS.starter & PMS.win.isna()].groupby("season").size().to_dict())

# ---- targets ----
targets = ([("2024-2025", g) for g in range(2, 39)] + [("2025-2026", g) for g in range(2, 39)]
           + [("2026-2027", g) for g in range(2, 16)])
copy_season("2025-2026", os.path.join(TMP, "withprior", "2025-2026"))     # full prior for 2026-27 targets
make_2425(os.path.join(TMP, "p2425", "2024-2025"))                        # full prior for 2025-26 targets
rows = []
for season, gw in targets:
    act = PMS[(PMS.season == season) & (PMS.gw == gw) & PMS.starter & PMS.pos.isin(["DEF", "MID"]) & PMS.dc_fpl.notna()].copy()
    if act.empty or act.win.isna().all():
        continue
    if season == "2024-2025":
        dst = os.path.join(TMP, "solo", season)
        make_2425(dst, upto=gw)
    else:
        dst = os.path.join(TMP, "withprior" if season == "2026-2027" else "p2425", season)
        copy_season(season, dst, upto=gw)
    config.SEASON, config.FPL_DATA_DIR = season, dst
    config.EXTERNAL_DC_PRIOR = EXT_PRIOR if season == "2026-2027" else os.path.join(TMP, "none.csv")   # no future leak
    cut = act.date.min().normalize()
    ingest._load_favourite_mix = (lambda seasons, _c=cut: ingest.favourite_mix(MATCHES[MATCHES["date"] < _c]))
    config.DC_MINUTES_PER_START, config.DC_FAVOURITE_CURVE, config.DC_NEUTRALISE_FIXTURE_MIX = LIVE["mins"], LIVE["curve"], LIVE["neutral"]
    dc = ingest.load_defensive_contributions()
    for pos in ["DEF", "MID"]:
        tab = players._dc_table(dc[pos], PRM.loc[pos], improved=True).drop_duplicates("name").set_index("name")
        a = act[act.pos == pos].copy()
        a["rate"] = a["name"].map(tab["rate_eff"])
        a["p90"] = a["name"].map(tab["p90"]) if "p90" in tab else np.nan
        a["nineties"] = a["name"].map(tab["nineties"])
        rows.append(a)
    print(season, gw, len(act), flush=True)
shutil.rmtree(TMP, ignore_errors=True)
R = pd.concat(rows, ignore_index=True)
R.to_csv(os.path.join(OUT, f"dc4_rows{os.environ.get('DC_TAG', '')}.csv"), index=False)
PMS.to_pickle(os.path.join(OUT, f"dc4_pms{os.environ.get('DC_TAG', '')}.pkl"))
print("rows", len(R), "missing rate", int(R.rate.isna().sum()), "missing p90", int(R.p90.isna().sum()))
