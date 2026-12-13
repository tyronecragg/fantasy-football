"""Load every raw data source into DataFrames.

Ports the roster/DC logic of extract_fpl_data.py and extract_defensive_contributions.py
so the workbook's FPL Players / Defensive Contribution sheets are no longer needed.
"""
import os

import pandas as pd

from . import config
from .io_utils import read_csv_tolerant
from .names import apply_player_names as _apply_name_changes, apply_team_names as _apply_team_names


def load_fpl_players():
    """Roster: name, position, team, cost — identical logic to extract_fpl_data.py."""
    players = pd.read_csv(os.path.join(config.FPL_DATA_DIR, "players.csv"))
    player_stats = pd.read_csv(os.path.join(config.FPL_DATA_DIR, "playerstats.csv"))
    teams = pd.read_csv(os.path.join(config.FPL_DATA_DIR, "teams.csv"))

    team_map = teams.set_index("code")["name"].to_dict()
    players["team"] = players["team_code"].map(team_map)
    players["position"] = players["position"].map(config.POSITION_MAP)

    player_stats = player_stats.sort_values("gw").drop_duplicates(subset="id", keep="last")
    df = players.merge(player_stats[["id", "now_cost"]], left_on="player_id", right_on="id", how="left")

    df["name"] = _apply_name_changes(df["first_name"] + " " + df["second_name"])
    df = df.rename(columns={"now_cost": "cost"})
    df["position"] = df["position"].astype(pd.CategoricalDtype(categories=config.POSITION_ORDER, ordered=True))

    # Manual roster overrides: completed transfers the FPL-Core-Insights mirror hasn't registered
    # yet. That dataset lags deadline-day/late-window moves, so it is NOT ground truth for club
    # membership near a deadline. This reflects known moves (user- or multi-source-confirmed) until
    # the mirror catches up; delete a row once the source data updates. Columns: name[,team][,position][,cost].
    ov_path = os.path.join(config.INPUTS_DIR, "roster_overrides.csv")
    if os.path.exists(ov_path):
        ov = pd.read_csv(ov_path)
        for col in ("team", "position", "cost"):
            if col in ov.columns:
                m = dict(zip(ov["name"], ov[col]))
                df[col] = df.apply(lambda r, m=m, col=col: m.get(r["name"]) if pd.notna(m.get(r["name"])) else r[col], axis=1)

    return (
        df[["player_id", "name", "position", "team", "cost"]]
        .sort_values(["team", "position", "name", "cost"], ascending=[True, True, True, False])
        .reset_index(drop=True)
    )


def _prior_season(season):
    a, b = season.split("-")
    return f"{int(a) - 1}-{int(b) - 1}"


def _start_minutes(data_dir):
    """Per player id: starts and the minutes played IN those starts, from the per-gameweek dumps
    (By Gameweek/GW*/player_gameweek_stats.csv, `starts` == 1; PL-only files). Empty frame when the
    dumps are absent (tests, parity fixtures) - callers then fall back to the position average."""
    import glob as _glob
    paths = _glob.glob(os.path.join(data_dir, "By Gameweek", "GW*", "player_gameweek_stats.csv"))
    frames = []
    for p in paths:
        try:
            g = pd.read_csv(p, usecols=["id", "gw", "minutes", "starts"])
        except (ValueError, pd.errors.EmptyDataError):
            continue
        if len(g):
            frames.append(g)
    if not frames:
        return pd.DataFrame(columns=["id", "starts", "start_minutes", "full_starts"])
    g = pd.concat(frames).drop_duplicates(subset=["id", "gw"])
    g = g[g["starts"] == 1].copy()
    g["full"] = (g["minutes"] >= 90).astype(float)
    return g.groupby("id").agg(starts=("minutes", "size"), start_minutes=("minutes", "sum"),
                               full_starts=("full", "sum")).reset_index()


def _dc_source(data_dir):
    players = pd.read_csv(os.path.join(data_dir, "players.csv"))
    player_stats = pd.read_csv(os.path.join(data_dir, "playerstats.csv"))
    player_stats = player_stats.sort_values("gw").drop_duplicates(subset="id", keep="last")
    df = players.merge(player_stats[["id", "minutes", "defensive_contribution_per_90"]],
                       left_on="player_id", right_on="id", how="left")
    df = df.merge(_start_minutes(data_dir), on="id", how="left")
    df["starts"] = df["starts"].fillna(0.0).astype(float)
    df["start_minutes"] = df["start_minutes"].fillna(0.0).astype(float)
    df["full_starts"] = df["full_starts"].fillna(0.0).astype(float)
    df["name"] = _apply_name_changes(df["first_name"] + " " + df["second_name"])
    df["nineties"] = (df["minutes"] / 90).round(2)
    df["position"] = df["position"].map(config.POSITION_MAP)
    teams = pd.read_csv(os.path.join(data_dir, "teams.csv")).set_index("code")["name"]
    df["team"] = _apply_team_names(df["team_code"].map(teams))     # normalised, to detect club changes
    return df.rename(columns={"defensive_contribution_per_90": "dc90"})


def _merge_external_prior(prior):
    """Add face-value DefCon priors (Championship / foreign leagues, from tools/build_dc_prior.py)
    for players the FPL PL prior has no row for. FPL history always wins on overlap; the external
    rows only FILL GAPS. Columns aligned to the FPL prior: name-indexed dc90, minutes, team. Same-club
    promoted players carry their own club as the team, so the mover discount does NOT fire (face value)."""
    path = config.EXTERNAL_DC_PRIOR
    if not os.path.exists(path):
        return prior
    ext = pd.read_csv(path).dropna(subset=["dc90"])
    # same name fixes as the roster (name_mappings, then the card mappings that carry the external-league
    # spellings, then accent-folding): 'Kaine Andrews' was silently missing 'Kai Andrews' (2026-12-13)
    from .names import apply_card_names, resolve_to_roster
    ext["name"] = apply_card_names(_apply_name_changes(ext["name"]))
    try:
        ext["name"] = resolve_to_roster(ext["name"], list(load_fpl_players()["name"]))
    except Exception:
        pass
    ext = ext.drop_duplicates(subset="name").set_index("name")
    new = ext[~ext.index.isin(prior.index)][["minutes", "team", "dc90"]]
    keep = [c for c in ["minutes", "team", "dc90", "starts", "start_minutes", "full_starts"] if c in prior.columns]
    return pd.concat([prior[keep], new]) if len(new) else prior


def favourite_mix(matches, curve=None):
    """{(season, team, position): the team's AVERAGE DC favourite multiplier over its played matches}.
    `matches`: the rating module's match frame (season, HomeTeam, AwayTeam, p_home, p_away)."""
    from . import model
    curve = (getattr(config, "DC_FAVOURITE_CURVE", None) or {}) if curve is None else curve
    if not curve or matches is None or not len(matches):
        return {}
    long = pd.concat([
        pd.DataFrame({"season": matches["season"], "team": matches["HomeTeam"], "w": matches["p_home"]}),
        pd.DataFrame({"season": matches["season"], "team": matches["AwayTeam"], "w": matches["p_away"]}),
    ], ignore_index=True)
    out = {}
    for pos in curve:
        mult = model.dc_favourite_multiplier(long["w"], pd.Series(pos, index=long.index), curve=curve)
        for (s, t), v in mult.groupby([long["season"], long["team"]]).mean().items():
            out[(s, t, pos)] = float(v)
    return out


def _load_favourite_mix(seasons):
    """favourite_mix from football-data closing odds for `seasons`; {} (no neutralisation) when the
    curve is off, the switch is off, or the match data cannot be loaded."""
    if not getattr(config, "DC_NEUTRALISE_FIXTURE_MIX", False) or not (getattr(config, "DC_FAVOURITE_CURVE", None) or {}):
        return {}
    try:
        from . import rating
        return favourite_mix(rating.load_matches([rating.season_code(s) for s in seasons]))
    except Exception as exc:                                   # offline / no cache: price as before
        print(f"  DefCon fixture-mix neutralisation skipped: {exc}")
        return {}


def load_defensive_contributions():
    """Per-position DC stats: name, 90s, dc_per_90.

    Current and prior-season DC-per-90 are blended, weighted by minutes played, with
    the prior season's weight capped at config.DC_PRIOR_CAP_MINUTES: pure prior at the
    season start (current minutes ~0), fading as the current season accumulates. Current
    minutes are weighted config.DC_CURRENT_SEASON_WEIGHT times prior ones so recent form
    counts for more. Name-keyed, so club changes carry a player's DC identity.

    TWO denominators, deliberately: the recency weight tilts the RATE (dc90) but NOT the
    EVIDENCE count. `nineties` is TRUE minutes / 90 (current + capped prior, undoubled) and
    drives the >=4-nineties reliability gate and the shrinkage in players._dc_table - a
    recency preference is not extra evidence, so one recent match stays one match of trust.
    Players with no data in either season still land on the position average."""
    df = _dc_source(config.FPL_DATA_DIR)
    prior_season = _prior_season(config.SEASON)
    mix = _load_favourite_mix([prior_season, config.SEASON])
    # neutral-fixture rate: this season's dc90 / the team's average favourite multiplier this season
    cur_mix = pd.Series([mix.get((config.SEASON, t, p), 1.0) for t, p in zip(df["team"], df["position"])], index=df.index)
    df["dc90"] = df["dc90"] / cur_mix

    w = config.DC_CURRENT_SEASON_WEIGHT
    m_cur = df["minutes"].fillna(0.0).where(df["dc90"].notna(), 0.0)
    num = w * m_cur * df["dc90"].fillna(0.0)

    prior_dir = os.path.join(os.path.dirname(config.FPL_DATA_DIR), _prior_season(config.SEASON))
    if os.path.isdir(prior_dir):
        prior = (_dc_source(prior_dir).dropna(subset=["dc90"])
                 .drop_duplicates(subset="name").set_index("name"))
        prior = _merge_external_prior(prior)
        # neutralise the prior season's rate by the PRIOR club's fixture mix (position from this season)
        pri_team = df["name"].map(prior["team"])
        pri_mix = pd.Series([mix.get((prior_season, t, p), 1.0) for t, p in zip(pri_team, df["position"])], index=df.index)
        m_pri = (df["name"].map(prior["minutes"]).fillna(0.0)
                 .clip(upper=config.DC_PRIOR_CAP_MINUTES))
        # MOVERS: a player at a different club than last season has a stale role, so his prior counts
        # only DC_MOVER_PRIOR_WEIGHT in the RATE blend (not the evidence). Requires both teams known.
        prior_team = df["name"].map(prior["team"])
        mover = df["team"].notna() & prior_team.notna() & (df["team"] != prior_team)
        prior_rate = m_pri * mover.map({True: config.DC_MOVER_PRIOR_WEIGHT, False: 1.0}).astype(float)
        num = num + prior_rate * (df["name"].map(prior["dc90"]) / pri_mix).fillna(0.0)
        rate_denom = w * m_cur + prior_rate   # recency- and mover-tilted, for the dc90 weighted average
        evidence = m_cur + m_pri              # true minutes (mover discount does NOT touch evidence)
        # minutes per start: prior starts capped at DC_MINUTES_PRIOR_CAP_STARTS (their minutes scaled
        # with them) and discounted for movers exactly like the rate
        zero = pd.Series(0.0, index=df.index)
        ps = df["name"].map(prior["starts"]).fillna(0.0) if "starts" in prior.columns else zero
        pm = df["name"].map(prior["start_minutes"]).fillna(0.0) if "start_minutes" in prior.columns else zero
        cap = ps.clip(upper=config.DC_MINUTES_PRIOR_CAP_STARTS)
        pm = (pm * cap / ps).where(ps > 0, 0.0)
        disc = mover.map({True: config.DC_MOVER_PRIOR_WEIGHT, False: 1.0}).astype(float)
        s_pri, sm_pri = cap * disc, pm * disc
        pf = df["name"].map(prior["full_starts"]).fillna(0.0) if "full_starts" in prior.columns else zero
        f_pri = (pf * cap / ps).where(ps > 0, 0.0) * disc
    else:
        rate_denom = w * m_cur
        evidence = m_cur
        s_pri = sm_pri = f_pri = pd.Series(0.0, index=df.index)

    df["dc90"] = (num / rate_denom).where(rate_denom > 0)
    df["nineties"] = (evidence / 90).round(2)
    # expected minutes per start: this season's starts at the recency weight, prior starts as above,
    # shrunk toward the position average with k pseudo-starts (config.DC_MINUTES_PER_START)
    k = float(config.DC_MINUTES_SHRINK_STARTS)
    avg = df["position"].map(config.DC_MINUTES_POSITION_AVG).astype(float)
    df["mps"] = ((w * df["start_minutes"] + sm_pri + k * avg) / (w * df["starts"] + s_pri + k)).round(1)
    # share of starts that go the full 90, same evidence rules (config.DC_FULL90_POSITION_AVG)
    avg90 = df["position"].map(config.DC_FULL90_POSITION_AVG).astype(float)
    df["p90"] = ((w * df["full_starts"] + f_pri + k * avg90) / (w * df["starts"] + s_pri + k)).round(3)

    out = {}
    for pos in ("DEF", "MID", "FWD"):      # FWD: same 12 threshold as MID (improved mode only)
        out[pos] = (
            df[df["position"] == pos][["name", "nineties", "dc90", "mps", "p90"]]
            .sort_values("name")
            .reset_index(drop=True)
        )
    out["opp_index"] = load_dc_opponent_index(config.FPL_DATA_DIR)
    return out


def load_dc_opponent_index(data_dir):
    """{position: Series(team -> index)}: how much DefCon players of that position produce AGAINST each
    team this season, relative to the league (1.10 = 10% more than average), shrunk toward 1.0 with
    config.DC_OPPONENT_SHRINK_MATCHES pseudo-matches. Per-match components (FPL definition: DEF = CBIT,
    MID = CBIT + recoveries), every player with minutes. {} when the per-match files are missing."""
    import glob, re
    k = float(getattr(config, "DC_OPPONENT_SHRINK_MATCHES", 6))
    try:
        pl = pd.read_csv(os.path.join(data_dir, "players.csv"))
        teams = pd.read_csv(os.path.join(data_dir, "teams.csv")).set_index("code")["name"]
        rows = []
        for gdir in glob.glob(os.path.join(data_dir, "By Gameweek", "GW*")):
            mp, pp = os.path.join(gdir, "matches.csv"), os.path.join(gdir, "playermatchstats.csv")
            if not (os.path.exists(mp) and os.path.exists(pp)):
                continue
            mt = pd.read_csv(mp)
            mt = mt[mt["match_id"].astype(str).str.contains("-prem-")
                    & (mt["finished"].astype(str).str.lower() == "true")]
            if mt.empty:
                continue
            p = pd.read_csv(pp, usecols=["player_id", "match_id", "minutes_played", "tackles", "interceptions",
                                         "blocks", "clearances", "recoveries"])
            rows.append(p.merge(mt[["match_id", "home_team", "away_team"]], on="match_id"))
    except (OSError, ValueError, KeyError) as exc:
        print(f"  DefCon opponent index skipped: {exc}")
        return {}
    if not rows:
        return {}
    d = pd.concat(rows).drop_duplicates(["player_id", "match_id"])
    d = d[d["minutes_played"] > 0].merge(pl[["player_id", "team_code", "position"]], on="player_id", how="left")
    d["pos"] = d["position"].map(config.POSITION_MAP)
    home, away = d["team_code"] == d["home_team"], d["team_code"] == d["away_team"]
    d = d[home | away].copy()                                   # drops rows a mid-season mover can't place
    d["opp"] = _apply_team_names(d["away_team"].where(home[home | away], d["home_team"]).astype(int).map(teams))
    comp = d[["tackles", "interceptions", "blocks", "clearances"]].fillna(0).sum(axis=1)
    d["dc"] = comp + d["recoveries"].fillna(0).where(d["pos"] != "DEF", 0)
    d["m"] = d["minutes_played"].clip(0, 90)
    out = {}
    for pos in ("DEF", "MID"):
        x = d[d["pos"] == pos]
        if x.empty or x["m"].sum() <= 0:
            continue
        lg = x["dc"].sum() / x["m"].sum() * 90
        vs = x.groupby("opp").agg(dc=("dc", "sum"), m=("m", "sum"), n=("match_id", "nunique"))
        idx = (vs["dc"] / vs["m"] * 90) / lg
        out[pos] = ((vs["n"] * idx + k) / (vs["n"] + k)).rename("index")
    return out


SPORTSBET_FILES = {
    "wdw": "sportsbet_win_draw_win_odds.csv",
    "score1": "sportsbet_goalscorer_odds.csv",
    "score2": "sportsbet_two_goals_odds.csv",
    "assist": "sportsbet_assist_odds.csv",
    "assist2": "sportsbet_two_assists_odds.csv",
    "yellow": "sportsbet_booking_odds.csv",
    "clean_sheet": "sportsbet_clean_sheet_odds.csv",
    "team_goals": "sportsbet_team_goals_odds.csv",
    "gk_saves": "sportsbet_goalkeeper_saves_odds.csv",
    "f2_clean_sheet": "sportsbet_clean_sheet_odds_f2.csv",
    "f2_team_goals": "sportsbet_team_goals_odds_f2.csv",
    "f3_wdw": "sportsbet_win_draw_win_odds_f3.csv",
    "f3_clean_sheet": "sportsbet_clean_sheet_odds_f3.csv",
    "f3_team_goals": "sportsbet_team_goals_odds_f3.csv",
}
# F3 files are optional: absent (older checkouts, tests) -> empty frame -> F3 stays model-projected
OPTIONAL_SPORTSBET = {"f3_wdw", "f3_clean_sheet", "f3_team_goals"}


def load_sportsbet(base_dir=None):
    base_dir = base_dir or config.SPORTSBET_DIR
    out = {}
    for key, fname in SPORTSBET_FILES.items():
        path = os.path.join(base_dir, fname)
        if key in OPTIONAL_SPORTSBET and not os.path.exists(path):
            out[key] = pd.DataFrame()
        else:
            out[key] = read_csv_tolerant(path)
    return out


# Optional inputs: absent file -> empty frame with these columns (no error)
OPTIONAL_INPUT_FILES = {
    "season_odds_corrections": ("season_odds_corrections.csv",
                                ["market", "Team", "corrected_odds", "reason"]),
}

INPUT_FILES = {
    "title_odds": "title_odds.csv",
    "relegation_odds": "relegation_odds.csv",
    "top6_odds": "top6_odds.csv",
    "fixtures": "fixtures.csv",
    "starting_lineups": "starting_lineups.csv",
    "gw_teams": "gw_teams.csv",
    "fallback_factors": "fallback_factors.csv",
    "f2_yellow": "f2_yellow_card.csv",
    "dc_params": "dc_params.csv",
}


def load_inputs(base_dir=None):
    base_dir = base_dir or config.INPUTS_DIR
    out = {key: read_csv_tolerant(os.path.join(base_dir, fname))
           for key, fname in INPUT_FILES.items()}
    for key, (fname, columns) in OPTIONAL_INPUT_FILES.items():
        path = os.path.join(base_dir, fname)
        out[key] = read_csv_tolerant(path) if os.path.exists(path) else pd.DataFrame(columns=columns)
    return out
