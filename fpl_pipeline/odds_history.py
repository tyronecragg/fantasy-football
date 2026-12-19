"""inputs/odds_history.csv - every archived bookmaker chance in its three versions, all markets, all seasons:

    raw_odds          the bookmaker's decimal price (inputs/raw_odds/; raw_source = scraped, or how it was rebuilt)
    saved_chance      the chance the pipeline used that week, exactly as archived (historical_player_data.csv)
    corrected_chance  that price under TODAY'S margin and curve - comparable across every week
    points_multiplier what today's points formula then applies on top (bookings YELLOW_CALIBRATION, midfielder
                      goals MID_GOAL_TRIM; 1 elsewhere). chance x multiplier is what reaches expected points.

Player markets have one row per player, team markets one per team (player columns blank). raw_under holds the
other side of an over/under; raw_draw and raw_opponent the rest of a match-result price. A chance with no
bookmaker price behind it (fallback fills, the 2026-27 save and 2+ estimates) keeps its row with raw_odds
blank and raw_source "no price", and corrected_chance blank.

Derived only: raw files and the player history are never edited. Rebuilt at the end of each archiving --gw run,
and by tools/build_odds_history.py after an odds curve changes or raw prices are backfilled.
"""
import glob
import os

import numpy as np
import pandas as pd

from . import config, history, markets, model, names

OUT = os.path.join(config.INPUTS_DIR, "odds_history.csv")
PLAYER = {"Score 1+": ("goalscorer_odds.csv", "F1 Score 1+"), "Score 2+": ("two_goals_odds.csv", "F1 Score 2+"),
          "Assist": ("assist_odds.csv", "F1 Assist"), "Yellow Card": ("booking_odds.csv", "F1 Yellow Card")}
COLS = ["Season", "Gameweek", "market", "player_id", "Player Name", "Position", "Team", "Opponent", "raw_odds",
        "raw_under", "raw_draw", "raw_opponent", "raw_source", "saved_chance", "corrected_chance", "points_multiplier"]
NO_PRICE = "no price"


def _num(s):
    return pd.to_numeric(s, errors="coerce")


def correct(odds, market):
    """Today's conversion of a player price."""
    if market == "Yellow Card":
        return markets.implied(odds, config.MARGIN_CARD)
    knots = config.LONGSHOT_CALIBRATION_ASSIST if market == "Assist" else config.LONGSHOT_CALIBRATION
    return markets.longshot_calibrate(markets.implied(odds, config.MARGIN_PLAYER), knots=knots)


def player_rows(wk, raw, market):
    """wk = one archived week of the player history; raw = that week's price file (None if there is none)."""
    out = wk[["Season", "Gameweek", "player_id", "Player Name", "Position", "Team"]].assign(
        market=market, Opponent=wk["F1 Opponent"], saved_chance=_num(wk[PLAYER[market][1]]))
    if raw is None:
        out["raw_odds"], out["raw_source"] = np.nan, np.nan
    else:
        card = market == "Yellow Card"
        who, odds = (raw.iloc[:, 2], raw.iloc[:, 3]) if card else (raw.iloc[:, 0], raw.iloc[:, 2])
        if "note" not in raw:                # a rebuilt file already carries the archive's own names
            who = names.resolve_to_roster((names.apply_card_names if card else names.apply_player_names)(who),
                                          wk["Player Name"])
        price = pd.DataFrame({"Player Name": who.values, "raw_odds": _num(odds).values,
                              "raw_source": raw["note"].values if "note" in raw else "scraped"})
        # first row per player, as the pipeline's own lookup takes it
        out = out.merge(price.dropna(subset=["raw_odds"]).drop_duplicates("Player Name"), on="Player Name", how="left")
    out["corrected_chance"] = correct(out["raw_odds"], market)
    out["points_multiplier"] = config.YELLOW_CALIBRATION if market == "Yellow Card" else 1.0
    return out[(out["saved_chance"] > 0) | out["raw_odds"].notna()]


def team_rows(wk, files):
    """Match result, clean sheet, concede 2+/4+ and keeper saves: one row per team and market."""
    cols = ["F1 Win", "F1 Clean Sheet", "F1 Concede 2+ Goals", "F1 Concede 4+ Goals", "F1 3+ Saves", "F1 6+ Saves"]
    t = wk[cols].apply(_num).groupby(wk["Team"]).first()
    opp = wk.groupby("Team")["F1 Opponent"].first()
    blank = pd.Series(np.nan, index=t.index)

    def source(df, key):
        return pd.Series(df["note"].values if "note" in df else "scraped", index=df[key].values)

    def rows(market, col, odds=blank, source=None, corrected=blank, under=blank, draw=blank, other=blank):
        d = pd.DataFrame({"raw_odds": odds, "raw_under": under, "raw_draw": draw, "raw_opponent": other,
                          "saved_chance": t[col], "corrected_chance": corrected}, index=t.index)
        d["raw_source"] = source.reindex(t.index) if source is not None else np.nan
        return d.assign(market=market, Team=t.index, Opponent=opp)

    out = []
    w = files.get("win_draw_win_odds.csv")
    if w is None:
        out.append(rows("Win", "F1 Win"))
    else:
        w = w.drop_duplicates("home_team")
        pairs = list(zip(w["home_team"], w["away_team"]))
        w = w[[opp.get(h) in (a, None) or pd.isna(opp.get(h)) for h, a in pairs]]      # F1 block only (files hold F2 too)
        home = w.assign(team=w["home_team"], opp=w["away_team"], own=w["home_win_odds"], other=w["away_win_odds"])
        away = w.assign(team=w["away_team"], opp=w["home_team"], own=w["away_win_odds"], other=w["home_win_odds"])
        b = pd.concat([home, away]).drop_duplicates("team").set_index("team").reindex(t.index)
        opp = opp.where(opp.notna(), b["opp"])
        own, other, draw = _num(b["own"]), _num(b["other"]), _num(b["draw_odds"])
        three_way = (1 / own) / (1 / own + 1 / draw + 1 / other)
        out.append(rows("Win", "F1 Win", own, source(b.reset_index(), "Team"),
                        three_way.where(draw.notna(), markets.implied(own, config.MARGIN_WDW)), draw=draw, other=other))
    c = files.get("clean_sheet_odds.csv")
    if c is None:
        out.append(rows("Clean Sheet", "F1 Clean Sheet"))
    else:
        c = c.drop_duplicates("team_name")
        odds = pd.Series(_num(c.iloc[:, 3]).values, index=c["team_name"].values).reindex(t.index)
        out.append(rows("Clean Sheet", "F1 Clean Sheet", odds, source(c, "team_name"),
                        markets.implied(odds, config.MARGIN_PLAYER)))
    g = files.get("team_goals_odds.csv")
    for line, market in (("1.5", "Concede 2+"), ("3.5", "Concede 4+")):
        col = f"F1 {market} Goals"
        if g is None:
            out.append(rows(market, col))
            continue
        d = g.drop_duplicates("Opponent").set_index("Opponent")          # the row team's goals = what Opponent concedes
        over, under = (_num(d[f"Team_{x}_{line}"]).reindex(t.index) for x in ("Over", "Under"))
        both = over.notna() & under.notna()
        out.append(rows(market, col, over.where(both), source(d.reset_index(), "Opponent"),
                        markets.two_sided(over, under), under=under.where(both)))
    s = files.get("goalkeeper_saves_odds.csv")
    for line in ("3+ Saves", "6+ Saves"):
        if s is None:
            out.append(rows(line, f"F1 {line}"))
            continue
        d = s.drop_duplicates("Team").set_index("Team")
        odds = _num(d[line]).reindex(t.index)
        out.append(rows(line, f"F1 {line}", odds, source(d.reset_index(), "Team"),
                        markets.implied(odds, config.MARGIN_PLAYER)))
    out = pd.concat(out, ignore_index=True)
    out = out.assign(Season=wk["Season"].iloc[0], Gameweek=wk["Gameweek"].iloc[0], points_multiplier=1.0)
    return out[(out["saved_chance"] > 0) | out["raw_odds"].notna()]


def build(raw_dir=None, history_csv=None):
    raw_dir = raw_dir or history.RAW_ODDS_DIR
    h = pd.read_csv(history_csv or history.PLAYER_HISTORY_CSV, low_memory=False)
    h = h.assign(Gameweek=_num(h["Gameweek"])).drop_duplicates(["Season", "Gameweek", "player_id"])
    parts = []
    for (season, gw), wk in h.groupby(["Season", "Gameweek"]):
        folder = os.path.join(raw_dir, season, f"GW{int(gw):02d}")
        files = {os.path.basename(f): pd.read_csv(f) for f in glob.glob(os.path.join(folder, "*.csv"))}
        week = pd.concat([player_rows(wk, files.get(f), m) for m, (f, _) in PLAYER.items()], ignore_index=True)
        chance = week[week["market"] == "Score 1+"].set_index("player_id")["corrected_chance"]
        goals = week["market"].isin(["Score 1+", "Score 2+"])
        trim = model.mid_goal_trim(week["Position"], week["player_id"].map(chance))
        week["points_multiplier"] = week["points_multiplier"].where(~goals, trim).where(
            week["corrected_chance"].notna())
        parts += [week, team_rows(wk, files)]
    out = pd.concat(parts, ignore_index=True).reindex(columns=COLS)
    out["raw_source"] = out["raw_source"].where(out["raw_odds"].notna(), NO_PRICE)
    out["points_multiplier"] = out["points_multiplier"].where(out["corrected_chance"].notna()).round(4)
    out["corrected_chance"] = out["corrected_chance"].round(5)
    return out


def refresh():
    out = build()
    out.to_csv(OUT, index=False)
    return out
