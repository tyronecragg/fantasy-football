"""Rebuild the raw bookmaker prices of archived weeks that predate the raw-odds archive (inputs/raw_odds/,
scraped from GW8 2026-27), for every market, so each saved week has the same files.

Where the price itself was saved (inputs/historical_fixture_odds.csv: match result both seasons; clean sheet
and the over prices for 2026-27) it is copied. Otherwise the archived chance is put back through the
conversion that was live that week:
    goals / assists / 2+ goals   curve((1/odds)/MARGIN_PLAYER); no curve in UNCORRECTED_SEASONS
    bookings                     (1/odds)/BOOKING_MARGIN[season]
    clean sheet, saves           (1/odds)/MARGIN_PLAYER
    team goals over/under        (1/over)/((1/over)+(1/under)) - the pair is solved as a fraction

Only GENUINE prices are kept: a candidate 2-decimal price must reproduce the archived chance to EXACT_TOL.
(The first version accepted anything within 0.002 of a 2-decimal price, which let ~40% of fallback-filled
chances through as fake prices - GW6-7 2026-27 only; fixed 2026-12-19.)

Output: inputs/raw_odds/<season>/GW<NN>/<market>_odds.csv - the scraped files' names and leading columns, plus
a `note` column saying the price was not scraped that week - and a "reconstructed" entry in _provenance.json.
A scraped file is never overwritten. The chance saved at the time and the chance under today's correction sit
beside these prices in inputs/odds_history.csv (tools/build_odds_history.py; re-run it after this).

    env/Scripts/python tools/backfill_raw_odds.py [--season 2026-2027] [--to-gw N] [--dry-run]
"""
import argparse
import json
import os
import sys
from fractions import Fraction

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from fpl_pipeline import config, history, markets  # noqa: E402

EXACT_TOL = 1e-8
UNCORRECTED_SEASONS = ("2025-2026",)      # archived with the flat margin only, no longshot curve
BOOKING_MARGIN = {"2025-2026": config.MARGIN_PLAYER}          # else config.MARGIN_CARD
REBUILT_NOTE = "rebuilt from archive"
FIXTURE_NOTE = "from fixture history"
PLAYER_MARKETS = {"goalscorer": ("F1 Score 1+", "goalscorer_odds"), "assist": ("F1 Assist", "assist_odds"),
                  "two_goals": ("F1 Score 2+", "two_goals_odds"), "booking": ("F1 Yellow Card", "booking_odds")}
# chance-only markets: the 2026-27 numbers are pipeline estimates, never bookmaker prices
ESTIMATED = {("two_goals", "2026-2027"), ("saves", "2026-2027")}
# total book (1/over + 1/under) a recovered pair must have: 2025-26's 1.5 line ran 1.08-1.09 throughout
PAIR_BOOK = {"1.5": (1.07, 1.10), "3.5": (1.01, 1.11)}
_GRID = np.exp(np.linspace(np.log(1e-5), np.log(0.999), 400_000))     # log grid: fine at long prices


def _knots(market, season, gw):
    """[] = no curve (None would mean today's)."""
    if market == "booking" or season in UNCORRECTED_SEASONS:
        return []
    if market in ("goalscorer", "two_goals"):
        return config.LONGSHOT_CALIBRATION
    for reg_season, lo, hi, knots in getattr(config, "ASSIST_CURVE_REGIMES", []):
        if reg_season == season and lo <= gw <= hi:
            return knots
    return config.LONGSHOT_CALIBRATION_ASSIST


def _margin(market, season):
    return BOOKING_MARGIN.get(season, config.MARGIN_CARD) if market == "booking" else config.MARGIN_PLAYER


def invert(prob, knots, margin=config.MARGIN_PLAYER):
    """Archived (calibrated, de-margined) chance -> the decimal odds that produced it."""
    p = pd.to_numeric(prob, errors="coerce")
    if not knots:
        return 1.0 / (p * margin)
    curve = markets.longshot_calibrate(pd.Series(_GRID), knots=knots).to_numpy()
    raw = np.interp(p.to_numpy(dtype=float), curve, _GRID)                     # curve is monotone increasing
    return pd.Series(1.0 / (raw * margin), index=prob.index).where(p.notna())


def genuine(prob, knots, margin=config.MARGIN_PLAYER):
    """The 2-decimal price behind each archived chance; NaN where no such price reproduces it exactly."""
    p = pd.to_numeric(prob, errors="coerce")
    odds = invert(p, knots, margin).round(2)
    back = markets.longshot_calibrate(markets.implied(odds, margin), knots=knots)
    return odds.where((back - p).abs() <= EXACT_TOL * p)


def over_under(prob, line, over=None):
    """(over, under) prices behind an archived over chance, else (NaN, NaN). With the over price known the
    under follows; otherwise the chance is a fraction under/(over+under) of whole-penny prices, and the pair is
    accepted only if exactly one multiple of it has a believable bookmaker total (PAIR_BOOK)."""
    none = (np.nan, np.nan)
    if not prob or pd.isna(prob) or not 0 < prob < 1:
        return none
    if over is not None and pd.notna(over):
        under = round(over * prob / (1 - prob), 2)
        return (over, under) if abs(under / (over + under) - prob) <= 1e-9 else (over, np.nan)
    f = Fraction(float(prob)).limit_denominator(6000)
    if abs(float(f) - prob) > 1e-12:
        return none
    lo, hi = PAIR_BOOK[line]
    u, o = f.numerator, f.denominator - f.numerator
    found = []
    for k in range(1, 3000):
        a, b = k * o / 100, k * u / 100
        if min(a, b) <= 1:
            continue
        book = 1 / a + 1 / b
        if book < lo:
            break
        if book <= hi:
            found.append((round(a, 2), round(b, 2)))
    return found[0] if len(found) == 1 else none


def week_fixtures(wk, fx, season, gw):
    """That week's matches with their result prices. 2026-27: the fixture history's own rows. 2025-26: those rows
    carry no gameweek and some were refreshed later, so the prices come from the week's archived win chances and
    each home side is paired with the team holding its mirror image (win / opponent win swapped). A tie is
    settled by the archived opponent, then by which pairing exists in the fixture history."""
    if fx["Gameweek"].notna().any():
        return fx[pd.to_numeric(fx["Gameweek"], errors="coerce") == gw].assign(note=FIXTURE_NOTE)
    t = wk.groupby("Team")[["F1 Win", "F1 Opponent Win", "F1 Venue", "F1 Opponent"]].first()
    at_home = t["F1 Venue"].astype(str).str.upper().str.startswith("H")
    known = set(zip(fx["home_team"], fx["away_team"]))
    rows = []
    for team, r in t[at_home].iterrows():
        away = t[~at_home]
        c = away[((away["F1 Win"] - r["F1 Opponent Win"]).abs() < 1e-9)
                 & ((away["F1 Opponent Win"] - r["F1 Win"]).abs() < 1e-9)].index
        if isinstance(r["F1 Opponent"], str):
            c = [x for x in c if x == r["F1 Opponent"]]
        elif len(c) > 1:
            c = [x for x in c if (team, x) in known]
        if len(c) == 1:
            odds = (1.0 / (pd.Series([r["F1 Win"], r["F1 Opponent Win"]]) * config.MARGIN_WDW)).round(2)
            rows.append([team, c[0], odds[0], odds[1], np.nan, REBUILT_NOTE])
    return pd.DataFrame(rows, columns=["home_team", "away_team", "home_win_odds", "away_win_odds", "draw_odds", "note"])


def rebuild_players(wk, market, season, gw, match_of):
    """(frame in the scraped layout, rows archived)."""
    col = PLAYER_MARKETS[market][0]
    w = wk[pd.to_numeric(wk[col], errors="coerce") > 0]
    odds = genuine(w[col], _knots(market, season, gw), _margin(market, season))
    if market == "booking":
        out = pd.DataFrame({"match_name": w["Team"].map(match_of), "date": "", "player_name": w["Player Name"]})
    else:
        out = pd.DataFrame({"player_name": w["Player Name"], "match_id": w["Team"].map(match_of)})
    out["odds_decimal"], out["note"] = odds, REBUILT_NOTE
    return out[odds.notna()].reset_index(drop=True), len(w)


def rebuild_teams(wk, fixtures, season):
    """{file: frame} for match result, clean sheet, team goals and (2025-26) keeper saves."""
    cols = ["F1 Clean Sheet", "F1 Concede 2+ Goals", "F1 Concede 4+ Goals", "F1 3+ Saves", "F1 6+ Saves"]
    t = wk[cols].apply(pd.to_numeric, errors="coerce").groupby(wk["Team"]).first()     # 2025-26 holds '#VALUE!' text
    n = len(fixtures)
    wdw = pd.DataFrame({"home_team": fixtures["home_team"], "away_team": fixtures["away_team"],
                        "home_win_odds": fixtures["home_win_odds"], "away_win_odds": fixtures["away_win_odds"],
                        "draw_odds": fixtures["draw_odds"], "note": fixtures["note"]}).reset_index(drop=True)
    cs, tg, sv = [], [], []
    cs_odds = genuine(t["F1 Clean Sheet"], [])
    s3, s6 = genuine(t["F1 3+ Saves"], []), genuine(t["F1 6+ Saves"], [])
    for _, f in fixtures.iterrows():
        match = f"{f['home_team']} vs. {f['away_team']}"
        goals = {}
        for side, other in (("home", "away"), ("away", "home")):
            team, opp = f[f"{side}_team"], f[f"{other}_team"]
            saved = f.get(f"{side}_clean_sheet_odds")
            cs.append([match, "", team, saved if pd.notna(saved) else cs_odds.get(team), np.nan,
                       FIXTURE_NOTE if pd.notna(saved) else REBUILT_NOTE])
            goals[side] = [x for line, col in (("1.5", "F1 Concede 2+ Goals"), ("3.5", "F1 Concede 4+ Goals"))
                           for x in over_under(t[col].get(opp), line, f.get(f"{side}_over_{line}_odds")
                                               if season not in UNCORRECTED_SEASONS else None)]
            sv.append([match, "", team, "", s3.get(team), s6.get(team), REBUILT_NOTE])
        for side, other in (("home", "away"), ("away", "home")):
            tg.append([match, "", f[f"{side}_team"], f[f"{other}_team"], *goals[side], *goals[side], REBUILT_NOTE])
    lines = [f"{w}_{l}" for l in ("1.5", "3.5") for w in ("Over", "Under")]
    out = {"win_draw_win_odds": wdw if n else pd.DataFrame(),
           "clean_sheet_odds": pd.DataFrame(cs, columns=["match_name", "date", "team_name", "clean_sheet_yes",
                                                         "clean_sheet_no", "note"]).dropna(subset=["clean_sheet_yes"]),
           "team_goals_odds": pd.DataFrame(tg, columns=["Match", "Date", "Team", "Opponent"]
                                           + [f"Team_{x}" for x in lines] + [f"Opponent_Concedes_{x}" for x in lines]
                                           + ["note"]).dropna(subset=["Team_Over_1.5", "Team_Over_3.5"], how="all")}
    if ("saves", season) not in ESTIMATED:
        out["goalkeeper_saves_odds"] = pd.DataFrame(
            sv, columns=["Match", "Date", "Team", "Goalkeeper", "3+ Saves", "6+ Saves", "note"]
        ).dropna(subset=["3+ Saves"])
    return out


def rebuild_week(wk, fx, season, gw):
    """{file stem: (frame, rows archived or None)} for one archived week."""
    fixtures = week_fixtures(wk, fx, season, gw)
    match_of = {f[s]: f"{f['home_team']} vs. {f['away_team']}" for _, f in fixtures.iterrows()
                for s in ("home_team", "away_team")}
    out = {stem: rebuild_players(wk, m, season, gw, match_of) for m, (_, stem) in PLAYER_MARKETS.items()
           if (m, season) not in ESTIMATED}
    out.update({stem: (df, None) for stem, df in rebuild_teams(wk, fixtures, season).items()})
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--season", default=config.SEASON)
    ap.add_argument("--to-gw", type=int, default=None,
                    help="last gameweek to rebuild (default: all; scraped files are skipped)")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args(argv)
    h = pd.read_csv(history.PLAYER_HISTORY_CSV, low_memory=False)
    h = h[h["Season"] == a.season]
    h = h.assign(Gameweek=pd.to_numeric(h["Gameweek"], errors="coerce"))
    if a.to_gw is not None:
        h = h[h["Gameweek"] <= a.to_gw]
    fx = pd.read_csv(history.FIXTURE_HISTORY_CSV)
    fx = fx[fx["Season"] == a.season]
    for gw, wk in h.groupby("Gameweek"):
        gw = int(gw)
        dest = os.path.join(history.RAW_ODDS_DIR, a.season, f"GW{gw:02d}")
        mpath = os.path.join(dest, "_provenance.json")
        doc = json.load(open(mpath, encoding="utf-8")) if os.path.exists(mpath) else {}
        ours = {f for f, v in doc.items() if v.get("state") == "reconstructed"}
        stems = [s for s in ("goalscorer_odds", "assist_odds", "booking_odds", "win_draw_win_odds",
                             "clean_sheet_odds", "team_goals_odds")
                 if not os.path.exists(os.path.join(dest, f"{s}.csv")) or f"{s}.csv" in ours]
        if not stems:
            print(f"GW{gw:>2}  scraped - nothing to rebuild")
            continue
        line = []
        for stem, (df, n) in rebuild_week(wk, fx, a.season, gw).items():
            fname = f"{stem}.csv"
            path = os.path.join(dest, fname)
            if os.path.exists(path) and fname not in ours:
                line.append(f"{stem} kept (scraped)")
                continue
            line.append(f"{stem.replace('_odds', '')} {len(df)}" + (f"/{n}" if n is not None else ""))
            if a.dry_run or df.empty:
                continue
            os.makedirs(dest, exist_ok=True)
            df.to_csv(path, index=False)
            doc[fname] = {"state": "reconstructed", "source": "tools/backfill_raw_odds.py",
                          "detail": f"not scraped that week ({', '.join(sorted(df['note'].unique()))}); {len(df)} rows"
                                    + (f" of {n} archived chances are an exact 2-decimal price" if n is not None else "")}
        print(f"GW{gw:>2}  " + " | ".join(line))
        if not a.dry_run and doc:
            json.dump(doc, open(mpath, "w", encoding="utf-8"), indent=2)


if __name__ == "__main__":
    main()
