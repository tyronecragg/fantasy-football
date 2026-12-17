"""Team-level model: season probabilities (Overall Odds) and the per-team fixture view
(Team Fixture Odds), replicated from the workbook formulas including their quirks.
"""
import numpy as np
import pandas as pd

from . import config
from .markets import implied
from .names import apply_team_names


def season_probs(inputs, workbook_quirks=False):
    """Replicates the Overall Odds sheet: average each row's bookmaker odds, with 0
    mapped to a 'no market' sentinel (5001 title/top6, 2001 relegation).

    workbook_quirks=True (parity mode only) additionally applies two 2025-26-specific
    hacks baked into the sheet: Man City's relegation odds taken from the team in sheet
    row 6 ($B$6), and Wolverhampton's 0 relegation odds meaning 'already relegated' -> 1.
    """
    title, releg, top6 = inputs["title_odds"], inputs["relegation_odds"], inputs["top6_odds"]

    def averages(df):
        return pd.Series(df.iloc[:, 1:].mean(axis=1, skipna=True).values, index=df["Team"])

    title_avg, releg_avg, top6_avg = averages(title), averages(releg), averages(top6)

    # Season-odds corrections (improved mode): override market odds that don't reflect
    # footballing strength — e.g. Man City's relegation odds pricing points-deduction
    # legal risk. The successor to the workbook's $B$6 hack, but explicit and reasoned.
    corrections = inputs.get("season_odds_corrections")
    if not workbook_quirks and corrections is not None and len(corrections):
        by_market = {"title": title_avg, "relegation": releg_avg, "top6": top6_avg}
        for _, c in corrections.iterrows():
            series = by_market.get(str(c["market"]).lower())
            if series is not None and c["Team"] in series.index:
                print(f"  season-odds correction: {c['Team']} {c['market']} "
                      f"{series[c['Team']]:.0f} -> {c['corrected_odds']:.0f} ({c['reason'][:60]}...)")
                series[c["Team"]] = float(c["corrected_odds"])

    teams_raw = title["Team"]                     # Overall Odds row order = Title Odds order

    title_odds = title_avg.reindex(teams_raw)
    title_odds = title_odds.mask(title_odds == 0, config.SENTINEL_TITLE_TOP6)

    r = releg_avg.reindex(teams_raw)
    if workbook_quirks:
        row6_team = teams_raw.iloc[4]             # $B$6: 5th data row
        releg_odds = r.mask(r == 0, np.where(teams_raw == "Wolverhampton", 1.0,
                                             config.SENTINEL_RELEGATION))
        releg_odds = releg_odds.mask((teams_raw == "Man City").values,
                                     releg_avg.get(row6_team, np.nan))
    else:
        releg_odds = r.mask(r == 0, config.SENTINEL_RELEGATION)

    top6_odds = top6_avg.reindex(teams_raw)
    top6_odds = top6_odds.mask(top6_odds == 0, config.SENTINEL_TITLE_TOP6)

    out = pd.DataFrame({
        "team": apply_team_names(teams_raw).values,
        "team_raw": teams_raw.values,
        "title_odds": title_odds.values,
        "relegation_odds": releg_odds.values,
        "top6_odds": top6_odds.values,
    })
    for col in ("title", "relegation", "top6"):
        out[col] = implied(out[f"{col}_odds" if col != "top6" else "top6_odds"], config.MARGIN_SEASON)
    return out


def split_wdw(wdw, fixtures):
    """(F1 block, F2 block) of the W/D/W file, assigned by PAIRING against fixtures.csv's first two
    gameweek columns rather than by position (2026-12-16). The old `iloc[:10] / iloc[10:20]` put
    an F2 match into F1 whenever a gameweek had fewer than 10 listed fixtures (blank / postponed /
    unpriced) and a blanking team then read its next match's odds as F1. Falls back to the
    positional split only when no pairing matches at all (odd test fixtures, renamed clubs)."""
    def pairs(c_opp):
        if c_opp >= fixtures.shape[1]:
            return set()
        return {frozenset((t, o)) for t, o in zip(fixtures.iloc[:, 0], fixtures.iloc[:, c_opp])
                if isinstance(o, str)}
    f1p, f2p = pairs(1), pairs(3)
    key = [frozenset((h, a)) for h, a in zip(wdw.iloc[:, 0], wdw.iloc[:, 1])]
    # in file order: a pairing's first listing fills F1, a repeat of the same pairing goes to F2
    # (only matters if the same two clubs meet in consecutive gameweeks)
    seen1, seen2, a1, a2 = set(), set(), [], []
    for k in key:
        to1 = k in f1p and k not in seen1
        to2 = not to1 and k in f2p and k not in seen2
        (seen1 if to1 else seen2 if to2 else set()).add(k)
        a1.append(to1)
        a2.append(to2)
    in1, in2 = pd.Series(a1, index=wdw.index), pd.Series(a2, index=wdw.index)
    if not in1.any():
        if len(wdw):
            print("  !! W/D/W: no match pairs with fixtures.csv's current gameweek - positional split used")
        return wdw.iloc[:10], wdw.iloc[10:20]
    if in1.sum() != len(f1p):
        print(f"  !! W/D/W: {int(in1.sum())} of {len(f1p)} current-GW fixtures priced - "
              f"unpriced teams fall back to the model")
    teams1 = [t for k in key for t in k if k in f1p]
    if len(teams1) != len(set(teams1)):
        print("  !! W/D/W: a team appears twice in the current gameweek (double gameweek?) - "
              "only its first match is used; doubles are not supported yet")
    return wdw[in1], wdw[in2]


def _win_prob_lookup(teams, wdw_block, draw_aware=False):
    """Win probability for a team within one gameweek's WDW block; NaN when the team
    has no match in the block.

    Legacy (workbook) mode: 1/odds/1.03 per side independently.
    Draw-aware mode (improved, needs a draw_odds column from the scraper): proper
    three-way de-margining, p_side = (1/side) / (1/home + 1/draw + 1/away). Rows
    without draw odds fall back to the legacy formula.
    """
    block = wdw_block.reset_index(drop=True)
    h = pd.to_numeric(block.iloc[:, 2], errors="coerce")
    a = pd.to_numeric(block.iloc[:, 3], errors="coerce")

    if draw_aware and "draw_odds" in block.columns:
        d = pd.to_numeric(block["draw_odds"], errors="coerce")
        overround = 1 / h + 1 / d + 1 / a
        p_home = (1 / h / overround).where(d.notna(), implied(h, config.MARGIN_WDW))
        p_away = (1 / a / overround).where(d.notna(), implied(a, config.MARGIN_WDW))
    else:
        p_home = implied(h, config.MARGIN_WDW)
        p_away = implied(a, config.MARGIN_WDW)

    home_probs = pd.Series(p_home.values, index=block.iloc[:, 0]).groupby(level=0).first()
    away_probs = pd.Series(p_away.values, index=block.iloc[:, 1]).groupby(level=0).first()
    return teams.map(home_probs).where(teams.isin(home_probs.index), teams.map(away_probs))


def team_fixture_view(inputs, market_odds, draw_aware=False):
    """Replicates the Team Fixture Odds sheet: one row per team with F1/F2 win odds and
    F1–F8 opponent/venue from the Fixtures input (missing gameweeks -> NaN)."""
    fixtures = inputs["fixtures"]
    wdw = market_odds["wdw"]
    teams = fixtures.iloc[:, 0]

    def fixture_col(idx):
        return fixtures.iloc[:, idx] if idx < fixtures.shape[1] else pd.Series(np.nan, index=fixtures.index)

    out = pd.DataFrame({"team": teams})
    out["f1_opponent"] = fixture_col(1).values
    out["f1_venue"] = fixture_col(2).values
    out["f2_opponent"] = fixture_col(3).values
    out["f2_venue"] = fixture_col(4).values
    for k in range(3, config.HORIZON + 1):
        out[f"f{k}_opponent"] = fixture_col(5 + (k - 3) * 2).values
        out[f"f{k}_venue"] = fixture_col(6 + (k - 3) * 2).values

    f1_block, f2_block = split_wdw(wdw, fixtures)
    out["f1_win"] = _win_prob_lookup(out["team"], f1_block, draw_aware).values
    out["f1_opponent_win"] = _win_prob_lookup(pd.Series(out["f1_opponent"]), f1_block, draw_aware).values
    if len(f2_block):
        out["f2_win"] = _win_prob_lookup(out["team"], f2_block, draw_aware).values
        out["f2_opponent_win"] = _win_prob_lookup(pd.Series(out["f2_opponent"]), f2_block, draw_aware).values
    else:
        out["f2_win"] = np.nan
        out["f2_opponent_win"] = np.nan
    f3_block = market_odds.get("f3_wdw", pd.DataFrame())     # own file, not positional
    if len(f3_block):
        out["f3_win"] = _win_prob_lookup(out["team"], f3_block, draw_aware).values
        out["f3_opponent_win"] = _win_prob_lookup(pd.Series(out["f3_opponent"]), f3_block, draw_aware).values
    else:
        out["f3_win"] = np.nan
        out["f3_opponent_win"] = np.nan
    return out
