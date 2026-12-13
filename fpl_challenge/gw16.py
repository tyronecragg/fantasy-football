"""GW16 'Winger Wonderland' — +2 for every successful OPEN-PLAY cross. One player per club.

    extra = start × 2 × open-play accurate crosses per 90 × MINS / 90

Accurate crosses per 90 come from FPL-Core-Insights match stats (this season + last season at
half weight, by minutes, steadied toward the position average with SHRINK pseudo-minutes).

That count includes set-piece deliveries: FPL's main corner / indirect free-kick takers average
~0.8 more accurate crosses per 90 than other players in their position (Rice, Szoboszlai, Gross
sit near the top). So the main set-piece taker (FPL's corners_and_indirect_freekicks_order = 1,
read live from the FPL API) has SP_ADJ taken off his rate, never below SP_FLOOR of it. The FPL
Challenge only pays open-play crosses.
"""
import argparse
import glob
import json
import os
import urllib.request

import pandas as pd

import challenge_core as cc

CORE = os.path.join(cc.ROOT, "fpl_data", "FPL-Core-Insights", "data")
SEASON, LAST_SEASON, LAST_WEIGHT = "2026-2027", "2025-2026", 0.5
SHRINK = 270.0          # pseudo-minutes at the position average
MINS = 85.0             # minutes per start
SP_ADJ, SP_FLOOR = 0.8, 0.4
PER_CROSS = 2.0


def _season(season):
    """player full name -> (player_id this season's file, minutes, accurate crosses)."""
    base = os.path.join(CORE, season, "By Gameweek")
    fr = []
    for f in glob.glob(os.path.join(base, "GW*", "playermatchstats.csv")):
        try:
            x = pd.read_csv(f, usecols=["player_id", "minutes_played", "accurate_crosses"])
        except (ValueError, pd.errors.EmptyDataError):
            continue
        if len(x):
            fr.append(x)
    if not fr:
        return pd.DataFrame(columns=["minutes_played", "accurate_crosses", "full"])
    a = pd.concat(fr).groupby("player_id").sum()
    pl = pd.read_csv(sorted(glob.glob(os.path.join(base, "GW*", "players.csv")))[-1])
    pl["full"] = (pl["first_name"].fillna("") + " " + pl["second_name"].fillna("")).str.strip()
    return a.join(pl.set_index("player_id")["full"])


def setpiece_takers():
    """player_id set of FPL's main corner / indirect free-kick takers (live API; empty on failure)."""
    try:
        req = urllib.request.Request("https://fantasy.premierleague.com/api/bootstrap-static/",
                                     headers={"User-Agent": "Mozilla/5.0"})
        els = json.load(urllib.request.urlopen(req, timeout=30))["elements"]
        return {e["id"] for e in els if e.get("corners_and_indirect_freekicks_order") == 1}
    except Exception as exc:                                  # noqa: BLE001
        cc._big_warning([f"GW16: couldn't read set-piece takers from FPL ({exc}) — no set-piece adjustment."])
        return set()


def cross_rates(df):
    cur, last = _season(SEASON), _season(LAST_SEASON)
    roster = pd.read_csv(sorted(glob.glob(os.path.join(CORE, SEASON, "By Gameweek", "GW*", "players.csv")))[-1])
    roster["full"] = (roster["first_name"].fillna("") + " " + roster["second_name"].fillna("")).str.strip()
    name_to_id = dict(zip(roster["full"], roster["player_id"]))
    m0, c0 = {}, {}
    for _, r in last.iterrows():
        pid = name_to_id.get(r["full"])
        if pid is not None:
            m0[pid], c0[pid] = r["minutes_played"], r["accurate_crosses"]
    mins = df["player_id"].map(cur["minutes_played"]).fillna(0) + LAST_WEIGHT * df["player_id"].map(m0).fillna(0)
    crs = df["player_id"].map(cur["accurate_crosses"]).fillna(0) + LAST_WEIGHT * df["player_id"].map(c0).fillna(0)
    raw = 90 * crs / mins.where(mins > 0)
    pos_avg = {p: 90 * crs[df["Position"] == p].sum() / max(mins[df["Position"] == p].sum(), 1)
               for p in df["Position"].unique()}
    prior = df["Position"].map(pos_avg).fillna(0)
    rate = (90 * crs + SHRINK * prior) / (mins + SHRINK)
    rate[df["Position"] == "GK"] = 0.0
    sp = df["player_id"].isin(setpiece_takers())
    rate = rate.where(~sp, (rate - SP_ADJ).clip(lower=SP_FLOOR * rate))
    return rate, raw, sp


def main(confirmed_not_starting=None, confirmed_starting=None,
         current_team=None, captain=None, now=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-per-club", type=int, default=1)
    args = ap.parse_args()

    df = cc.load_players(gw=16)   # snapshots/gw16.csv if it exists, else the live master
    df = cc.confirm_not_starting(df, list(confirmed_not_starting or []))
    df = cc.confirm_starting(df, list(confirmed_starting or []))
    cc.set_live(df, current_team, captain, now)

    rate, _, sp = cross_rates(df)
    per_start = PER_CROSS * rate * MINS / 90.0
    start = df["F1 Start"].fillna(0.0)
    df["cross90"] = rate
    df["eff_xp"] = df[cc.XP_COL] + start * per_start
    df["cap_bonus"] = df["eff_xp"]
    df["boosted"] = start * per_start > 0.5
    df["if_start"] = df[cc.XP_COL] * cc.start_ratio(df) + per_start   # value if confirmed starting

    title = ["FPL CHALLENGE  |  GW16 'Winger Wonderland'  |  +2 per successful open-play cross",
             f"extra = start × 2 × open-play crosses/90 × {MINS:g}/90; main set-piece takers "
             f"(-{SP_ADJ}/90) flagged: {int(sp.sum())}"]
    cc.solve_and_report(df, args.max_per_club, title, "CROSS",
                        cond_eff=df["if_start"], cond_cap=df["if_start"])


if __name__ == "__main__":
    # current_team / captain: once matches start, your six and captain for live locking.
    main(confirmed_not_starting=[], confirmed_starting=[], current_team=[], captain=None)
