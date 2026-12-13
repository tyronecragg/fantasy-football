"""GW18 'Special Delivery' — +6 for every Big Chance Created. One player per club.

    extra = start × 6 × big chances created per 90 × MINS / 90

Big chances created: FotMob season leaderboards (Opta), saved as Name;total
  raw/fotmob_bigchances.txt       this season  https://www.fotmob.com/leagues/47/stats/season/36781/players/big_chance_created
  raw/fotmob_bigchances_last.txt  last season  https://www.fotmob.com/leagues/47/stats/season/27110/players/big_chance_created
Players not on a list created none. Minutes from FPL-Core-Insights match stats. Last season counts
half (by minutes); rates are steadied toward the position average with SHRINK pseudo-minutes,
since one or two big chances in a few hundred minutes is mostly luck.
Refresh both pastes before the deadline (this season's list moves every week).
"""
import argparse
import glob
import os
import unicodedata

import pandas as pd

import build_dribbles as bd
import challenge_core as cc

HERE = os.path.dirname(os.path.abspath(__file__))
RAW = os.path.join(HERE, "raw", "fotmob_bigchances.txt")
RAW_LAST = os.path.join(HERE, "raw", "fotmob_bigchances_last.txt")
CORE = os.path.join(cc.ROOT, "fpl_data", "FPL-Core-Insights", "data")
SEASON, LAST_SEASON, LAST_WEIGHT = "2026-2027", "2025-2026", 0.5
SHRINK = 450.0
MINS = 85.0
PER_BC = 6.0


def _norm(s):
    return bd.norm(s)


def _read(path, df):
    """player_id -> big chances created, names matched like build_dribbles (alias, exact, unique surname)."""
    if not os.path.exists(path):
        return {}, []
    keys = df.assign(_k=df["Player Name"].map(_norm))
    by = dict(zip(keys["_k"], keys["player_id"]))
    by_name = dict(zip(keys["Player Name"], keys["player_id"]))
    out, missed = {}, []
    for ln in open(path, encoding="utf-8"):
        if ";" not in ln:
            continue
        nm, n = ln.strip().rsplit(";", 1)
        if nm in bd.NOT_SAME:
            missed.append(nm)
            continue
        pid = by_name.get(bd.ALIASES.get(nm, "")) or by.get(_norm(nm))
        if pid is None:
            last = _norm(nm).split()[-1]
            hit = keys[keys["_k"].str.split().apply(lambda ws: last in ws)]
            pid = hit.iloc[0]["player_id"] if len(hit) == 1 else None
        if pid is None:
            missed.append(nm)
            continue
        out.setdefault(pid, float(n))
    return out, missed


def _minutes(season, name_to_id=None):
    base = os.path.join(CORE, season, "By Gameweek")
    fr = []
    for f in glob.glob(os.path.join(base, "GW*", "playermatchstats.csv")):
        try:
            x = pd.read_csv(f, usecols=["player_id", "minutes_played"])
        except (ValueError, pd.errors.EmptyDataError):
            continue
        if len(x):
            fr.append(x)
    m = pd.concat(fr).groupby("player_id")["minutes_played"].sum()
    if name_to_id is None:
        return m.to_dict()
    pl = pd.read_csv(sorted(glob.glob(os.path.join(base, "GW*", "players.csv")))[-1])
    pl["full"] = (pl["first_name"].fillna("") + " " + pl["second_name"].fillna("")).str.strip()
    out = {}
    for pid_old, full in zip(pl["player_id"], pl["full"]):
        pid = name_to_id.get(full)
        if pid is not None and pid_old in m.index:
            out[pid] = m[pid_old]
    return out


def bc_rates(df):
    roster = pd.read_csv(sorted(glob.glob(os.path.join(CORE, SEASON, "By Gameweek", "GW*", "players.csv")))[-1])
    roster["full"] = (roster["first_name"].fillna("") + " " + roster["second_name"].fillna("")).str.strip()
    m1, m0 = _minutes(SEASON), _minutes(LAST_SEASON, dict(zip(roster["full"], roster["player_id"])))
    b1, miss1 = _read(RAW, df)
    b0, _ = _read(RAW_LAST, df)
    if miss1:
        cc._big_warning([f"GW18: this-season big-chance names not matched: {', '.join(miss1)}",
                         "add them to ALIASES in build_dribbles.py"])
    pid = df["player_id"]
    mins = pid.map(m1).fillna(0) + LAST_WEIGHT * pid.map(m0).fillna(0)
    bcs = pid.map(b1).fillna(0) + LAST_WEIGHT * pid.map(b0).fillna(0)
    pos_avg = {p: 90 * bcs[df["Position"] == p].sum() / max(mins[df["Position"] == p].sum(), 1)
               for p in df["Position"].unique()}
    rate = (90 * bcs + SHRINK * df["Position"].map(pos_avg).fillna(0)) / (mins + SHRINK)
    return rate


def main(confirmed_not_starting=None, confirmed_starting=None,
         current_team=None, captain=None, now=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-per-club", type=int, default=1)
    args = ap.parse_args()

    df = cc.load_players(gw=18)   # snapshots/gw18.csv if it exists, else the live master
    df = cc.confirm_not_starting(df, list(confirmed_not_starting or []))
    df = cc.confirm_starting(df, list(confirmed_starting or []))
    cc.set_live(df, current_team, captain, now)

    rate = bc_rates(df)
    per_start = PER_BC * rate * MINS / 90.0
    start = df["F1 Start"].fillna(0.0)
    df["bc90"] = rate
    df["eff_xp"] = df[cc.XP_COL] + start * per_start
    df["cap_bonus"] = df["eff_xp"]
    df["boosted"] = start * per_start > 0.5
    df["if_start"] = df[cc.XP_COL] * cc.start_ratio(df) + per_start

    title = ["FPL CHALLENGE  |  GW18 'Special Delivery'  |  +6 per Big Chance Created",
             f"extra = start × 6 × big chances created/90 × {MINS:g}/90 (two seasons, steadied)"]
    cc.solve_and_report(df, args.max_per_club, title, "BCC",
                        cond_eff=df["if_start"], cond_cap=df["if_start"])


if __name__ == "__main__":
    # current_team / captain: once matches start, your six and captain for live locking.
    main(confirmed_not_starting=[], confirmed_starting=[], current_team=[], captain=None)
