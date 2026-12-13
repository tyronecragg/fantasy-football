"""GW17 'Three Wise Picks' — teams must be set up in 3-1-1 formation; Defenders score DOUBLE. One player per club.

    eff_xp = F1 XP × 2 for a DEF, else F1 XP   (captain doubles on top, so a captained DEF counts ×4)
"""
import argparse

import challenge_core as cc


def main(confirmed_not_starting=None, confirmed_starting=None,
         current_team=None, captain=None, now=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-per-club", type=int, default=1)
    args = ap.parse_args()

    cc.only_formations("3-1-1")
    df = cc.load_players(gw=17)   # snapshots/gw17.csv if it exists, else the live master
    df = cc.confirm_not_starting(df, list(confirmed_not_starting or []))
    df = cc.confirm_starting(df, list(confirmed_starting or []))
    cc.set_live(df, current_team, captain, now)
    df["boosted"] = df["Position"].eq("DEF")
    df["eff_xp"] = df[cc.XP_COL] * df["boosted"].map({True: 2.0, False: 1.0})
    df["cap_bonus"] = df["eff_xp"]

    title = ["FPL CHALLENGE  |  GW17 'Three Wise Picks'  |  3-1-1 only, Defenders score DOUBLE"]
    cc.solve_and_report(df, args.max_per_club, title, "DEF x2")


if __name__ == "__main__":
    # current_team / captain: once matches start, your six and captain for live locking.
    main(confirmed_not_starting=[], confirmed_starting=[], current_team=[], captain=None)
