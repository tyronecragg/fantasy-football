"""Rebuild inputs/odds_history.csv (raw price / chance saved at the time / chance under today's correction, every
market and archived week) and print its coverage. See fpl_pipeline/odds_history.py.

    env/Scripts/python tools/build_odds_history.py
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from fpl_pipeline import odds_history  # noqa: E402


def main():
    out = odds_history.refresh()
    s = out.assign(priced=out["raw_odds"].notna(),
                   same=(out["saved_chance"] - out["corrected_chance"]).abs().lt(5e-4).where(out["raw_odds"].notna()))
    print(s.groupby(["Season", "market"]).agg(weeks=("Gameweek", "nunique"), rows=("priced", "size"),
                                              with_price=("priced", "sum"), saved_equals_corrected=("same", "mean"))
          .round(3).to_string())
    print(f"written {len(out)} rows -> {os.path.relpath(odds_history.OUT, odds_history.config.ROOT)}")


if __name__ == "__main__":
    main()
