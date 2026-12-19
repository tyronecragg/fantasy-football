"""The statistical model extracted from the workbook: per-stat regression baselines,
player factors, win predictions, probability ladders, the FPL scoring rules and the
bonus model. All coefficients come from data/coefficients.json (never hardcoded here).
"""
import json
import os
from math import erf, sqrt

import numpy as np
import pandas as pd

from . import config

COEFS = None
BASELINES = None
SHEET = None

# The original workbook-extracted coefficients, backed up once by the first refit (kept for reference/rollback)
WORKBOOK_COEFFICIENTS_JSON = os.path.join(config.DATA_DIR, "coefficients_workbook.json")


def load_coefficients(path=None):
    """(Re)load the coefficient set used by every model function. Default is the live
    coefficients.json; parity validation loads coefficients_workbook.json when a refit
    has replaced the live file (tools/refit_coefficients.py --write backs it up there)."""
    global COEFS, BASELINES, SHEET
    with open(path or config.COEFFICIENTS_JSON, encoding="utf-8") as fh:
        COEFS = json.load(fh)
    BASELINES = COEFS["baselines"]
    SHEET = COEFS["coefficients_sheet"]


load_coefficients()


def _features(win, opp, pos, home):
    """Feature dict shared by every baseline regression."""
    diff = win - opp
    d = {
        "const": 1.0,
        "win": win, "opp": opp,
        "def": (pos == "DEF").astype(float), "mid": (pos == "MID").astype(float),
        "fwd": (pos == "FWD").astype(float),
        "home": home.astype(float),
        "diff": diff, "absdiff": diff.abs(), "diff2": diff ** 2,
        "win_opp": win * opp,
    }
    d["win_home"] = d["win"] * d["home"]
    d["opp_home"] = d["opp"] * d["home"]
    d["diff_home"] = d["diff"] * d["home"]
    for p in ("def", "mid", "fwd"):
        d[f"{p}_diff"] = d[p] * d["diff"]
        d[f"{p}_home"] = d[p] * d["home"]
    return d


def baseline(stat, win, opp, pos, home):
    """Predicted probability of `stat` given win/opponent-win probabilities, position and
    venue. NaN inputs propagate (like Excel errors)."""
    feats = _features(win, opp, pos, home)
    total = pd.Series(0.0, index=win.index)
    for name, coef in BASELINES[stat].items():
        total = total + coef * feats[name]
    return total


def win_pred(title, releg, top6, opp_title, opp_releg, opp_top6, home):
    """F3+ own-team win probability (the Lasso pasted into the Players sheet)."""
    c = COEFS["win_pred_f3plus"]
    sd = (title + top6 - releg) - (opp_title + opp_top6 - opp_releg)
    feats = {
        "const": 1.0,
        "strength_diff": sd,
        "home": home.astype(float),
        "top6_share": top6 / (top6 + opp_top6 + 0.01),
        "title_diff": title - opp_title,
        "home_x_strength_diff": home.astype(float) * sd,
        "opp_top6": opp_top6,
        "title": title,
        "strength_diff_sq": sd ** 2,
        "abs_strength_diff": sd.abs(),
    }
    total = pd.Series(0.0, index=title.index)
    for name, coef in c.items():
        total = total + coef * feats[name]
    return total


def opp_win_pred(own_title, own_releg, opp_title, opp_releg, home):
    """F3+ opponent win probability from the Coefficients sheet 'Match Odds' block.
    The home flag is inverted (1 when the opponent is at home). max(0, ...) with NaN
    propagating, as Excel's MAX does with errors."""
    raw = (SHEET["Match Odds Intercept"]
           + SHEET["Match Odds Winner"] * opp_title
           + SHEET["Match Odds Relegation"] * opp_releg
           + SHEET["Match Odds Opponent Winner"] * own_title
           + SHEET["Match Odds Opponent Relegation"] * own_releg
           + SHEET["Match Odds Home"] * (~home).astype(float))
    return raw.clip(lower=0)


def f2_score1(factor, win, opp, home):
    """F2 Score 1+ = Score-1+ factor x Coefficients-sheet score model (rows 1-5)."""
    return factor * (SHEET["Score Intercept"]
                     + SHEET["Score Difficulty"] * win
                     + SHEET["Score Opponent"] * opp
                     + SHEET["Score Diff"] * (win - opp)
                     + SHEET["Score Venue"] * home.astype(float))


def ladder_score2(p):
    """Step function mapping P(score 1+) -> P(score 2+) for modelled fixtures."""
    conditions = [p < 0.3, p == 0.3, p < 0.5, p < 0.55, p < 0.57, p < 0.58, p < 0.59, p < 0.6]
    values = [0.01, 0.03, 0.05, 0.06, 0.1, 0.11, 0.12, 0.15]
    out = pd.Series(np.select(conditions, values, default=0.28), index=p.index)
    return out.where(p.notna())


def ladder_score3(p):
    """Step function mapping P(score 1+) -> P(score 3+)."""
    conditions = [p < 0.3, p < 0.55, p < 0.59, p < 0.6]
    values = [0.0, 0.01, 0.02, 0.03]
    out = pd.Series(np.select(conditions, values, default=0.11), index=p.index)
    return out.where(p.notna())


def _poisson_lambda(p1):
    """Goal rate implied by P(score 1+) under a Poisson goals model: 1-exp(-lam)=p1."""
    return -np.log(1.0 - p1.clip(0.0, 0.999999))


def poisson_tail(lam, k):
    """P(Poisson(lam) >= k), vectorised over a numpy array of rates."""
    lam = np.asarray(lam, dtype=float)
    cdf = np.zeros_like(lam)
    term = np.exp(-lam)
    for i in range(k):
        cdf = cdf + term
        term = term * lam / (i + 1)
    return 1.0 - cdf


def poisson_lambda_from_tail(p, k):
    """Rate lam with P(Poisson(lam) >= k) = p, by vectorised bisection. NaN in -> NaN out."""
    p = pd.to_numeric(p, errors="coerce").clip(1e-6, 1 - 1e-6)
    lo, hi = np.zeros(len(p)), np.full(len(p), 25.0)
    for _ in range(60):
        mid = (lo + hi) / 2
        below = poisson_tail(mid, k) < p.values
        lo, hi = np.where(below, mid, lo), np.where(below, hi, mid)
    return pd.Series((lo + hi) / 2, index=p.index).where(p.notna())


def poisson_tail_shift(p, k_from, k_to):
    """P(X >= k_to) implied by P(X >= k_from) under Poisson goals - e.g. the concede-4+ tail from
    the priced over-1.5 line, or concede-6+ from 4+. Used wherever a market ladder stops short of
    the FPL threshold that still scores. NaN in -> NaN out."""
    lam = poisson_lambda_from_tail(p, k_from)
    return pd.Series(poisson_tail(lam.values, k_to), index=lam.index).where(lam.notna())


def poisson_score2(p1):
    """Smooth P(score 2+) from P(score 1+), Poisson-consistent (improved mode's
    replacement for the ladder_score2 step function)."""
    lam = _poisson_lambda(p1)
    return (1.0 - np.exp(-lam) * (1.0 + lam)).where(p1.notna())


def brace_score2(p1):
    """P(score 2+) from the CALIBRATED P(score 1+): a x poisson_score2(p1)^b (config.BRACE_CURVE),
    capped at p1. Falls back to plain poisson_score2 when the curve is off."""
    curve = getattr(config, "BRACE_CURVE", None)
    p2 = poisson_score2(p1)
    if not curve:
        return p2
    a, b = curve
    return (a * p2.clip(lower=0.0) ** b).clip(upper=p1).where(p1.notna())


def poisson_score3(p1):
    """Smooth P(score 3+) from P(score 1+), Poisson-consistent."""
    lam = _poisson_lambda(p1)
    return (1.0 - np.exp(-lam) * (1.0 + lam + lam ** 2 / 2.0)).where(p1.notna())


def mid_goal_trim(pos, p1):
    """Multiplier on goal points (config.MID_GOAL_TRIM): 1 for everyone but midfielders, easing from 1 to
    1 - cut as a midfielder's scoring chance rises from `start` to `full`. 1 everywhere when off."""
    trim = getattr(config, "MID_GOAL_TRIM", None)
    out = pd.Series(1.0, index=p1.index)
    if not trim:
        return out
    cut, start, full = trim
    p = pd.to_numeric(p1, errors="coerce").fillna(0.0)
    return out.where(pos != "MID", 1.0 - cut * ((p - start) / (full - start)).clip(0.0, 1.0))


def score_tail(p1):
    """Expected goals beyond a hat-trick: P(4+) + P(5+) + ... under the Poisson curve implied by
    P(score 1+). Since E[goals] = lam = sum_k P(N >= k), the tail is lam minus the three tail
    probabilities the XP formula already counts. Only Haaland-tier rates register (lam ~1 -> 0.02
    goals, ~0.09 XP); everyone else rounds to zero. Improved mode only; NaN/zero-safe."""
    lam = _poisson_lambda(p1)
    e = np.exp(-lam)
    counted = (1.0 - e) + (1.0 - e * (1.0 + lam)) + (1.0 - e * (1.0 + lam + lam ** 2 / 2.0))
    return (lam - counted).clip(lower=0.0).where(p1.notna()).fillna(0.0)


def reconcile_win_draw(win, opp):
    """Reconcile two independently-fitted win probabilities into a coherent win/draw/loss.

    win_pred and opp_win_pred are fitted SEPARATELY, so the implied draw (1 - win - opp) is an
    unconstrained residual: when both fits jointly undershoot it balloons, and a fairly one-sided
    match can show a ~37% draw. This clamps the draw into a decisiveness-aware band and returns
    win/opp filling the rest in their existing ratio (relative strength preserved):

        draw in [config.DRAW_FLOOR, config.DRAW_CEIL_EVEN - config.DRAW_CEIL_SLOPE * decisiveness]
        decisiveness = |2r - 1|,  r = win / (win + opp)   (scale-free: 0 even, 1 total mismatch)

    So even matches keep a high draw ceiling (~the 2025-26 league average, 27%) and mismatches a
    lower one. A match whose draw already sits inside the band is returned UNCHANGED (minimum
    intervention). This also subsumes the old sum-to-1 guard: an over-certain pair (draw below the
    floor, sum > 1 included) is pulled to the floor, not to a zero draw. Returns (win, opp); the
    draw stays implicit as 1 - win - opp. Inputs assumed already clipped to [0, 1]."""
    s = win + opp
    r = (win / s.where(s > 0)).fillna(0.5)                 # home's share of the win probability
    dec = (2.0 * r - 1.0).abs()                            # decisiveness, scale-free
    ceil = (config.DRAW_CEIL_EVEN - config.DRAW_CEIL_SLOPE * dec).clip(lower=config.DRAW_FLOOR)
    draw = (1.0 - s).clip(lower=config.DRAW_FLOOR, upper=ceil)
    live = 1.0 - draw
    return live * r, live * (1.0 - r)


def dc_probability_start(rate, p90, sub_minutes, sd, threshold):
    """P(DC >= threshold | starts) as a mixture of a full-90 game and a subbed-off game:
    p90 x P(hit | rate) + (1 - p90) x P(hit | rate x sub_minutes / 90). `rate` is the per-90 rate."""
    full = dc_probability(rate, sd, threshold)
    sub = dc_probability(rate * (float(sub_minutes) / 90.0), sd, threshold)
    p = pd.to_numeric(p90, errors="coerce").fillna(1.0).clip(0.0, 1.0)
    return p * full + (1.0 - p) * sub


def dc_favourite_multiplier(win_prob, position, curve=None):
    """Per-fixture multiplier on the DC rate from the team's win probability (config.DC_FAVOURITE_CURVE):
    1.0 below the start of the curve, linear to the end multiplier at the end win prob, flat beyond.
    Positions without a curve, and rows with no win probability, get 1.0."""
    curve = (getattr(config, "DC_FAVOURITE_CURVE", None) or {}) if curve is None else curve
    w = pd.to_numeric(win_prob, errors="coerce")
    out = pd.Series(1.0, index=w.index)
    for pos, (lo, hi, mult) in curve.items():
        t = ((w - lo) / (hi - lo)).clip(0.0, 1.0)
        out = out.where(position != pos, (1.0 - (1.0 - mult) * t).fillna(1.0))
    return out


def dc_probability(dc90, sd, threshold):
    """P(defensive contribution >= threshold) = 1 - NormCDF(threshold; dc90, sd).

    `sd` is the WITHIN-player match-to-match spread (dc_params.csv: DEF 3.86, MID 3.86 - MID raised from 3.49
    on 2026-10-17: walk-forward 1,679 starts, pred/actual 0.88 -> 0.97, Brier 0.11602 -> 0.11571, best of
    3.49/3.62/3.70/3.86/4.10), measured
    from 90-min games last season (NB 2026-09-21: the DEF figure was measured on the upstream per-gameweek
    column, which wrongly includes recoveries for defenders in 2025-26 GW2-10; on clean data the
    within-player sd is 3.53-3.59, MID 3.62. The walk-forward harness still prefers 3.86/3.70 for DEF -
    a PREDICTIVE spread also carries the uncertainty in the player's rate - so it stays) - NOT the pooled cross-player SD, which is too wide (it double-
    counts how much players differ from each other) and inflated low-DC hit rates ~2x.
    TODO (#2, mean-dependent SD): within-player spread grows with the mean (corr ~0.46), so a single
    fixed sd still slightly overstates the lowest-DC band. Fit sd(mu) or move to a count model
    (Poisson/NB), or replace the whole curve with the measured empirical hit-rate-by-dc90 (#3)."""
    def cdf(x, mu):
        if pd.isna(mu):
            return np.nan
        return 0.5 * (1.0 + erf((x - mu) / (sd * sqrt(2.0))))
    return dc90.map(lambda mu: 1.0 - cdf(threshold, mu))


def saves_tail(p3, p6):
    """Expected save points beyond the 6+ milestone. FPL pays 1 pt per 3 saves with no upper
    limit, but only the 3+ and 6+ probabilities are available (derive_saves emits those two);
    the 9+/12+/... milestones are extrapolated by assuming the milestone probability keeps
    falling at the same ratio r = P(6+)/P(3+):
        tail = P(9+) + P(12+) + ... = P(6+) * r / (1 - r).
    Without it a keeper who makes 9 or 12 saves is credited for only 6. r is clipped below 1
    so a near-flat ladder cannot blow the geometric sum up, and a missing/zero P(3+) gives 0."""
    p3 = p3.fillna(0.0)
    p6 = p6.fillna(0.0)
    r = (p6 / p3.where(p3 > 0)).fillna(0.0).clip(0.0, 0.9)
    return p6 * r / (1.0 - r)


# FPL scoring: goals points per position; the tail-sum P(1+)+P(2+)+P(3+) approximates E[goals]
GOAL_POINTS = {"GK": 10, "DEF": 6, "MID": 5, "FWD": 4}


# FPL: -1 for every 2 goals conceded (GK/DEF), so the expected penalty is 1 x P(2+) + 1 x P(4+)
# (+ P(6+), not priced). The workbook charged 2 per threshold - double the rule - and parity mode
# keeps that; improved mode uses the rule (fixed 2026-09-01, ~0.5 XP per fixture on every GK/DEF).
CONCEDE_POINTS_WORKBOOK = 2.0
CONCEDE_POINTS_FPL = 1.0


def xp_pre(pos, start, s, concede_points=CONCEDE_POINTS_WORKBOOK):
    """Expected points before bonus, as the workbook's AJ2-style formula:
    every component is IFERROR(...,0) so missing stats contribute 0, the appearance 2
    is unconditional, and the whole thing scales by start probability.

    `s` maps stat name -> Series: score1..score3, assist, yellow, clean_sheet,
    concede2, concede4, saves3, saves6, dc_def, dc_mid; improved mode also passes
    assist2, saves_tail, score_tail (goals beyond a hat-trick), concede6 (third -1 at six
    conceded) and dc_fwd (forwards score the 12-threshold DC too - the workbook only modelled DEF/MID).
    `concede_points`: points lost per conceded-goals threshold (2+ and 4+) for GK/DEF -
    CONCEDE_POINTS_FPL (1, the rule) in improved mode, the workbook's 2 for parity.
    """
    def z(x):
        return x.fillna(0.0)

    goals = pd.Series([GOAL_POINTS.get(p, 0) for p in pos], index=pos.index, dtype=float)
    goal_pts = goals * (z(s["score1"]) + z(s["score2"]) + z(s["score3"])
                        + (z(s["score_tail"]) if "score_tail" in s else 0.0))   # 4+ goals (improved)
    # Assists mirror goals: sum 1+ and 2+ so a player's occasional two-assist game counts.
    # 'assist2' is improved-mode only; when it is absent the term is 0, so parity is unchanged.
    assist_pts = 3.0 * (z(s["assist"]) + (z(s["assist2"]) if "assist2" in s else 0.0))
    common = 2.0 + goal_pts + assist_pts - z(s["yellow"])

    is_gk = pos == "GK"
    is_def = pos == "DEF"
    is_mid = pos == "MID"
    is_fwd = pos == "FWD"

    pts = common.copy()
    pts = pts + np.where(is_gk | is_def, 4.0 * z(s["clean_sheet"]), 0.0)
    pts = pts + np.where(is_mid, 1.0 * z(s["clean_sheet"]), 0.0)
    pts = pts - np.where(is_gk | is_def,
                         concede_points * (z(s["concede2"]) + z(s["concede4"])
                                           + (z(s["concede6"]) if "concede6" in s else 0.0)), 0.0)
    pts = pts + np.where(is_gk, z(s["saves3"]) + z(s["saves6"])
                         + (z(s["saves_tail"]) if "saves_tail" in s else 0.0), 0.0)
    pts = pts + np.where(is_def, 2.0 * z(s["dc_def"]), 0.0)
    pts = pts + np.where(is_mid, 2.0 * z(s["dc_mid"]), 0.0)
    if "dc_fwd" in s:
        pts = pts + np.where(is_fwd, 2.0 * z(s["dc_fwd"]), 0.0)

    return start.fillna(0.0) * pts


def bonus_probability(xp):
    b = COEFS["bonus"]
    return (b["intercept"] + b["slope"] * xp).clip(0.0, 1.0)


def xp_with_bonus(xp, bonus):
    return xp + 2.0 * bonus


# Measured per-team bonus by match result, 2025-26 (player_gameweek_stats.csv, 60+ min starters):
# winner 5.62, draw ~3.24, loser 0.78; match mean 6.41, winner's share ~88%. Anchors the odds model.
BONUS_BY_RESULT = {"win": 5.62, "draw": 3.24, "lose": 0.78}


def bonus_points_odds(weight, team, pwin, ploss, reserve=None):
    """Expected bonus POINTS per player, anchored to bookmaker win/draw/loss odds.

    Each team's bonus pot = P(win)*5.62 + P(draw)*3.24 + P(lose)*0.78, distributed within the team
    in proportion to `weight` (a bonus-worthiness score — pass XP above the appearance floor, so a
    goalscorer takes most and a player who merely appears ~0). Replaces the flat linear P(bonus)
    uplift, which under-allocated total bonus ~2.2x and, being a straight line, handed fodder bonus
    while starving the elite. `reserve`: bonus already promised per row outside the share (the
    keepers' flat expectation, config.BONUS_GK_PER_START) - summed per team and taken off its pot,
    while those rows carry zero weight. All args are aligned Series over every player.
    """
    pwin = pwin.fillna(0.0).clip(0.0, 1.0)
    ploss = ploss.fillna(0.0).clip(0.0, 1.0)
    pdraw = (1.0 - pwin - ploss).clip(0.0, 1.0)
    pot = pwin * BONUS_BY_RESULT["win"] + pdraw * BONUS_BY_RESULT["draw"] + ploss * BONUS_BY_RESULT["lose"]
    if reserve is not None:
        pot = (pot - reserve.fillna(0.0).groupby(team).transform("sum")).clip(lower=0.0)
    w = weight.clip(lower=0.0)
    denom = w.groupby(team).transform("sum")
    share = (w / denom).where(denom > 0, 0.0)
    return pot * share
