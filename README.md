# FPL Pipeline

Bookmaker odds plus FPL data go in. Out come expected points (XP) per player for the next 17 fixtures
(`config.HORIZON`), which feed a PuLP transfer optimiser. Every stage is a DataFrame snapshotted to `outputs/`.
The old Excel workbook is retired. `docs/PIPELINE_MAP.md` records how it was replicated.

**Always run with the repo venv:** `env\Scripts\python ...`. It has lightgbm and PuLP, and a `--gw` run
hard-fails if the projection models can't load.

Other docs:

| Doc | What it's for |
|---|---|
| `docs/TODO.md` | Open work and scheduled re-checks |
| `docs/STARTING_LINEUPS_INITIAL_SWEEP.md` | Lineup sweep log |
| `inputs/curation_sources.md` | How to set start probabilities, and the source panel |
| `inputs/league_state_2026-27.md` | Managers and stale-source traps |
| `docs/SOURCE_ACCURACY_CAPTURE.md` | Predicted-XI ledger |
| `docs/CHIP_STRATEGY.md` | Chip plan |
| `docs/archive/` | Old sweeps, the full August league research, and this README before its 2026-12-14 rewrite |

---

## Weekly routine (N = the upcoming gameweek)

```
git -C fpl_data/FPL-Core-Insights pull                 # 1. latest FPL data
env\Scripts\python tools/roll_gameweek.py --gw N       # 2. FIRST: roll the window, seed synthetic F1, shift + sync lineups
env\Scripts\python tools/betway.py                     # 3. real odds (re-run as markets open)
env\Scripts\python tools/ladbrokes_cards.py            # 4. booking odds (or tools/bet365_cards.py --input FILE)
env\Scripts\python tools/odds_status.py                # 5. real vs synthetic per market + fixture check
#                                                        6. curate inputs/starting_lineups.csv (team-news sweeps)
#                                                        7. optional: inputs/team_views.csv, inputs/fixture_risk.csv
env\Scripts\python -m fpl_pipeline.run                 # 8. projections during the week (archives nothing)
env\Scripts\python -m fpl_pipeline.run --gw N          # 9. at the deadline: project + archive
env\Scripts\python tools/chip_history.py --gw N --free-transfers <FT> --bank <BANK> --radar   # 10.
env\Scripts\python optimisation.py                     # 11. transfer advice (Tyrone runs this)
```

### Rolling and odds

- **Roll first, as one command.** `roll_gameweek.py` runs four steps:
  1. `build_fixtures.py` shifts the window.
  2. `build_synthetic_gw.py` carries the master's F2 projection onto the new F1, stamped synthetic.
  3. It shifts `starting_lineups.csv` (F2→F1 … F8→F7).
  4. `sync_lineups_roster.py` adds new signings at 0, drops players who've left and re-keys names.

  It refuses to run if the window already starts at GW N (`--force` overrides that). Never hand-edit
  `fixtures.csv` or shift the master yourself: the synthetic-seed guard checks that master F2 = GW N.
- **Betway overrides synthetic match by match.**
  - A player Betway leaves out of a priced match goes to NA.
  - Unpriced matches stay synthetic.
  - Assist is priced late. Until it's real, F1 assist comes from the trailing-median factor of the
    real-odds weeks.
  - Betway has no saves market, so keeper saves are always modelled.
  - A past-GW fixture still listed gets dropped with `--skip-fixture "TERM"`. Use Betway's own label,
    because it adds "FC" to some clubs.
- **Outrights** (title, top-6, relegation) only matter if they moved a lot. Refresh them with
  `tools/betway_outrights.py`, which also archives the full board to `historical_outright_odds.csv`.
- **Bookings:** `ladbrokes_cards.py` fetches live and fills the players it didn't capture in a complete
  match with that match's longest odds. Incomplete matches stay synthetic. Possible misspellings print
  loudly and go to `outputs/card_unmatched.csv`.

### Lineups (`inputs/starting_lineups.csv`, F1–F8)

- **What the number means:** each value is the chance the player is **named in the starting XI**, not
  the chance he plays some minutes.
- **F1** is a firm call:
  - nailed starter: 1.0
  - bench: 0.0
  - genuine contests: calibrated splits (e.g. 0.6 / 0.4)
  - capped at FPL's availability flag (75% → ≤ 0.75; out, suspended or ineligible → 0)
- **F2–F8** shade only for a named reason, such as a return ramp, a returning rival or a ban. There is no
  generic decay, because the optimiser's fixture weights already discount the future.
- **Team sums:** F1 sums to exactly 11. F2–F8 sum to 11 or a little above, never below.
- **Players who have left the club** are zeroed in F1–F8.
- **Role changes** carry into F2–F8 in the same edit.
- **Where these rules live:** full rules and the source panel are in `inputs/curation_sources.md`. Every
  sweep gets a dated entry in `docs/STARTING_LINEUPS_INITIAL_SWEEP.md`.
- **The run checks the file for you.** Its curation block flags:
  - any value above the FPL availability cap
  - any team-sum problem

  Its name-reconciliation block lists lineup or odds names that failed to join. Add verified ones to
  `inputs/name_mappings.csv`, and never apply its suggestions automatically.

### Deadline, chips, transfers

- **`run --gw N`** archives:
  - match odds
  - player history (`historical_player_data.csv`)
  - raw real prices (`inputs/raw_odds/<season>/GW<NN>/`)

  It also rebuilds `fallback_factors.csv` from the last 10 real weeks. It's gated by the provenance
  manifest: nothing is archived if the manifest's gameweek ≠ N, and markets that are still synthetic
  are written as NaN. Re-running replaces that gameweek's rows rather than adding new ones.
  `--force-archive` overrides the gate.
- **Chip history:** the chip log needs your real free transfers and bank. The defaults (1 FT, £0) are
  only right when they match. The command upserts that GW's row in `inputs/chip_history.csv` and prints
  the forward chip radar.
- **After transfers:**
  - record the squad in the `GW{N}` column of `inputs/gw_teams.csv`
  - record the price paid in `inputs/purchase_prices.csv`, since FPL sell price = purchase + half the
    rise, rounded down to £0.1m
- **Source ledger** (`tools/source_history.py`):
  - at the deadline: `--capture-csv FILE --gw N` (FFS, RotoWire and FFP XIs), then `--seed-ours --gw N`
  - after the GW: `--score --gw N`
  - capture RotoWire while it still says "Predicted"
- **Mini-league:** `tools/league_differentials.py --league ID --xp`. Run it with no arguments to list
  your leagues.

- **Lineup edits:** `tools/lineups.py apply SETS.py` (preview; add `--apply` to write) and
  `tools/lineups.py check` (team sums, FPL flag caps, stuck rows). The roll runs the check too.

---

## What the model does now

Settings are in `fpl_pipeline/config.py`. Only the live behaviour is listed; the history is in git and
`docs/archive/`.

### Odds → probabilities (`markets.py`)

- **Removing the bookmaker margin:**
  - players: `MARGIN_PLAYER` 1.05
  - cards: `MARGIN_CARD` 1.10
  - win/draw/win: `MARGIN_WDW` 1.03, three-way when draw odds exist
  - outrights: `MARGIN_SEASON` 1.08
- **Longshot calibration** shrinks the long goal prices that are overstated (`LONGSHOT_CALIBRATION`,
  floor `LONGSHOT_FLOOR`). Assists use a lighter curve (`LONGSHOT_CALIBRATION_ASSIST`). Archived weeks
  are re-expressed under today's assist curve via `ASSIST_CURVE_REGIMES`, so add a row whenever that
  curve changes. Scraped CSVs stay raw.
- **Braces:** P(2+ goals) = `BRACE_CURVE` (0.75, 1.05) off the anytime chance when there's no real 2+
  price. Real 2+ prices run about 2× actual. Re-check ~GW19.
- **Yellow cards** are scaled by `YELLOW_CALIBRATION` 0.85.
- **Man City season odds:** `inputs/season_odds_corrections.csv` overrides City's relegation (750),
  title (7.7) and top-6 (1.04) prices, because the market prices the punishment risk from the
  115-charges case. Remove all three when the verdict lands.

### Fixtures and team strength

- **Win probabilities beyond the priced weeks** come from a rolling rating (`USE_ROLLING_RATING`,
  `fpl_pipeline/rating.py`):
  - What it serves: F3+ win and opponent-win probabilities, plus F2 when Betway hasn't priced F2.
  - Inputs: football-data closing prices (`fpl_data/football_data/E0_*.csv`, refreshed daily).
  - Weighting: half-life 30 days (`RATING_HALFLIFE_DAYS`); promoted sides start at the prior season's
    bottom-three level.
  - Probability maps: `fpl_pipeline/data/rating_maps.json`. Re-fit with `tools/fit_rating_maps.py` after
    each season.
  - Fallback: the season-outrights model.
- **Draw clamp:** the implied draw is kept within `DRAW_FLOOR` and `DRAW_CEIL_EVEN`/`DRAW_CEIL_SLOPE`.
- **Team views** (`inputs/team_views.csv`): your goals-per-game nudge per team.
  - Only rows for the current F1 gameweek apply.
  - Full strength on the rating-served weeks; `TEAM_VIEW_MARKET_WEIGHT` 0.5 on the priced weeks.
  - Never archived.
  - Carry them forward each week deliberately.
- **Fixture risk** (`inputs/fixture_risk.csv`, `USE_FIXTURE_RISK`) is the chance a current-GW match is
  played, e.g. weather.
  - It scales that match's F1 XP; the master also keeps `F1 XP Raw`, unscaled.
  - The optimiser picks the XI and captain on the raw value and the squad on the adjusted one.
  - The archive is unscaled.
  - Postponement wind needs AMBER, not yellow.

### Player projections (`players.py`)

- **F1/F2 come from real odds.** F3+ (and an unpriced F2) are each player's factor × a baseline built
  from the predicted win probability. Factors are trailing medians of real archived weeks
  (`MEDIAN_FACTOR_STATS`).
- **Projection models** (LightGBM, `USE_PROJECTION_MODEL`; they serve only on `--gw` runs):
  - Defensive stats (clean sheet, concede 2+, 3+ saves): served at `DEFENSIVE_MODEL_WEIGHT` 0.90 on
    F2–F8.
  - Attacking stacks (`PROJECTION_STACK`): goals 0.75, yellows 0.90 (yellows only once the season has 6
    real weeks, `PROJECTION_STACK_MIN_WEEKS`).
  - Assists stay on factor × baseline.
  - The F1 blend is off (`PROJECTION_BLEND = {}`, since 2026-10-23; it lost on ranking).
  - Retrain every few gameweeks (schedule in `docs/TODO.md`): `tools/build_training_data.py` →
    `tools/save_projection_models.py`, then re-check the served weights.
- **Keeper saves** have no bookmaker price. F1 carries the model's F2 forecast for that week, and F2+ is
  GBM-served.
- **Bonus** (`BONUS_ODDS_MODEL`):
  - Each team's pot comes from its win/draw/loss chances.
  - Keepers get a flat `BONUS_GK_PER_START` 0.32 per start.
  - Outfielders share the rest by XP above the appearance floor × `BONUS_POSITION_WEIGHT` (FWD 1.0 /
    MID 0.61 / DEF 0.56).

### DefCon (`ingest.load_defensive_contributions` + `players.py`)

- **Rate:** FPL's `defensive_contribution_per_90` this season (weighted `DC_CURRENT_SEASON_WEIGHT` 2×),
  blended with last season.
  - Last season's weight is capped at `DC_PRIOR_CAP_MINUTES` 1710 (19 matches).
  - Players who changed clubs count last season at `DC_MOVER_PRIOR_WEIGHT` 0.5.
  - Promoted or foreign players get a face-value prior from `inputs/external_dc_prior.csv`
    (`tools/build_dc_prior.py`).
- **Neutralised for fixture mix** (`DC_NEUTRALISE_FIXTURE_MIX`): each season's rate is divided by the
  team's average favourite multiplier before blending.
- **Shrinkage** toward the position average: `DC_SHRINK_NINETIES` 4. Anything under
  `DC_SHRINK_MIN_NINETIES` 0.65 counts as zero evidence.
- **Per-fixture multipliers** on the rate:
  - Heavy-favourite discount (`DC_FAVOURITE_CURVE`, win-probability start → end → multiplier):
    DEF 0.50 → 0.85 → 0.65; MID 0.55 → 0.85 → 0.91.
  - Opponent effect, **on since 2026-12-13** (`DC_OPPONENT_STRENGTH` DEF 0.75 / MID 0.5): the index is
    this season's DefCon conceded per team, shrunk with 6 matches (`DC_OPPONENT_SHRINK_MATCHES`). FWD has
    no opponent effect.
- **Minutes:** a start is a mixture: p90 × P(hit | rate) + (1 − p90) × P(hit | rate × sub minutes / 90)
  (`DC_MINUTES_PER_START`, `DC_FULL90_POSITION_AVG`, `DC_SUB_MINUTES`).
- **Probability:** normal with the sd from `inputs/dc_params.csv`. Thresholds: DEF 10; MID/FWD 12.
- **Testing:** use `tools/dc_backtest.py` (as-of rebuild) or `tools/dc_threeseason_build.py` +
  `_eval.py` (2024-25 to 2026-27), never the archive.
  - Rejected so far: minutes pattern, possession, GBMs, negative binomial.
  - Re-check at season end, including defenders-only for the opponent effect.
  - **Data gotcha:** FPL-Core-Insights 2025-26 GW2–10 defender per-GW DefCon wrongly includes
    recoveries. Use tackles + CBI there. The per_90 field the model reads is clean.

---

## Optimiser (`optimisation.py`)

Edit the arguments in `_live_run()` at the bottom and run the file. The module is import-safe, so tools
can import it.

| Setting | Live value | Notes |
|---|---|---|
| `max_transfers` | 1 | Cap only, no hit modelling. Set 15 for a wildcard rebuild (`wildcard_f1=True` plans BB/TC off F1). |
| `additional_budget` | money in the bank | |
| `num_fixtures` | 10 | |
| Fixture weights | `ownership_weights` × `reliability_weights` | Ownership = can I still fix it (0.92 per week). Reliability is measured in points (`tools/reliability_check.py`, 2026-12-10: F8 0.563). The copies in `chip_history`, `league_differentials` and the two call sites must stay in sync. |
| `bench_slot_weights` | (0.25, 0.05, 0.01) | Autosub insurance by sub order. Re-tested 2026-12-13 with `tools/rotation_replay.py` (rotating vs fixed XI: dead heat). |
| `gk_bench_weights` | [0.05] per fixture | Bench Boost week: `[(1,1,1)] + [(0.25,0.05,0.01)]*k` and gk `[1.0] + ...` |
| `min_f1_gain` / `min_total_gain` / `min_remaining_gain` | 0.1 / 1.0 / 1.0 | Only transfer if the gains clear these, else hold. The gate compares XP only (chip and value terms excluded). `tools/chip_history.py` uses the same three values by default (`--min-f1-gain` was 0.5 until 2026-12-19); keep the two in step. |
| `vice_captain_cover` | on | Armband = captain XP + P(captain plays 0 min) × best other starter, with P(0 min) = max(0.03, 0.43 × (1 − start)). |
| `bank_lookahead_gws` | off | ≥ 2 runs the bank-vs-move timing plan (a min-gain gate per step, and `min_rebuy_gap` 4 blocks sell-then-rebuy). |
| `plan_bench_boost` / `plan_triple_captain` | off | Co-optimise a chip week, timed on raw XP. |
| `tie_breaker="ownership"` + `tie_break_mode` + `xp_tolerance` + `ownership_league` | off | Among squads within `xp_tolerance` of the best, prefer low-owned (`differential`) or high-owned (`template`) players, counted over the whole squad. `ownership_league=ID` uses that mini-league's ownership from `tools/league_differentials.py`'s cache (run it first); None = global FPL. |
| `max_defensive_players_per_team` | 3 | GK + DEF cap per club |
| `force_include_players` / `force_exclude_players` | | |
| Tie-break options | | `tie_breaker`, `tie_break_mode`, `xp_tolerance` (ownership tie-break, squad only) |

The fielded XI, bench order and captain are always picked by pure XP per fixture. A bench line shows
whether the player would start at 100% fitness, and whom he'd replace.

**Safety checks:**
- Squad names are resolved strictly; anything ambiguous or missing stops the run.
- An owned player missing from the pool is a hard error.
- NaN XP counts as 0.
- Solver: CBC, `gapRel` 0.002 for chip runs.

**Known gaps** (in `docs/TODO.md`): double-gameweek handling, bench double-counted in BB weeks, the
top-40 vice-cover pool, and generic filler ignoring club caps.

---

## Files

### inputs/ (you or Claude edit these)

| File | Notes |
|---|---|
| `starting_lineups.csv` | Curated start probabilities F1–F8; the pipeline's only start-probability input |
| `gw_teams.csv`, `purchase_prices.csv` | Squad per GW; prices paid (drive sell prices) |
| `name_mappings.csv` | Raw → canonical names for the roster, odds and lineups. Never add a reversed row. |
| `card_name_mappings.csv` | Name map for the card scrapers |
| `roster_overrides.csv` | Patch name → team while the FPL mirror lags a transfer; delete the row once it catches up |
| `title_odds.csv`, `top6_odds.csv`, `relegation_odds.csv` | Outrights (`betway_outrights.py`) |
| `season_odds_corrections.csv` | Man City overrides (see above) |
| `team_views.csv`, `fixture_risk.csv` | Optional weekly nudges (current GW rows only) |
| `dc_params.csv` | DefCon sd and threshold per position |
| `external_dc_prior.csv` | Face-value DefCon priors for promoted and foreign players |
| `season_fixtures.csv` | Full season list; `fixtures.csv` is generated from it |
| `odds_reference.csv` | Store of de-vigged sharp and soft odds (benchmark only; nothing reads it) |

### Pipeline-written (never edit)

| File | Notes |
|---|---|
| `inputs/fixtures.csv` | `build_fixtures.py` (via the roll) |
| `inputs/historical_player_data.csv`, `inputs/historical_fixture_odds.csv`, `inputs/raw_odds/` | `--gw` archives |
| `inputs/fallback_factors.csv` | Rebuilt from the archive on each `--gw` run |
| `inputs/chip_history.csv` | `tools/chip_history.py` |
| `inputs/historical_outright_odds.csv` | `betway_outrights.py` |
| `inputs/source_history/predicted_xis.csv` | `tools/source_history.py` |
| `odds/*.csv`, `odds/_provenance.json` | Scrapers and the roll; check state with `odds_status.py` |
| `outputs/` | Regenerated every run. `players_master.csv` is what the optimiser reads; `data_checks.csv` holds curation issues; `models/` holds the GBMs. |

---

## Tools

**Weekly:** `roll_gameweek.py`, `betway.py`, `betway_outrights.py`, `ladbrokes_cards.py`,
`bet365_cards.py`, `odds_status.py`, `lineups.py` (check / apply sweep edits), `injury_check.py`,
`sync_lineups_roster.py`, `chip_history.py`,
`source_history.py`, `league_differentials.py`.

**Planning:**

| Tool | What it does |
|---|---|
| `fixture_outlook.py` | Long-horizon fixture difficulty for wildcard and chip windows |
| `fixture_horizon.py` | First-half fixture projections |
| `transfer_bank_check.py` | Use or bank a free transfer |
| `price_change_analysis.py` | Tie-breaker only |
| `eleven_or_bust.py` | "11 or Bust" side game |

**Refits and measurement (re-run on schedule, see `docs/TODO.md`):**

| Tool | What it does |
|---|---|
| `build_training_data.py`, `save_projection_models.py`, `validate_serving.py`, `walkforward_projection.py` | Projection models |
| `fit_rating_maps.py`, `rolling_rating.py`, `rating_backtest.py`, `rating_gbm_check.py`, `rating_crosscheck.py` | Team rating |
| `reliability_check.py` | Optimiser reliability weights |
| `mid_goal_trim_check.py` | Midfielder goal trim (`MID_GOAL_TRIM`): still needed, and how big? Every ~5 gameweeks |
| `bonus_check.py` | Bonus model |
| `calibration.py` | Longshots |
| `dc_backtest.py`, `dc_threeseason_build.py`, `dc_threeseason_eval.py`, `dc_opp_prior_test.py`, `dc_gate_backtest.py`, `dc_estimator_backtest.py` | DefCon |
| `rotation_replay.py`, `bench_blank_split.py` | Bench weights |
| `backtest_projections.py` | Projections vs odds |
| `refit_coefficients.py` | Regressions; holdout-gated, so never use `--force` |

**Pre-season or rare:**

| Tool | What it does |
|---|---|
| `build_preseason_data.py` | Pre-season bootstrap |
| `build_synthetic_gw.py`, `build_fixtures.py` | Called by the roll |
| `backfill_raw_odds.py` | Rebuild raw prices, every market, for archived weeks before scraping began (`--season 2025-2026` too) |
| `build_odds_history.py` | All odds side by side: raw price, chance saved at the time, chance under today's correction -> `inputs/odds_history.csv`; automatic on `--gw` runs, run by hand after an odds-curve change |
| `build_dc_prior.py` | External DefCon priors |
| `build_team_ratings.py` | Team ratings |

**Research record** (conclusions in memory, TODO and the tool docstrings): `assist_walkforward.py`,
`goal_assist_edge.py`, `odds_gbm_edge.py`, `saves_history_test.py`, `saves_archive_compare.py`, `defcon_vs_odds.py`, `factor_experiment.py`, `fit_margin_power.py`,
`margin_goals.py`, `margin_structure.py`, `fit_win_blend.py`, `win_model_experiment.py`,
`train_projection_model.py`, `team_gw_odds_table.py`, `seed_gw1_sources.py`.

Standalone name audit: `env\Scripts\python -m fpl_pipeline.reconcile`.

---

## Season rollover

1. Pull FPL-Core-Insights and set `SEASON` in `config.py`.
2. Load the new `season_fixtures.csv`.
3. Rewrite the outright CSVs for the new 20 teams.
4. Reset `gw_teams.csv` and `purchase_prices.csv`.
5. Review `season_odds_corrections.csv` and `inputs/league_state_*.md`.
6. Pre-season: `tools/build_preseason_data.py` (estimated lineups, synthetic GW1/GW2 odds, factor
   rebuild). Never run `--gw` archives until player markets are real.
7. Re-fit `tools/fit_rating_maps.py` with the finished season, and the DefCon `dc_params.csv`
   (`fpl_data/calculate_standard_deviations.py`).
8. Archives are keyed by season, so nothing collides.

## Architecture

`fpl_pipeline/` modules in pipeline order:

1. `config`
2. `ingest` (FPL data, DefCon, odds; tolerant of Excel re-saves)
3. `names`
4. `markets`
5. `team_model` + `rating`
6. `model` (baselines, curves, scoring)
7. `team_views` / `fixture_risk`
8. `players` (the master build)
9. `projection_serving`
10. `curation_check` / `reconcile`
11. `history` (archive upserts)
12. `run`

`fpl_challenge/` is a separate side project (FPL Challenge picks; see its README).

## Tests

`env\Scripts\python -m pytest` (the venv has pytest and PuLP, so the optimiser tests run). The tests read
a frozen snapshot in `tests/data/`, so they pass regardless of season or scrapes.
