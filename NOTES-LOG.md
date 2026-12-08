# NOTES-LOG

Dated history for this project (created 2026-11-18 with CLAUDE.md; earlier history is in `git log`).
Append new dated entries at the END; do not add them to CLAUDE.md. Grep this file before re-fixing something.

## 2026-11-26 Best bet row on upcoming games
- Each game card now has a "Best bet" row and each day has a "Strongest" quick list (links jump to the card). Logic is in `bestBet()` in `docs/index.html`.
- Win: model favourite at 60%+ = Lean, 65%+ = Strong (backtest 65%+ bin won ~70%).
- Over/Under: `sgp_slate.py` now writes `p_over55` / `p_over65` per game into `sgp.json` (the JS falls back to the leg probabilities in the plays until a run writes these). The simulator averages more goals than history, so compare against the slate median of P(over 5.5), not the historical rate. A gap of 4+ points = Lean, 6+ = Strong; matching matchup history (quadrant chips) moves it up a step and history pointing the other way moves it down one; a starred history result alone gives a Lean. Show 6.5 for an over (5.5 for an under) only at 55%+.
- Parlay: the most likely lift >= 1.25 play that includes the best-bet legs, with no leg against them.
- Caveat: totals and the parlay hint have no backtest or odds behind them; the cutoffs (4/6 pts, 55%) are priors. Worth grading against results once a few weeks of picks exist.

## 2026-11-26 Win-model recalibration tested and rejected
- Tried two fixes for the 55-65% overconfidence seen last season: (a) 50/50 blend of sigmoid + bounded isotonic, (b) logit shrink toward 50% (temperature t = 0.6-0.9). Both were tested out of sample: trained on earlier seasons, scored on last season (1,312 games) and this season to Nov 25 (399 games).
- (a) Log loss 0.6802 -> 0.6795 last season, worse this season, and it flipped 26 picks (its comment claimed picks were unchanged). Discarded.
- (b) Best last season was t=0.75 (0.6802 -> 0.6789, within noise). This season every t was worse (t=1 0.6622, t=0.8 0.6646), and the model is slightly *under*-confident this season (60-65% picks won 62.5%, 65%+ won 73%). A uniform shrink also makes the 65%+ bucket underconfident.
- Decision: keep the plain sigmoid. Revisit only if the live 55-65% bucket stays overconfident over a full season.
- Local `update_data.py` inside the Claude sandbox: the ~130 MB MoneyPuck `all_teams.csv` gets cut off at 128.6 MB every retry (proxy limit); run it unsandboxed.

## 2026-11-29 Recent results added, parlay calibration refit
- Refreshed data through 2026-11-28 (427 games this season). The win model already refits on every workflow run, so nothing to change there. Backtest this season: 60.7% picks right, log loss 0.6624 (home-ice baseline 0.6934). Plain sigmoid kept, per the 2026-11-26 decision.
- Parlay calibration (`sgp_calibration.json`) refit on 1,739 games (was 1,477, last fit 2026-10-23, i.e. 167 games from this season). Factors moved by 0.01-0.02. On this season's games the calibrated Brier stays flat (0.09118 -> 0.09120).
- Order matters: run `backtest.py` BEFORE `sgp_validate.py`. Validate reads `backtest_predictions.csv`, and a stale file quietly drops recent games (the first try here fit only 1,479 games).
- Live record check (frozen `prediction_log.csv`, 291 graded games): 60%+ picks won 73 of 115 against 76.3 expected (within 1 SD). Over the last two weeks, 60%+ picks won 24 of 44 against 29.6 expected (about 1.8 SD low). Worth watching, not yet a reason to change anything.
- Game-total overs: since 2026-11-26, the 28 logged games averaged P(over 5.5) of 0.60, but only 46% went over in regulation (5.82 regulation goals against 6.25 simulated). This confirms the known simulator scoring bias: the raw P(over) is not a true probability. Candidate fix: scale the simulator's scoring so the slate average matches the league's regulation average.

## 2026-11-29 Over-scoring "bias" checked: not real; the totals have no skill
- Correction to the entry above: the 28-game gap (0.60 predicted vs 46% overs) was noise, and it also compared regulation-only goals with a simulated total that includes OT goals. Over 1,739 validated games (`sgp_validation_legs.csv.gz`), P(over 5.5) averages 0.572 against 0.573 actual (this season 0.586 vs 0.588). Over 6.5 is slightly *under*-predicted (0.40 vs 0.43 last season, 0.42 vs 0.46 this season). Scaling scoring down would make it worse, so no change was made.
- The real issue: game-to-game differences in P(over) carry about no signal. Out of sample log loss for over 5.5: simulator 0.6849 / 0.6783 (last season / this season), and a flat "same chance every game" baseline 0.6824 / 0.6776. Shrinking team goal rates toward league average (s = 0.75, 0.5, 0.25, 0) moved it by 0.002 at most, never clearly past the baseline. Not applied. Test script: rates from `Store.team_rates`, goal part of `simulate()` only.
- Consequence: the dashboard's Over/Under best-bet (P(over 5.5) vs slate median, 4/6-pt gaps) rests on a signal the backtest can't find. Decision pending with Tom.

## 2026-11-29 Over/Under best bets removed; weekly recalibration workflow
- Tom's call: take Over/Under off the best-bet row, keep tracking it, and bring it back only if it shows predictive value. `SHOW_TOTALS=false` in `docs/index.html` turns off the totals candidate (code kept). The parlay hint now keys only off the win pick. Parlay plays can still contain total legs: their correlation lift is validated, which is a separate question from the totals' level skill. The quadrant history chips are unchanged.
- Tracking: `sgp_slate.py` still writes `p_over55`/`p_over65`, and `review.py` still logs them pre-game in `log/sgp/`. `totals_check.py` scores the backtest (`sgp_validation_legs.csv.gz`) and the live log against a flat prior-season over rate. Signal rule per line: log loss at least 0.002 better than flat in both last season and this season (300+ games), AND pooled AUC z >= 2. Today: Over 5.5 AUC 0.515 (z 1.05), Over 6.5 AUC 0.518 (z 1.31), so no signal. A plain "beats flat in both seasons" rule passed today on a 0.0002 gain, which is why the margin and AUC test were added.
- `weekly.yml` (Mondays 14:37 UTC, shares the daily concurrency group): refresh -> backtest -> lineups (cached per season in Actions) -> validate -> calibrate -> totals check. Commits the outputs plus `log/weekly/<date>.md` (the printed backtest, calibration and totals results). Opens a GitHub issue "Game totals now show predictive signal" if the rule passes. Not yet run on GitHub: check the first Monday run (or trigger it manually).

## 2026-11-29 GitHub Actions bumped to Node 24
- Both workflows: checkout v4 -> v7, setup-python v5 -> v7, cache v4 -> v6 (all `using: node24`; GitHub was forcing the Node 20 versions onto Node 24 with a deprecation warning). Breaking changes in between don't touch our inputs: checkout v6+ stores the git credentials in a separate file (pushing still works), v7 blocks fork-PR checkouts on pull_request_target, and setup-python v7 removed `pip-install`.

## 2026-12-05 Review of the three open items: no model changes
- **Live record** (frozen `prediction_log.csv`, 327 graded games to Dec 4): 56.3% right against 59.4% expected, log loss 0.6764 against 0.693 for a constant home rate. Every confidence bucket is within 1.5 SD. The Nov 15-28 dip (102 games, log loss 0.702) has eased since (Nov 29+: 36 games, 0.666). On the same 291 games, live log loss is 0.678 against 0.671 in the backtest. The gap comes from guessing starters (morning starter guesses were right 66% of the time) and from data being a few hours older. Not worth chasing, because the goalie share of the model is small and the frozen log keeps the morning guess anyway.
- **Home ice:** home teams win 51.4% this season (52.2% last season, 54-56% before that), and the model's mean P(home) runs about 2.5-5 points high. A recency-weighted calibration (season weights 0.7/0.5/0.3 per season back), walk-forward over 2025-26 and this season, changed log loss by 0.0001 at most. Not applied.
- **Totals:** besides the weekly `totals_check` (still no signal), tested simpler inputs out of sample for 2024-26: 5v5 xG environment (both teams' rolling xGF + xGA), goals-based environment, and the starting goalies' GSAx. AUC 0.50-0.54. Logistic fits beat a flat rate only in 2024 (by 0.002-0.004) and are flat or worse in 2025 and 2026. Totals stay hidden; no other inputs worth trying for now.
- **Injury K:** live data can't fit it (138 graded games with logged penalties, 51 non-zero; 80% bootstrap range -4x to +3x the current K). Historical fit instead: 1,739 backtest games, missing regulars from `lineups.json`, share = skater shot share over the last 20 games, the same "not yet reflected in the rolling xGF%" discount as `injuries.team_impact`. Implied K = 12 xGF pts per share (95% CI -3 to 28; 2025-26 alone 12, this season 13). The current K = 16 is inside that range (the share definitions differ: shot share here, points/TOI in live). Left at 16. A typical penalty moves a game by well under 1%.

## 2026-12-08 Player form weighting backtest (no model changes yet)
- Question (Tom): should players in a step-change season (McDavid) get more weight on current form? Tested on 2025-26 + 2026-27, top-5 shooters per team who dressed (17,478 player-games), log loss on anytime goal and over 1.5 / 2.5 SOG.
- Inside the simulator: shot-share window 10 or 40 (vs 20), current-season shooting% weighted 2x/4x, shooting prior 40/160, share per game dressed. None helped consistently; window changes and per-game-dressed shares were worse.
- Blending the final leg probability 25% toward the player's own current-season hit rate (rate shrunk to the model with 10 pseudo-games) helped a little in both seasons on all three markets (log loss better by 0.001-0.005). Model underrates anytime goals overall (0.228 vs 0.254 actual).
- Stars (45%+ scoring games, 15+ GP; 460 player-games): model already calibrated on goals (0.328 vs 0.337); the blend overshoots (0.357) and goal log loss is mixed. No case for a star exception.
- Applied the same day: `FORM_WEIGHT=0.25` in `sgp_model.py`; joint probabilities scale with their legs (lift unchanged). Daily workflow now runs `fetch_lineups.py`.
- Trap for future tests: `player_games.csv` only has players with a shot. Use `lineups.json` for who dressed, or zero-shot games vanish and hit rates look inflated.
