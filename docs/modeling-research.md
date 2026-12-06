# Modeling research → pipeline decisions

_Drafted 2026-12-04. Sources: the user's research chat, plus papers checked directly (arXiv 2107.08827,
2010.12508). Each section lists what the source says and what we do about it._

## 0. The strategy (plain language)

Every day:
1. The model gives each team a win probability.
2. Each team's Kalshi contract costs its ask plus fee. Expected value = probability / cost − 1.
3. Rank that day's bets by EV. Take the **top 3** that clear **+2% EV** (at most one side per game).
4. Stake each at **¼ Kelly**, capped at **3% of bankroll**.
5. Every proposal comes with one line of rationale, e.g. *"BOS to win: model 62%, price 55c + 1.7c fee = 56.7c → EV +9.3%, stake $25"*.

### Ranking bets fairly across favorites and longshots (to implement with the betting logic)

EV% = edge ÷ price, so a cheap contract shows a huge EV% for the same edge in points. A model error at an
11¢ contract also looks like ~9% EV per point of error, vs ~1.5% at 65¢.

Worked example (¼ Kelly, Kalshi fee included):

| | Favorite 70% @ 65¢ | Coin flip 55% @ 50¢ | Longshot 15% @ 11¢ |
|---|---|---|---|
| Edge (points) | 3.4 | 3.3 | 3.3 |
| EV % | 5.1 | 6.3 | 28.4 |
| Expected log growth | 0.115% | 0.093% | 0.226% |
| ¼ Kelly stake | 2.55% | 1.68% | 0.94% |

If the probability is right, the longshot really is a good bet; even log growth ranks it first. The risk is
model error in the tails (plus the market's favorite–longshot bias), so the fix goes into the probability:

1. **Shrink toward the consensus:** p_used = p_consensus + w·(p_model − p_consensus), with w fitted on validation.
2. **Filter on edge in points:** p_used − cost ≥ 2 points (not EV%).
3. **Rank by expected log growth at the stake we'd actually place.** The rationale line shows it.
4. **Validate the ranking choice:** compare EV vs growth vs edge/uncertainty on the validation period, by price
   bucket. Check calibration in the tails. Log each variant as a trial. If longshots consistently lose CLV, add a
   price band (e.g. 20¢–85¢).

The consensus price (Polymarket, plus Novig once connected) is a **benchmark** the model must beat, an
**input** the model learns to correct, and a **baseline** rule-based strategy. It is not the strategy itself.
The ML model, trained on box-score and player data, is the strategy. The secondary meta-labeling model is
postponed.

## 0b. Player props (current focus, 2026-12-05)

Benchmark: `sports_betting/props/` and `sb props-backtest`.
- **Model:** for each player and stat (pts, reb, ast, 3pm), the count is negative binomial with mean
  scale × EWM per-minute rate × EWM minutes, built from the player's own earlier games. The scale and
  dispersion are fit by maximum likelihood on the prior two seasons of player-games, refit weekly. All lines
  of a ladder are priced from one distribution, so the probabilities are monotone.
- **Lookahead guards (each is tested):**
  - Player state is attached with an as-of join that excludes exact matches, so a game never sees itself.
  - The entry quote is the last hourly candle that closed at least 60 minutes before tip.
  - Markets listed after the decision time (in-game ladders) are excluded.
  - Each refit uses only player-games that tipped before it.
  - w is fit on validation (2025-26) and then frozen for test (2026-27).
- **Longshot-neutral rule (from §0):**
  - Shrink toward the Kalshi mid. Polymarket prop prices exist (fill tape, below) but cover only
  traded contracts. There is no Novig consensus yet.
  - Require an edge of at least 2 points.
  - Allow one bet per player per game.
  - Rank by expected log growth; take the top 3 at ¼ Kelly.
  - Report results by price bucket.
  - The rules compared against it (EV-ranked, edge-ranked, and the naive EV% filter) are logged to
    `data/backtests/trials_props.csv`.

### Props research and model lineup (2026-12-05)
**Research.** The public evidence is thin. There's practitioner advice and no peer-reviewed study of prop-market
efficiency.
- **Practitioners** agree on the projection stack: minutes first (rotation, blowout risk from the spread), then usage, then
  pace and opponent. Injuries/usage are "the single most actionable edge," but books adjust fast.
  Sources: OddsShopper, *How to make your own NBA projections*; DeucesCracked prop guide.
- **Polymarket** lists over 30 prop markets per game, and props carry its largest trading volume (arXiv 2605.00864).
- **Kalshi** lists props for about 50 players, with each threshold (each rung of the ladder) as its own order book (Front Office Sports; SI review).
- **Sizing many bets at once:** recent work on Kelly sizing for many simultaneous bets finds that, at small edges, sizing each bet
  with Kelly independently is close to the joint optimum (arXiv 2603.26620, 2604.24723). The daily
  count and exposure caps are what matter.

**Our hypotheses for where the edge can be**, given that box-score models alone lose to the market:
1. **Ladder structure.** Thin, far rungs that are priced off the player's own ladder (`ladder`).
2. **Cross-venue consensus.** The same contract on Polymarket vs Kalshi (`poly`). These are separate liquidity pools,
   and nobody arbitrages them fee-free.
   **Data lesson (2026-12-05):** Polymarket's `prices-history` for props is the midpoint of a mostly
   empty book, not a traded price. Example: Adebayo 18.5 points, 2026-11-29. The history showed 0.33,
   but every pre-tip fill printed at 0.56, against Kalshi's ≈0.53. Using it made `poly` lose badly
   (mean 0.34 vs Kalshi mid 0.48 and hit rate 0.48). The `poly` price now comes from the fill tape:
   data-api v2 `/trades`, stored as 5-minute candles (`interval_min=5`), using the VWAP of the last
   bucket that closed before the decision. Prop fills cluster in the final hour before tip.
3. **Learned corrections to the market** from where the models disagree with it, plus market microstructure:
   spread, quote age, and price level (`anchored`, `hgb`).
4. **Decision timing.** Results so far: Kalshi lists props on game day only. 6 hours before tip is slightly less
   sharp than 60 minutes before.
5. **Information timing (not yet testable).** Injury and lineup news vs quote updates, from the 5-minute snapshots.
6. **Maker vs taker (not yet testable).** Posting limit orders avoids the taker fee and earns the spread, but
   backtesting needs fills that hourly candles can't show.

**Allocation variants** are logged per model in `data/backtests/trials_props_v2.csv`, with the git commit:
- growth-ranked top 3 (the §0 rule)
- growth-ranked top 10 at 20% daily exposure
- growth top 3 restricted to contracts priced 20–85¢
- edge-ranked
- the naive EV% rule

## 1. Objective: maximize bankroll growth, but train on calibration

There are three layers, and each is optimized separately:

| Layer | Optimize | Why |
|---|---|---|
| Prediction | Log loss / Brier score (calibration), never accuracy, never backtest profit | Profit is a noisy target, so tuning on it fits luck. Walsh & Joshi (2024, NBA) found calibration-selected models had +34.7% average ROI vs −35.2% for accuracy-selected ones. |
| Decision | Bet only if p × payout − 1 − fees ≥ a minimum edge | This is where EV comes in. |
| Sizing | Fractional Kelly, adapted for uncertainty and correlated bets | Kelly maximizes long-run log wealth. Uhrín et al. (2021) found an adaptive fractional Kelly works best across horse racing, basketball and soccer, and that extra risk controls are needed because the formal strategies assume you know the true probabilities. |

**Status:** the pipeline already follows this structure. Gaps: calibration (expected calibration error) isn't reported yet, and the Kelly fraction isn't yet adjusted for uncertainty.

## 2. Edge vs the market, not accuracy

- **First backtest (2026-12-04):** our best team-only model has log loss 0.603 vs Kalshi's 0.581 on the same 1,402 games. A model that is worse than the market *and* closely correlated with it (0.90) has nothing to exploit. Its disagreements are just its errors.
- **Hubáček & Šír, "Beating the market with a bad predictive model"** (arXiv 2010.12508): train with a penalty on correlation with the market's implied probability. A model that is worse at prediction but decorrelated from the market can still find systematic profit.
  - **→ Plan:** add model kind `decorr`: logistic loss + γ·corr(p, p_market), with γ tuned on a validation period.
- **Hubáček, Šourek & Železný (2019), "Exploiting sports-betting market using machine learning":** the earlier applied version of the same idea.
- **Market-anchored model:** predict the adjustment to the market's probability (the market as a prior) rather than predicting from scratch.

## 3. Rule-based strategies (no forecasting model)

- **Buchdahl, "Wisdom of the (Pinnacle) Crowd":** remove the vig from Pinnacle's price to get a fair price, then bet any venue offering better than that.
  - **→ Plan:** compare the de-vigged sharp price with the Kalshi ask, net of fees.
- **Kaunitz et al., "Beating the bookies with their own numbers":** bet when a book's odds beat the consensus implied probability by a margin. They were limited by bookmakers within months.
  - Exchanges (Kalshi, Polymarket, Novig) don't limit winning accounts, which is a structural advantage for us. The cost is fees.
- **⚠ Parity issue:** ESPN gives us historical Pinnacle lines, but its live feed has only DraftKings. A Pinnacle-based live strategy needs a live sharp-price source. Options: a paid odds API, or Polymarket/Novig prices as the consensus. **Decision pending.**

## 4. Ideas from *Advances in Financial Machine Learning* (López de Prado)

| AFML concept | How it applies here | Plan |
|---|---|---|
| Walk-forward / purged CV with embargo | Game outcomes don't overlap in time, but rolling features and playoff series link nearby games | Walk-forward already. Add an embargo (skip N days after each training cutoff) and **combinatorial purged CV by season** for distributions, not single paths. |
| Probability of Backtest Overfitting (Bailey, Borwein, López de Prado & Zhu) | We will try many models, thresholds and Kelly fractions | Log every trial. Compute PBO with combinatorially symmetric CV over seasons. |
| Deflated Sharpe Ratio (Bailey & López de Prado) | Betting returns are very skewed (longshots) and we run many trials | Report a deflated Sharpe for each strategy, using the number of trials from the ledger. |
| Feature importance: MDI / MDA / SFI, clustered MDA | Many correlated rating features (net/ortg/drtg × windows) | Permutation importance on out-of-sample folds (MDA), single-feature importance (SFI) and clustered MDA. Drop features that don't help out of sample. |
| Meta-labeling | Primary signal = rule (sharp vs Kalshi gap) or model side. A secondary classifier predicts "is this bet profitable / beats the close?" | Model kind `meta`. Its output scales stake size. |
| Bet sizing from predicted probabilities | Convert the meta-model's confidence into a stake, discounting for concurrent bets | Kelly × meta-confidence, with nightly exposure caps (already). Plan: correlation-aware caps for bets on the same game or team. |
| Sample weights (time decay) | The league has changed (3-point era, pace, load management) | Add time-decay sample weights as a hyperparameter, tuned on validation. |
| Trial accounting / research ledger | Avoid selection bias | `data/backtests/*/config.json` already. Plan: a `trials` ledger that DSR/PBO read from. |

## 5. Validation hygiene (decided)

1. Split time into three parts: **train** (fit), **validation** (choose model and hyperparameters, including γ, edge threshold, Kelly fraction and decay) and **test** (final report). The test seasons are never used for selection.
2. Primary success metric: **closing line value on out-of-sample bets** (much lower variance than ROI), plus log loss vs the market.
3. A strategy goes live (proposals enabled) only if, on the test period, it (a) has positive average CLV with a confidence interval excluding 0, (b) has PBO < 0.2, and (c) keeps a positive deflated Sharpe after counting all trials.
4. Start at ¼ Kelly. Never go above ½.

## 6. Reading list

- **Practitioners:** Rufus Peabody (X @RufusPeabody, *Bet The Process* podcast). Captain Jack Andrews / the Unabated podcast. Joseph Buchdahl (Pinnacle articles; *Squares & Sharps*; *Monte Carlo or Bust*). Miller & Davidow, *The Logic of Sports Betting*.
- **Academic:**
  - Uhrín et al. (2021), arXiv 2107.08827
  - Hubáček & Šír, arXiv 2010.12508
  - Hubáček, Šourek & Železný (2019)
  - Walsh & Joshi (2024)
  - Kaunitz et al.
  - Bailey et al., "The Probability of Backtest Overfitting"
  - Bailey & López de Prado, "The Deflated Sharpe Ratio"
  - MacLean, Thorp & Ziemba (eds.), *The Kelly Capital Growth Investment Criterion*
  - Whelan (2025), "On Optimal Betting Strategies With Multiple Mutually Exclusive Outcomes"
- **Blogs:** Karl Whelan (karlwhelan.com/sportsbetting, including "The Truth about Closing Line Value"); the *aikido sports* Substack; *Networked*, "A view from the Pinnacle"; the Data Golf blog.
- **Caution:** treat Medium and Instagram claims of ROI as anecdotes. Trust only timestamped, fully logged picks with CLV.

### Props benchmark result (preliminary, 2026-12-05, run `20261205T182111Z_props`)
These results cover the 2026-27 season only, split into validation (Oct 21 – Nov 14) and test (Nov 15 on).
The 2025-26 candles were still downloading.
- **Log loss vs the Kalshi mid** (lower is better):

  | Split | Model | Kalshi mid |
  |---|---|---|
  | Test | 0.494 | 0.479 |
  | Validation | 0.499 | 0.480 |

  The market wins on every stat and in every price bucket. The fitted shrink weight is w = 0, so the rule
  places no bets, which is correct.
- **The model's distributions are too wide.** It overrates longshots (it gives 9% where they hit 6%) and
  underrates favorites (81% vs 86%). The Kalshi mid is well calibrated in the tails, so prop prices show no
  favorite–longshot bias to exploit.
- **Diagnostic (raw model, w = 1):** even growth ranking picked about 100% sub-20¢ contracts, because the
  model's errors sit exactly in the tails. Shrinkage is the guard that matters. Next guards: a price band
  and a dispersion fitted on the players Kalshi lists (rotation players, not the whole league).

### Props: full two-season result (2026-12-05, run `20261205T235628Z_props`, git `bad6d25`)
Validation is 2025-26 (51k Kalshi markets) and test is 2026-27 to date (58k). Decisions are taken 60
minutes before tip. The table shows log loss and the shrink weight w, which is fitted on validation.

| Model | w | Validation: model / shrunk / Kalshi | Test: model / shrunk / Kalshi |
|---|---|---|---|
| nb | 0.05 | 0.5304 / 0.5154 / 0.5155 | 0.4975 / 0.4792 / 0.4791 |
| nb_ctx | 0.05 | 0.5301 / 0.5154 / 0.5155 | 0.4962 / 0.4791 / 0.4791 |
| ladder | 0.45 | 0.5129 / 0.5127 / 0.5128 | 0.4796 / 0.4794 / 0.4796 |
| poly | — | only 438 validation markets have a pre-tip Polymarket fill | — |
| anchored | 0.25 | 0.5171 / 0.5146 / 0.5149 | 0.4806 / 0.4791 / 0.4791 |
| hgb | 0.10 | 0.5229 / 0.5147 / 0.5149 | 0.4807 / 0.4790 / 0.4791 |

- **No model meets the go-live gate.** The best gains are 0.0001–0.0003 in log loss. Betting results:
  - `anchored` grew the bankroll +22% on 69 validation bets, but its CLV CI was negative and it lost on
    test.
  - Other variants have fewer than 30 bets. They are noise.
- **Kalshi's prop mid is calibrated in every price bucket in both seasons.** The hit rate is within about 1
  point of the mid from 4¢ to 96¢. There is no favorite–longshot bias.
- **Taking liquidity loses everywhere.**
  - The average return of buying YES at the ask (or NO at the bid) is negative in every bucket, after the
    fee and half the spread.
  - Half the spread plus the fee costs about 3¢ at 50¢.
  - Spreads narrowed from about 8¢ (2025-26) to about 3¢ (2026-27).
- **Polymarket prop volume by timing** (full tape; corrects an early-sample claim of "98% in-game"):

  | Season | In-game | Last hour before tip | Earlier |
  |---|---|---|---|
  | 2025-26 | 40% | 12% | 48% |
  | 2026-27 | 27% | 26% | 47% |
- **Conclusion.** Pre-game box-score models, market microstructure features and cross-venue prices can't
  beat a calibrated mid by the 3¢ it costs to cross. The structural edge left is on the **maker** side:
  - post near the calibrated mid;
  - earn the spread instead of paying it (Kalshi charges takers);
  - the risk is adverse selection.

  Next: download Kalshi's trade tape (`/markets/trades`, `/historical/trades`, with the taker's side) and
  backtest resting orders with conservative fill rules.

### Cross-venue: Kalshi mid vs Polymarket fills (2026-12-06, run `20261206T033127Z_props`)
- **Polymarket is the noisier venue.** On the contracts both venues trade (4,248 test markets), the
  `poly` price is unbiased (mean 0.47 vs Kalshi 0.475) but has worse log loss: 0.6305 vs Kalshi's
  0.6213. Validation agrees. Using Polymarket to correct Kalshi doesn't work (w = 0).
- **The reverse looked huge at first: bet Polymarket toward the Kalshi mid.**
  - Gaps ≥ 3¢ gave +30–50% per dollar in both seasons.
  - Kalshi hardly moves toward Polymarket by the close, so Kalshi leads.
- **But the effect fades with liquidity.** The largest gaps are fills of 1–10 shares at absurd prices,
  e.g. 0.25 vs a Kalshi mid of 0.925. Requiring pre-decision Polymarket volume, 10–90¢ contracts and
  gaps ≥ 3¢:

  | Pre-decision volume | n | P&L per contract |
  |---|---|---|
  | ≥ 50 shares | 479 | +10.8¢ |
  | ≥ 200 shares | 203 | +6.6¢ (2025-26 ≈ 0) |
  | ≥ 1,000 shares | 63 | −1.4¢ |

  A last fill isn't an executable price, so this stays **unproven**.
- **How to test it properly.** Since 2026-12-05 the 5-minute collector snapshots bid/ask for both venues'
  prop ladders (`snap.exchange_quote_snapshot`). The test is: Polymarket ask (or 1 − bid) vs the Kalshi mid
  at the same moment, after Polymarket's fee. It can be judged after a few weeks of games. This is the
  highest-value open question for props.

### Maker (resting-order) backtest (2026-12-06, run `20261206T075302Z_maker`, `sb props-maker`)
Built from the Kalshi trade tape: 2.2M pre-tip fills on 110k prop markets, in `snap.exchange_trade`.
- **Protocol** (see `props/maker.py`):
  - At tip − 60 minutes or tip − 180 minutes, post a YES bid and a YES offer. Either join the best
    price or improve it by 1¢.
  - Skip a market if it traded through our prices between the quote candle and the decision.
  - Fills come only from later pre-tip trades:
    - *through*: a trade prints beyond our price (conservative);
    - *touch*: a taker hits our price (ignores the queue; optimistic).
  - The maker fee is 0.0175·p(1−p). CIs are per fill and clustered by player ladder.
- **2025-26 (half-spread about 1.5¢): profitable.** Every 60-minute variant earned +1.0 to +1.7¢ per
  fill, with ladder-clustered CIs above zero. The edge came from the NO side: selling YES ("overs") to
  takers earned +1.6 to +2.4¢. Our YES bids lost money.
- **2026-27 (half-spread about 1¢): unprofitable.** Every variant loses 0.5 to 1.6¢ per fill, with CIs
  below zero. No side or price bucket is reliably positive. The NO side shows positive CLV against the
  pre-tip close (+0.6 to +1.4¢) but negative settlement P&L. Fills cluster where late news, such as
  lineups around tip − 30 minutes, moves the outcome after the last pre-tip candle.
- **Reading.** Competition halved Kalshi prop spreads between seasons, which removed the naive maker
  edge. Today's market is efficient for both takers and naive makers.
- **What's left:**
  1. Cross-venue execution against Polymarket books. This needs a few weeks of the live quote
     snapshots, which started 2026-12-05.
  2. A news-aware maker: pull quotes around injury and lineup updates, using the 5-minute injury
     snapshots.
  3. A different market where spreads are still wide. In 2026-27, steals, blocks and PRA ladders are
     thinner than pts/reb/ast/3pm.
