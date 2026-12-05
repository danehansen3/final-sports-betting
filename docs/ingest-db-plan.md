# Ingest + DB Plan — NBA (moneyline first, props in parallel)

_Drafted 2026-12-04. Scope: `ingest` package and the parts of `db` it needs._

## 1. Verified free sources (probed 2026-12-04)

| Source | Auth | Verified | What we get | Notes |
|---|---|---|---|---|
| ESPN site API `site.api.espn.com/apis/site/v2/sports/{sport}/{league}/...` | none | 200 OK | `scoreboard?dates=YYYYMMDD` (works back to 2008), `teams`, `injuries` (league-wide, ~1.1 MB) | Undocumented, so field names can change. Same paths cover NFL, NHL, MLB, and college: change `{sport}/{league}`. |
| ESPN summary `site.web.api.espn.com/.../summary?event={id}` | none | 200 OK | Team box (25 stats), player box (MIN…+/-), full play-by-play (~490 plays), injuries, `pickcenter` (DraftKings ML/spread/total), win probability, season series | ~400 KB raw / ~41 KB gzipped per game, so ~9 GB raw (~1 GB gz) for 18 seasons. |
| ESPN core odds `sports.core.api.espn.com/v2/.../events/{id}/competitions/{id}/odds` | none | 200 OK | **Historical sportsbook ML/spread/total.** 2017–2022: 10–16 books (Caesars, CG Tech, Unibet, DK…), one snapshot each. ~2023+: **open / close / current** prices. | Closing lines are needed to measure CLV. Pinnacle is not included. |
| ESPN prop bets `.../odds/100/propBets` | none | 200 for upcoming games, **404 after the game** | ~880 player props per game from DraftKings (pts/reb/ast/…, with line and open price) | Not kept after the game, so we must **snapshot it ourselves starting now**. |
| ESPN athlete gamelog `site.web.api.espn.com/apis/common/v3/.../athletes/{id}/gamelog` | none | 200 OK | Per-player game log | Convenience only; box scores already cover it. |
| Kalshi `api.elections.kalshi.com/trade-api/v2` | none for market data | 200 OK | NBA series: `KXNBAGAME` (winner), `KXNBASPREAD`, `KXNBATOTAL`, `KXNBAPTS`, `KXNBAREB`, `KXNBAAST`, `KXNBA3PT`, `KXNBAPRA`, `KXNBASTL`, `KXNBABLK`, quarter/half markets, etc. Bid/ask, last price, open interest, rules text, plus trades/candlesticks/historical endpoints. | Auth is needed only for trading. Pull rules text with each market because settlement terms vary by series. |
| Polymarket Gamma `gamma-api.polymarket.com/events?tag_slug=nba` | none | 200 OK | Market metadata and prices | Read-only reference. Check which venue (intl vs US) applies to us. |
| Basketball-Reference | none | 200 OK | Advanced stats, historical schedules | Their bot policy is ~20 req/min and restrictive, so use only for small one-off backfills. |
| stats.nba.com (via `nba_api`) | none | **verified 2026-12-04** through `nba_api` (plain requests time out) | Team/player game logs, advanced box (ratings, pace, usage, possessions, PIE), tracking, lineups | Slow (~17 s for the first call). Plan: Phase 3 backfill, cross-checked against ESPN in Phase 5; if they agree, it becomes the default NBA model source. |
| Historical closing-odds datasets | — | from search, not downloaded | Mendeley "closing odds vs results 2021–2026" (no-vig closing probabilities), sportsbookreviewsonline archive (~2007–2021) | Check licenses before using. |

### Where API Anything fits
[goodnight000/api-anything](https://github.com/goodnight000/api-anything) (MIT, TypeScript/Node 22, ~4k★) loads a page in a headless browser, captures the site's own requests, and exposes them as JSON operations (CLI, HTTP, OpenAPI, MCP). Learning needs no LLM.

**How we use it:** as a **discovery tool**, not a runtime dependency. Run it by hand against tricky sites (lineup or news pages), read the endpoint it finds, then write that endpoint into our Python adapter. Keep headless browsers out of the daily cron because they're slow, fragile, and heavy. ESPN doesn't need it: those endpoints are already known and plain HTTP works. Don't use it, or anything else, to get around a site's bot protection or terms of service.

## 2. What the research says (and what it means for data)

- **The NBA moneyline market is efficient.** Student and academic models reach about 68–70% accuracy, which roughly matches the favorite-wins rate. Against the spread the best models hit about 51.5% (Stanford CS229), short of the 52–53% needed to beat the vig. One 2025 model reached +1.1% ROI vs Pinnacle only on its ≥61%-confidence subset (490 games), which is noise-level.
- **So the edge rarely comes from box-score features alone.** It's more likely to come from:
  1. **Information timing.** Injury, rest, and lineup news that the price hasn't absorbed yet. → Snapshot injuries and prices **with timestamps**, several times a day.
  2. **Venue mispricing.** Kalshi and Polymarket are retail-heavy and thinner than sportsbooks. A no-vig sportsbook consensus vs Kalshi ask is a rule-based strategy we can test right away. → Store sportsbook and exchange quotes side by side, on the same clock.
  3. **Props.** Softer markets, driven by **minutes × usage** projections and teammate-injury effects. → Player box scores, starters, minutes, and DNP reasons.
- **Factors to include (beyond home/away):**
  - **Rest and schedule:** days of rest, back-to-back (vendor claim: −2 to −3 pts), 3-in-4, 4-in-6, road-trip length, travel miles, time-zone shifts, altitude (DEN, UTA).
  - **Player availability:** team strength recomputed from *who is actually active* (sum of player impact × expected minutes). This is the single biggest factor.
  - **Ratings that adjust for pace and opponent:** offensive and defensive rating, net rating, the four factors (eFG%, TOV%, ORB%, FT rate), pace, Elo or SRS, with recency weighting.
  - **Home court:** has shrunk since ~2020 (about 2–2.5 pts now). Model it as a league parameter plus a **shrunk** team effect. Raw home/away splits are noisy (41 games each), so use them as shrunk features, not separate models.
  - **Context:** late-season resting and tanking, playoff seeding incentives, NBA Cup games, national TV games, referee crew (mainly matters for totals and props).
  - **Market features:** opening line, line movement, closing line. Use the no-vig market probability as the baseline and a feature, and model what it gets wrong.

## 3. Design principles

1. **Store raw data first, unchanged.** Every HTTP response goes to raw storage (gzipped file + index row) before parsing. If parsing breaks, re-run it from raw without hitting the network again.
2. **Record when we knew each thing.** Every snapshot row has `observed_at`. Features may only use rows with `observed_at < decision_time`. This rule prevents leakage.
3. **Snapshot data that can't be backfilled from day one:** ESPN props, Kalshi and Polymarket quotes, injury reports, sportsbook current lines. Each day we don't run the collector is lost permanently.
4. **Reuse by parameter, not by copying.**
   - `HttpClient` is generic: rate limit, retry with backoff, raw archiving.
   - `EspnSource(sport, league)` serves any ESPN league.
   - `KalshiSource(series_tickers=[...])` serves any Kalshi series.
   - The DB uses `league_id` everywhere, with typed core columns and `extra JSONB` for sport-specific stats.
5. **Same pattern for every source:** `fetch → archive raw → parse → upsert`. Every source implements `endpoints()`, `fetch()`, and `parse()`.

## 4. Package layout

```
sports_betting/
  common/        config (pydantic-settings), logging, time utils (UTC everywhere)
  db/
    models/      SQLAlchemy 2.0 tables: raw, ref, game, stats, market
    migrations/  Alembic
    repo.py      upsert helpers (ON CONFLICT), bulk insert
  ingest/
    http.py      HttpClient: httpx, per-host token bucket, tenacity retry, raw archiving
    raw_store.py write gz payload to data/raw/{source}/{endpoint}/{date}/{hash}.json.gz plus index row
    sources/
      base.py    Source protocol: fetch(), parse() -> list[Record]
      espn/      client.py (sport/league params), parsers/{scoreboard,summary,odds,props,injuries}.py
      kalshi/    client.py, parsers/{series,markets,trades,candles}.py
      polymarket/ (later)
    resolve/     entity resolution: team aliases, ESPN↔Kalshi game matching, player name matching
    jobs/        backfill.py, daily.py, snapshot.py (CLI entry points, idempotent)
  tests/fixtures/ recorded real responses; parsers are tested offline
```
Stack: Python 3.12, uv, httpx, pydantic v2, SQLAlchemy 2 + Alembic, Postgres 16 (docker compose), tenacity, pytest.

## 5. DB schema (ingest-relevant only)

**`raw` schema**
- `raw.fetch_log(id, source, endpoint, params jsonb, url, status, fetched_at, content_hash, storage_path, parse_status, parser_version)`

**`ref` schema** (reference entities, reusable across sports)
- `league(id, sport, code, name)` — e.g. (basketball, nba)
- `season(id, league_id, year, type)` — preseason, regular, postseason, play-in, cup
- `team(id, league_id, abbr, name, venue_id, active_from, active_to)`
- `player(id, league_id, full_name, birth_date, position, height, …)`
- `venue(id, name, city, tz, lat, lon, elevation_m)` — needed for travel, time-zone, and altitude features
- `external_id(entity_type, entity_id, source, external_key)` — ESPN team/athlete/event ids, Kalshi tickers, Polymarket slugs. **Every external key goes here, which is how entity resolution works.**

**`game` schema**
- `game(id, league_id, season_id, scheduled_at, venue_id, neutral_site, home_team_id, away_team_id, status, home_score, away_score, ot_periods, game_type)`
- `game_team_box(game_id, team_id, is_home, fgm, fga, fg3m, fg3a, ftm, fta, oreb, dreb, ast, stl, blk, tov, pf, pts, pace_est, extra jsonb)`
- `game_player_box(game_id, player_id, team_id, starter, minutes, pts, reb, ast, stl, blk, tov, fgm…, plus_minus, dnp_reason, extra jsonb)`
- `play(game_id, seq, period, clock, team_id, type, text, score_home, score_away, extra jsonb)` — fill later; raw is already archived

**`snap` schema** (time series; append-only; every row has `observed_at`)
- `injury_snapshot(observed_at, source, player_id, team_id, status, detail, return_estimate)`
- `book_odds_snapshot(observed_at, game_id, book, market, selection, line, price_american, price_decimal, is_open, is_close)` — market = ml, spread, total
- `prop_snapshot(observed_at, game_id, player_id, book, stat_type, line, over_price, under_price)`
- `exchange_market(id, venue, ticker, event_ticker, series, game_id, player_id, market_kind, strike, rules_text, open_time, close_time, result, settled_at)`
- `exchange_quote_snapshot(observed_at, exchange_market_id, yes_bid, yes_ask, no_bid, no_ask, last_price, volume, open_interest)` — later: order-book depth as jsonb

Partition `snap.*` by month once it gets large. Plain tables are fine to start.

## 6. Jobs and schedule (times in HST; games run ~13:00–17:30 HST)

| Job | When | Does |
|---|---|---|
| `backfill espn --seasons 2008..2026` | once, resumable | scoreboard by date → summary per game → core odds per game. Throttled to ~1 req/s, so ~25k games ≈ 15–20 h of wall time. Archive everything raw. |
| `backfill kalshi` | once | All settled `KXNBAGAME` and prop-series markets plus trades and candlesticks, for historical Kalshi prices. |
| `daily` | 06:00 | Yesterday's final scores and box scores, schedule for the next 7 days, ref refresh (rosters, teams), and reconcile entity resolution for today's games. |
| `snapshot` | every 30 min 06:00–game time; every 10 min in the last 2 h before tip | ESPN injuries, ESPN core odds (current), ESPN props for today's games, Kalshi quotes for today's markets. |
| `close` | at each tip-off (scheduled from today's slate) | Final pre-game snapshot of odds, props, and Kalshi, marked as the close. Needed for CLV. |

All jobs are idempotent (upsert on natural keys) and log to `raw.fetch_log`. A failure alert fires if any `snapshot` run misses 2 slots in a row.

## 7. Execution plan

**Phase 0 — Skeleton (½ day)**
- Repo, uv, docker-compose Postgres, Alembic, config, logging, CI with pytest.
- Done when: `make db-up && make migrate` creates the empty schemas.

**Phase 1 — Shared ingest core (1 day)**
- `HttpClient` (rate limit per host, retry, timeout, UA string with contact email), `raw_store`, `fetch_log`, the `Source` protocol, upsert helpers.
- Done when: fetching any URL archives it raw and logs it, and a re-run parses from raw without network calls.

**Phase 2 — Snapshot collectors (1–2 days, ship first)**
- ESPN injuries, current odds, and props; Kalshi markets and quotes for `KXNBAGAME` and NBA prop series; minimal `ref` plus ESPN↔Kalshi game matching (team-alias table + date).
- Deploy to a small always-on box (or this Mac with launchd at first) so these start accumulating.
- Done when: a full game day collects ≥20 snapshots per game, all Kalshi NBA game markets map to a `game_id`, and props map to `player_id` at ≥98%.

**Phase 3 — ESPN historical backfill (2 days dev + ~1 day run)**
- Scoreboard → game, summary → team and player box, core odds → `book_odds_snapshot` (with open/close flags where present).
- Done when: game counts per season match the expected ~1,230 (allowing for 2011-12 lockout, 2019-20 COVID, and 2020-21 72-game seasons), every final game has both team boxes, and the team box total equals the sum of player boxes for ≥99.5% of games.

**Phase 4 — Kalshi historical backfill (1 day)**
- Settled markets, trades, and candlesticks into `exchange_*`, plus an outcome check against `game` results.
- Done when: settled Kalshi results agree with ESPN final scores for 100% of matched games.

**Phase 5 — Data quality and monitoring (½ day)**
- Validation queries as tests (orphans, duplicate games, scores vs box totals, snapshot gaps), plus a daily summary log.

**Later (not this phase):** play-by-play parsing, lineups and on/off, Polymarket, Pinnacle or paid closing odds, referee assignments, nba_api decision.

## 8. Decisions (2026-12-04)
1. **stats.nba.com via `nba_api`:** yes. Backfill it in Phase 3, check it against ESPN in Phase 5, and make it the default model source if it agrees.
2. **Collector host:** this Mac, via launchd (`make launchd-install`). Revisit a VPS if missed snapshots become a problem.
3. **Paid closing lines:** deferred until the free pipeline is proven.

## 9. Phase 0–2 status (built 2026-12-04)
- Postgres 16 runs in Docker on **localhost:5442** (5432 and 5433 are used by other software on this Mac). There's also a `sports_betting_test` database for pytest.
- `sb seed | daily | snapshot [--force] | replay --source --endpoint [--all] | status`
- **Snapshots store changes only:** a row is written only when a value changes (`db/repo.py:append_if_changed`). A *tombstone* (value columns NULL) marks a key that disappeared: an injury cleared, a prop pulled. The point-in-time value is the latest row with `observed_at <= t`.
- **Closing lines:** we don't run a separate close job. The close is the last snapshot before tip, and cadence drops to 10 min inside 2 h of a tip. ESPN's own `phase='close'` rows are also kept.
- **Pre-game quotes only:** Kalshi quotes are stored only while the game hasn't started.
- **ESPN prop sides:** in each two-way pair, the Over is listed first. This was verified against the milestone ladders and is guarded by a test.
- **launchd schedule:** `snapshot` fires every 5 min and the job decides whether it's due; `daily` runs at 06:00 local. Logs go to `data/logs/`.
- **Raw archive:** roughly 12 MB/day gzipped at full cadence. Retention (`raw_retention_days`): endpoints that can be refetched (ESPN scoreboard/roster/summary, Kalshi market refresh) are pruned after 30 days by the daily job. Snapshot sources (props, injuries, current odds, Kalshi quotes) are kept forever. Pruned fetches keep their `raw.fetch_log` row with `storage_path = NULL`.
- **First live run:** 100% of Kalshi markets matched to games (1,211), 100% of Kalshi player markets matched to players (749), and 100% of ESPN prop rows matched to players (1,658).

## 10. Known data issues (from `sb qc`, 2026-12-04)
- **ESPN 2017-18 team totals:** assists, steals, blocks, turnovers and fouls are wrong in about 99% of games
  (assists off by about 18). Player lines are correct. stats.nba.com is the default box source, so models
  are unaffected.
- **ESPN has no box score** for about 13% of games in 2012-13 through 2017-18 (players listed with `--`).
  stats.nba.com covers them.
- **ESPN timestamp:** one game (PHX-GSW, 2020-03-01 12:30 UTC) has an implausible tip time. This affects GSW's
  rest days for one game.
- **Kalshi preseason:** 2 games on 2025-10-10 (BOS@TOR, ORL@PHI) settled opposite to ESPN's scores.
  Preseason games aren't modeled.
- **Sportsbook lines:** Pinnacle exists only for 2015-16. Other books are available from 2012-13. Labeled
  open/close starts in 2022-23.
- **Player matching:** 9 players have no ESPN id. 0.26% of stats.nba.com player-games have no matching ESPN line.
- **Kalshi candle formats (fixed 2026-12-05):** the live candlestick API names fields `close_dollars` and
  `volume_fp`, while `/historical` uses `close` and `volume`. All 95k live-endpoint candles (Oct 2026 on) had
  been stored with NULL prices. The parser now reads both formats, and the candles were replayed from raw.
- **Kalshi player props:** history is available from 2025-11-19 (archived) and from Oct 2026 (live).
  Kalshi also lists ladders *during* games; those are excluded (market `open_time` must be before the
  decision time). Settlement disagrees with the box score (stat ≥ line) in about 0.01% of points markets and
  0.14% of rebound markets (stat corrections or Kalshi errors). P&L uses Kalshi's settlement, and training
  uses the box score. Markets for postponed games settle "no" and are excluded.
