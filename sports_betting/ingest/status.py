"""Coverage report for the collectors (the Phase 2 acceptance checks)."""

from datetime import timedelta

from sqlalchemy import text

from sports_betting.common.timeutil import et_date, et_day_bounds, utcnow
from sports_betting.db.session import session_scope

JOBS_SQL = """
SELECT job, started_at, finished_at - started_at AS took, status, error
FROM raw.job_run ORDER BY started_at DESC LIMIT 10
"""

GAMES_SQL = """
SELECT g.id, to_char(g.scheduled_at AT TIME ZONE 'America/New_York', 'HH24:MI') AS tip_et,
       a.abbr || ' @ ' || h.abbr AS matchup, g.state,
       (SELECT count(*) FROM raw.fetch_log f
         WHERE f.source = 'espn' AND f.endpoint = 'odds' AND f.ctx->>'event_id' = x.external_key) AS odds_fetches,
       (SELECT count(*) FROM raw.fetch_log f
         WHERE f.source = 'espn' AND f.endpoint = 'prop_bets' AND f.status = 200
           AND f.ctx->>'event_id' = x.external_key) AS prop_fetches,
       (SELECT count(*) FROM snap.prop_snapshot p WHERE p.game_id = g.id) AS prop_rows,
       (SELECT count(*) FROM snap.exchange_market m WHERE m.game_id = g.id) AS kalshi_mkts,
       (SELECT count(*) FROM snap.exchange_quote_snapshot q
          JOIN snap.exchange_market m ON m.id = q.market_id WHERE m.game_id = g.id) AS kalshi_quotes
FROM game.game g
JOIN ref.team h ON h.id = g.home_team_id
JOIN ref.team a ON a.id = g.away_team_id
LEFT JOIN ref.external_id x ON x.entity_type = 'game' AND x.source = 'espn' AND x.entity_id = g.id
WHERE g.scheduled_at >= :start AND g.scheduled_at < :end
ORDER BY g.scheduled_at
"""

MATCH_SQL = """
SELECT
  (SELECT count(*) FROM snap.exchange_market WHERE updated_at > :since) AS kalshi_markets,
  (SELECT count(*) FROM snap.exchange_market WHERE updated_at > :since AND game_id IS NULL) AS kalshi_no_game,
  (SELECT count(*) FROM snap.exchange_market
     WHERE updated_at > :since AND market_kind LIKE 'player_%') AS kalshi_player_mkts,
  (SELECT count(*) FROM snap.exchange_market
     WHERE updated_at > :since AND market_kind LIKE 'player_%' AND player_id IS NULL) AS kalshi_player_unmatched,
  (SELECT count(*) FROM snap.prop_snapshot
     WHERE observed_at > :since AND subject_key LIKE 'athlete:%') AS prop_rows,
  (SELECT count(*) FROM snap.prop_snapshot
     WHERE observed_at > :since AND subject_key LIKE 'athlete:%' AND player_id IS NULL) AS prop_rows_unmatched,
  (SELECT count(*) FROM snap.injury_snapshot WHERE observed_at > :since) AS injury_rows,
  (SELECT count(*) FROM raw.fetch_log WHERE fetched_at > :since AND parse_status = 'error') AS parse_errors
"""


def _table(rows, headers) -> str:
    rows = [[("" if v is None else str(v)) for v in r] for r in rows]
    widths = [max(len(h), *(len(r[i]) for r in rows)) if rows else len(h) for i, h in enumerate(headers)]
    line = lambda r: "  ".join(v.ljust(w) for v, w in zip(r, widths, strict=True))
    return "\n".join([line(headers), line(["-" * w for w in widths]), *map(line, rows)])


def print_status() -> None:
    now = utcnow()
    start, end = et_day_bounds(et_date(now))
    with session_scope() as s:
        jobs = s.execute(text(JOBS_SQL))
        print("Recent jobs\n" + _table(jobs.fetchall(), list(jobs.keys())) + "\n")
        games = s.execute(text(GAMES_SQL), {"start": start, "end": end})
        print(f"Games {et_date(now)} (ET)\n" + _table(games.fetchall(), list(games.keys())) + "\n")
        m = s.execute(text(MATCH_SQL), {"since": now - timedelta(hours=24)}).mappings().one()
    pct = lambda bad, tot: f"{100 * (1 - bad / tot):.1f}%" if tot else "n/a"
    print("Last 24h")
    print(f"  Kalshi markets matched to a game:   {pct(m['kalshi_no_game'], m['kalshi_markets'])} of {m['kalshi_markets']}")
    print(f"  Kalshi player markets -> player:    "
          f"{pct(m['kalshi_player_unmatched'], m['kalshi_player_mkts'])} of {m['kalshi_player_mkts']}")
    print(f"  ESPN prop rows -> player:           {pct(m['prop_rows_unmatched'], m['prop_rows'])} of {m['prop_rows']}")
    print(f"  injury rows: {m['injury_rows']}   parse errors: {m['parse_errors']}")
