"""Phase 5 data-quality report: coverage, internal consistency, and ESPN vs stats.nba.com agreement."""

from sqlalchemy import text

from sports_betting.db.session import session_scope
from sports_betting.ingest.status import _table

STATS = ("pts", "fgm", "fga", "fg3m", "fg3a", "ftm", "fta", "oreb", "dreb", "reb", "ast", "stl", "blk", "tov", "pf")

COVERAGE = """
WITH g AS (
  SELECT g.id, s.year, s.season_type, g.status_name
  FROM game.game g JOIN ref.season s ON s.id = g.season_id
  WHERE s.season_type IN (2, 3, 5)
)
SELECT year, season_type AS type, count(*) AS games,
  count(*) FILTER (WHERE status_name='STATUS_FINAL') AS final,
  count(*) FILTER (WHERE status_name IN ('STATUS_POSTPONED','STATUS_CANCELED')) AS postponed,
  count(*) FILTER (WHERE (SELECT count(*) FROM game.team_box b WHERE b.game_id=g.id AND b.source='espn') = 2) AS espn_box,
  count(*) FILTER (WHERE (SELECT count(*) FROM game.team_box b WHERE b.game_id=g.id AND b.source='nba_stats') = 2) AS nba_box,
  count(*) FILTER (WHERE EXISTS (SELECT 1 FROM game.book_line l WHERE l.game_id=g.id)) AS any_line,
  count(*) FILTER (WHERE EXISTS (SELECT 1 FROM game.book_line l WHERE l.game_id=g.id AND l.book ILIKE 'pinnacle%%'
                                 AND l.market='ml')) AS pinnacle_ml,
  count(*) FILTER (WHERE EXISTS (SELECT 1 FROM game.book_line l WHERE l.game_id=g.id AND l.phase='close'
                                 AND l.market='ml')) AS close_ml,
  count(*) FILTER (WHERE EXISTS (SELECT 1 FROM snap.exchange_market m WHERE m.game_id=g.id
                                 AND m.market_kind='game_winner')) AS kalshi
FROM g GROUP BY year, season_type ORDER BY year, season_type
"""

SCORE_VS_BOX = """
SELECT count(*) AS finals_with_box,
  count(*) FILTER (WHERE (b.is_home AND b.pts <> g.home_score) OR (NOT b.is_home AND b.pts <> g.away_score)) AS mismatches
FROM game.game g JOIN game.team_box b ON b.game_id = g.id AND b.source = 'espn'
WHERE g.status_name = 'STATUS_FINAL'
"""

TEAM_VS_PLAYERS = """
SELECT b.source, count(*) AS team_games,
  count(*) FILTER (WHERE b.pts = p.pts) AS pts_match,
  count(*) FILTER (WHERE b.fga = p.fga AND b.fgm = p.fgm AND b.fta = p.fta AND b.ast = p.ast) AS shooting_ast_match
FROM game.team_box b
JOIN (SELECT game_id, team_id, source, sum(pts) pts, sum(fga) fga, sum(fgm) fgm, sum(fta) fta, sum(ast) ast
      FROM game.player_box WHERE NOT did_not_play GROUP BY 1, 2, 3) p
  USING (game_id, team_id, source)
GROUP BY b.source
"""

SOURCE_AGREEMENT = "SELECT count(*) AS team_games, " + ", ".join(
    f"round(100.0 * avg((e.{c} IS NOT DISTINCT FROM n.{c})::int), 2) AS {c}" for c in STATS
) + """
FROM game.team_box e JOIN game.team_box n USING (game_id, team_id)
WHERE e.source = 'espn' AND n.source = 'nba_stats'
"""

PLAYER_AGREEMENT = """
SELECT count(*) AS player_games,
  round(100.0 * avg((e.pts = n.pts)::int), 2) AS pts,
  round(100.0 * avg((e.reb = n.reb)::int), 2) AS reb,
  round(100.0 * avg((e.ast = n.ast)::int), 2) AS ast,
  round(100.0 * avg((e.fg3m = n.fg3m)::int), 2) AS fg3m,
  round(100.0 * avg((abs(e.minutes - n.minutes) <= 1)::int), 2) AS min_within_1
FROM game.player_box e JOIN game.player_box n USING (game_id, player_id)
WHERE e.source = 'espn' AND n.source = 'nba_stats' AND NOT e.did_not_play
"""

PLAYER_ONLY_ONE_SOURCE = """
SELECT
  (SELECT count(*) FROM game.player_box n WHERE n.source='nba_stats'
     AND EXISTS (SELECT 1 FROM game.team_box b WHERE b.game_id=n.game_id AND b.source='espn')
     AND NOT EXISTS (SELECT 1 FROM game.player_box e WHERE e.game_id=n.game_id AND e.player_id=n.player_id
                     AND e.source='espn' AND NOT e.did_not_play)) AS nba_only_rows,
  (SELECT count(*) FROM game.player_box e WHERE e.source='espn' AND NOT e.did_not_play
     AND EXISTS (SELECT 1 FROM game.team_box b WHERE b.game_id=e.game_id AND b.source='nba_stats')
     AND NOT EXISTS (SELECT 1 FROM game.player_box n WHERE n.game_id=e.game_id AND n.player_id=e.player_id
                     AND n.source='nba_stats')) AS espn_only_rows,
  (SELECT count(*) FROM ref.player p WHERE NOT EXISTS (
     SELECT 1 FROM ref.external_id x WHERE x.entity_type='player' AND x.entity_id=p.id AND x.source='espn'))
     AS players_without_espn_id
"""

KALSHI = """
SELECT count(*) AS settled_winner_mkts,
  count(*) FILTER (WHERE m.game_id IS NULL) AS no_game,
  count(*) FILTER (WHERE g.status_name = 'STATUS_FINAL' AND (
     (m.result = 'yes') <> (m.team_id = CASE WHEN g.home_score > g.away_score THEN g.home_team_id
                                          ELSE g.away_team_id END))) AS result_disagrees_with_score
FROM snap.exchange_market m LEFT JOIN game.game g ON g.id = m.game_id
WHERE m.venue = 'kalshi' AND m.market_kind = 'game_winner' AND m.result IN ('yes', 'no')
"""

KALSHI_PROPS = """
WITH m AS (
  SELECT m.market_kind, m.game_id, m.player_id, m.result, ceil(m.floor_strike)::int AS line,
         (m.extra->>'settlement_value')::numeric AS sv
  FROM snap.exchange_market m JOIN game.game g ON g.id = m.game_id
  WHERE m.venue = 'kalshi' AND m.market_kind IN ('player_pts', 'player_reb', 'player_ast', 'player_3pm')
    AND m.result IN ('yes', 'no') AND m.strike_type IN ('greater', 'structured') AND g.status_name = 'STATUS_FINAL'),
b AS (
  SELECT DISTINCT ON (game_id, player_id) game_id, player_id, pts, oreb + dreb AS reb, ast, fg3m
  FROM game.player_box WHERE NOT did_not_play AND minutes > 0
  ORDER BY game_id, player_id, CASE source WHEN 'nba_stats' THEN 0 ELSE 1 END)
SELECT m.market_kind, count(*) AS settled, count(*) FILTER (WHERE m.player_id IS NULL) AS no_player,
  count(*) FILTER (WHERE m.player_id IS NOT NULL AND b.player_id IS NULL) AS player_not_in_box,
  count(*) FILTER (WHERE m.sv NOT IN (0, 1)) AS voided,
  count(*) FILTER (WHERE m.sv IN (0, 1) AND (m.result = 'yes') <> (CASE m.market_kind
     WHEN 'player_pts' THEN b.pts WHEN 'player_reb' THEN b.reb WHEN 'player_ast' THEN b.ast ELSE b.fg3m END
     >= m.line)) AS result_disagrees_with_box
FROM m LEFT JOIN b ON b.game_id = m.game_id AND b.player_id = m.player_id
GROUP BY 1 ORDER BY 1
"""

ORPHANS = """
SELECT
  (SELECT count(*) FROM game.game g WHERE NOT EXISTS (
     SELECT 1 FROM ref.external_id x WHERE x.entity_type='game' AND x.source='espn' AND x.entity_id=g.id))
     AS games_without_espn_id,
  (SELECT count(*) FROM (
     SELECT team, (scheduled_at AT TIME ZONE 'America/New_York')::date
     FROM (SELECT scheduled_at, unnest(ARRAY[home_team_id, away_team_id]) AS team FROM game.game
           WHERE status_name NOT IN ('STATUS_POSTPONED', 'STATUS_CANCELED')) t
     GROUP BY 1, 2 HAVING count(*) > 1) x) AS team_days_with_two_games
"""

SECTIONS = [
    ("Coverage by season (ESPN year; type 2=regular 3=post 5=play-in)", COVERAGE),
    ("Final score vs ESPN team box", SCORE_VS_BOX),
    ("Team box == sum of player boxes", TEAM_VS_PLAYERS),
    ("ESPN vs stats.nba.com team box: % identical per stat", SOURCE_AGREEMENT),
    ("ESPN vs stats.nba.com player box: % identical", PLAYER_AGREEMENT),
    ("Players present in only one source (games both sources cover)", PLAYER_ONLY_ONE_SOURCE),
    ("Kalshi game-winner settlement vs final score", KALSHI),
    ("Kalshi player props: settlement vs box score (stat >= line)", KALSHI_PROPS),
    ("Orphans", ORPHANS),
]


def print_qc() -> None:
    with session_scope() as s:
        for title, sql in SECTIONS:
            res = s.execute(text(sql))
            print(f"{title}\n{_table(res.fetchall(), list(res.keys()))}\n")
