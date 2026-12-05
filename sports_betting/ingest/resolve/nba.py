"""Static NBA reference data: canonical tricodes plus each source's key for every franchise."""

from sqlalchemy import select
from sqlalchemy.orm import Session

from sports_betting.db.models import League, Team
from sports_betting.db.repo import upsert
from sports_betting.ingest.resolve.ids import link

# (tricode, location, name, espn_id, espn_abbr, nba_stats_id). Kalshi uses the tricode.
NBA_TEAMS = [
    ("ATL", "Atlanta", "Hawks", 1, "ATL", 1610612737),
    ("BOS", "Boston", "Celtics", 2, "BOS", 1610612738),
    ("BKN", "Brooklyn", "Nets", 17, "BKN", 1610612751),
    ("CHA", "Charlotte", "Hornets", 30, "CHA", 1610612766),
    ("CHI", "Chicago", "Bulls", 4, "CHI", 1610612741),
    ("CLE", "Cleveland", "Cavaliers", 5, "CLE", 1610612739),
    ("DAL", "Dallas", "Mavericks", 6, "DAL", 1610612742),
    ("DEN", "Denver", "Nuggets", 7, "DEN", 1610612743),
    ("DET", "Detroit", "Pistons", 8, "DET", 1610612765),
    ("GSW", "Golden State", "Warriors", 9, "GS", 1610612744),
    ("HOU", "Houston", "Rockets", 10, "HOU", 1610612745),
    ("IND", "Indiana", "Pacers", 11, "IND", 1610612754),
    ("LAC", "LA", "Clippers", 12, "LAC", 1610612746),
    ("LAL", "Los Angeles", "Lakers", 13, "LAL", 1610612747),
    ("MEM", "Memphis", "Grizzlies", 29, "MEM", 1610612763),
    ("MIA", "Miami", "Heat", 14, "MIA", 1610612748),
    ("MIL", "Milwaukee", "Bucks", 15, "MIL", 1610612749),
    ("MIN", "Minnesota", "Timberwolves", 16, "MIN", 1610612750),
    ("NOP", "New Orleans", "Pelicans", 3, "NO", 1610612740),
    ("NYK", "New York", "Knicks", 18, "NY", 1610612752),
    ("OKC", "Oklahoma City", "Thunder", 25, "OKC", 1610612760),
    ("ORL", "Orlando", "Magic", 19, "ORL", 1610612753),
    ("PHI", "Philadelphia", "76ers", 20, "PHI", 1610612755),
    ("PHX", "Phoenix", "Suns", 21, "PHX", 1610612756),
    ("POR", "Portland", "Trail Blazers", 22, "POR", 1610612757),
    ("SAC", "Sacramento", "Kings", 23, "SAC", 1610612758),
    ("SAS", "San Antonio", "Spurs", 24, "SA", 1610612759),
    ("TOR", "Toronto", "Raptors", 28, "TOR", 1610612761),
    ("UTA", "Utah", "Jazz", 26, "UTAH", 1610612762),
    ("WAS", "Washington", "Wizards", 27, "WSH", 1610612764),
]


def seed_nba(session: Session) -> int:
    upsert(session, League, [{"sport": "basketball", "code": "nba", "name": "NBA"}], ["sport", "code"])
    lid = session.scalar(select(League.id).where(League.sport == "basketball", League.code == "nba"))
    upsert(
        session,
        Team,
        [{"league_id": lid, "abbr": t[0], "location": t[1], "name": t[2], "is_active": True} for t in NBA_TEAMS],
        ["league_id", "abbr"],
        ["location", "name"],
    )
    ids = dict(session.execute(select(Team.abbr, Team.id).where(Team.league_id == lid)).all())
    for tri, _, _, espn_id, espn_abbr, stats_id in NBA_TEAMS:
        tid = ids[tri]
        link(session, "team", "espn", espn_id, tid)
        link(session, "team", "espn_abbr", espn_abbr, tid)
        link(session, "team", "kalshi", tri, tid)
        link(session, "team", "nba_stats", stats_id, tid)
    return lid


# Approximate home-arena coordinates, UTC offset (standard time) and elevation, for travel/rest
# features. Franchise-level (relocated arenas within a metro area are close enough).
TEAM_GEO = {
    "ATL": (33.757, -84.396, -5, 320), "BOS": (42.366, -71.062, -5, 5), "BKN": (40.683, -73.976, -5, 10),
    "CHA": (35.225, -80.839, -5, 230), "CHI": (41.881, -87.674, -6, 180), "CLE": (41.497, -81.688, -5, 200),
    "DAL": (32.790, -96.810, -6, 130), "DEN": (39.749, -105.008, -7, 1609), "DET": (42.341, -83.055, -5, 190),
    "GSW": (37.768, -122.388, -8, 5), "HOU": (29.751, -95.362, -6, 15), "IND": (39.764, -86.155, -5, 220),
    "LAC": (34.043, -118.267, -8, 90), "LAL": (34.043, -118.267, -8, 90), "MEM": (35.138, -90.051, -6, 80),
    "MIA": (25.781, -80.188, -5, 2), "MIL": (43.045, -87.917, -6, 190), "MIN": (44.979, -93.276, -6, 260),
    "NOP": (29.949, -90.082, -6, 2), "NYK": (40.751, -73.993, -5, 10), "OKC": (35.463, -97.515, -6, 370),
    "ORL": (28.539, -81.384, -5, 30), "PHI": (39.901, -75.172, -5, 5), "PHX": (33.446, -112.071, -7, 330),
    "POR": (45.532, -122.667, -8, 15), "SAC": (38.580, -121.500, -8, 10), "SAS": (29.427, -98.438, -6, 200),
    "TOR": (43.643, -79.379, -5, 80), "UTA": (40.768, -111.901, -7, 1288), "WAS": (38.898, -77.021, -5, 10),
}
