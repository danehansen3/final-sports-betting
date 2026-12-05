from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

ROOT = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=ROOT / ".env", env_prefix="SB_", extra="ignore")

    database_url: str = "postgresql+psycopg://sb:sb@localhost:5442/sports_betting"
    raw_dir: Path = ROOT / "data" / "raw"
    log_dir: Path = ROOT / "data" / "logs"

    # Raw archive retention in days, by "source/endpoint". Anything not listed is kept forever: that
    # covers point-in-time snapshots (props, injuries, current odds, Kalshi quotes), which can't be
    # re-downloaded. Listed endpoints can be refetched at any time, so old copies are pruned.
    raw_retention_days: dict[str, int] = {
        "espn/scoreboard": 30,
        "espn/roster": 30,
        "kalshi/markets": 30,
        # espn/summary is kept: it carries play-by-play and win probability we don't parse yet (~1 GB gz)
    }

    user_agent: str = "sports-betting-research/0.1"
    http_timeout: float = 30.0
    # Minimum seconds between requests to the same host.
    host_min_interval: dict[str, float] = {
        "site.api.espn.com": 0.5,
        "site.web.api.espn.com": 0.5,
        "sports.core.api.espn.com": 0.5,
        "api.elections.kalshi.com": 0.2,
        "gamma-api.polymarket.com": 0.3,
        "clob.polymarket.com": 0.3,
    }

    kalshi_base_url: str = "https://api.elections.kalshi.com/trade-api/v2"
    # Kalshi series to snapshot, mapped to our market_kind. Order matters: game markets first,
    # because they teach the resolver Kalshi's team UUIDs, which prop markets reference.
    kalshi_nba_series: dict[str, str] = {
        "KXNBAGAME": "game_winner",
        "KXNBASPREAD": "spread",
        "KXNBATOTAL": "total",
        "KXNBAPTS": "player_pts",
        "KXNBAREB": "player_reb",
        "KXNBAAST": "player_ast",
        "KXNBA3PT": "player_3pm",
        "KXNBAPRA": "player_pra",
        "KXNBAPR": "player_pr",
        "KXNBAPA": "player_pa",
        "KXNBARA": "player_ra",
        "KXNBASTL": "player_stl",
        "KXNBABLK": "player_blk",
    }

    # Live prediction / proposals (paper until an execution module exists)
    production_model: str = "logreg"
    # Proposals stay off until a model beats the market in walk-forward (log loss and CLV). Predictions
    # are still recorded so live accuracy can be tracked against the market.
    proposals_enabled: bool = False
    bankroll: float = 1000.0
    predict_horizon_hours: int = 36
    retrain_days: int = 7  # keep equal to the walk-forward cadence used to validate the model

    # Snapshot cadence (minutes) by time until the next tip-off.
    snapshot_every_far: int = 60  # next tip > 24h away (or none scheduled)
    snapshot_every_day: int = 30  # next tip within 24h
    snapshot_every_near: int = 10  # next tip within 2h
    snapshot_horizon_hours: int = 30  # games tipping within this window get odds/props snapshots


@lru_cache
def get_settings() -> Settings:
    return Settings()
