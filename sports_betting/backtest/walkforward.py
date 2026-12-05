"""Walk-forward evaluation: retrain on a fixed cadence using only games that tipped before the retrain
date, then predict the games until the next retrain. Live runs the same cadence (retrain_days), so a
backtest reproduces what live would have predicted."""

import logging
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss, log_loss

from sports_betting.features.build import FeatureFrame
from sports_betting.models.core import ModelSpec, fit

log = logging.getLogger(__name__)


@dataclass
class WalkForwardConfig:
    start: str = "2011-10-01"  # first prediction date (needs prior seasons for training)
    end: str | None = None
    retrain_days: int = 7
    train_seasons: int | None = None  # rolling window in seasons; None = all history
    min_train_games: int = 2000


def walk_forward(ff: FeatureFrame, spec: ModelSpec, cfg: WalkForwardConfig | None = None) -> pd.DataFrame:
    cfg = cfg or WalkForwardConfig()
    g = ff.games
    eligible = g[g.final & g.prev_final]
    start = pd.Timestamp(cfg.start, tz="UTC")
    end = pd.Timestamp(cfg.end, tz="UTC") if cfg.end else eligible.scheduled_at.max() + pd.Timedelta(seconds=1)
    out = []
    t = start
    while t < end:
        t_next = min(t + pd.Timedelta(days=cfg.retrain_days), end)
        window = eligible[(eligible.scheduled_at >= t) & (eligible.scheduled_at < t_next)]
        if not window.empty:
            train = eligible[eligible.scheduled_at < t]  # strictly before the retrain date
            if cfg.train_seasons:
                train = train[train.season > window.season.min() - cfg.train_seasons - 1]
            if len(train) >= cfg.min_train_games:
                model = fit(spec, train, ff.feature_cols)
                out.append(window[["game_id", "scheduled_at", "season", "season_type", "home_team_id",
                                   "away_team_id", "y", "market_p_home"]]
                           .assign(p_home=model.predict(window), model=spec.name, trained_through=t,
                                   n_features=len(model.features)))
        t = t_next
    preds = pd.concat(out, ignore_index=True) if out else pd.DataFrame()
    return preds.dropna(subset=["p_home"]) if not preds.empty else preds


def score(preds: pd.DataFrame, by: str | None = "season") -> pd.DataFrame:
    """Log loss / Brier / accuracy, and the same for the market on the games where it's available."""
    def one(d: pd.DataFrame) -> pd.Series:
        y, p = d.y.to_numpy(), d.p_home.to_numpy()
        s = {"games": len(d), "log_loss": log_loss(y, p, labels=[0, 1]), "brier": brier_score_loss(y, p),
             "accuracy": float(np.mean((p > 0.5) == y))}
        m = d.dropna(subset=["market_p_home"])
        if len(m):
            s["games_w_market"] = len(m)
            s["model_ll_on_market_games"] = log_loss(m.y, m.p_home, labels=[0, 1])
            s["market_ll"] = log_loss(m.y, m.market_p_home.clip(0.01, 0.99), labels=[0, 1])
        return pd.Series(s)

    if by is None:
        return one(preds).to_frame("all").T
    return preds.groupby(by).apply(one, include_groups=False)


def calibration_table(preds: pd.DataFrame, bins: int = 10) -> pd.DataFrame:
    b = pd.cut(preds.p_home, np.linspace(0, 1, bins + 1))
    return preds.groupby(b, observed=True).agg(games=("y", "size"), mean_pred=("p_home", "mean"), win_rate=("y", "mean"))
