"""Benchmark prop model: a negative-binomial count per player and stat.

    mu        = scale_s x (EWM per-minute rate) x (EWM minutes)        from the player's earlier games
    X ~ NegBin(mean mu, dispersion r_s)                                 variance = mu + mu^2 / r_s
    P(k+)     = P(X >= k)

Two parameters per stat (scale_s, r_s), fitted by maximum likelihood on player-games that tipped before
the training cutoff. Every line of a ladder is priced from the same distribution, so the probabilities are
monotone in k by construction. The negative binomial absorbs the minutes uncertainty that a Poisson
would ignore (blowouts, foul trouble).
"""

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy import optimize, special, stats

from sports_betting.props.data import STATS

MIN_PRIOR_GAMES = 5  # training rows need some history; live rows with fewer still get a prediction


def expected_count(rows: pd.DataFrame, stat: str) -> pd.Series:
    return rows[f"rate_{stat}"] * rows.m_proj


def _nb_logpmf(x: np.ndarray, mu: np.ndarray, r: float) -> np.ndarray:
    return (special.gammaln(x + r) - special.gammaln(r) - special.gammaln(x + 1)
            + r * np.log(r / (r + mu)) + x * np.log(mu / (r + mu)))


@dataclass
class NegBinProps:
    params: dict[str, tuple[float, float]] = field(default_factory=dict)  # stat -> (scale, r)
    trained_through: pd.Timestamp | None = None

    def fit(self, train: pd.DataFrame) -> "NegBinProps":
        """train: player-games with pre-game state (state_before) and the realized stat columns."""
        ok = train[(train.n_games >= MIN_PRIOR_GAMES) & (train.m_proj > 0)]
        for s in STATS:
            d = ok[[s, f"rate_{s}", "m_proj"]].dropna()
            x, base = d[s].to_numpy(), np.clip(expected_count(d, s).to_numpy(), 1e-3, None)

            def nll(theta, x=x, base=base):
                scale, r = np.exp(theta)
                return -_nb_logpmf(x, base * scale, r).mean()

            res = optimize.minimize(nll, x0=np.log([1.0, 5.0]), method="L-BFGS-B",
                                    bounds=[(np.log(0.5), np.log(2.0)), (np.log(0.1), np.log(1e4))])
            self.params[s] = tuple(float(v) for v in np.exp(res.x))
        return self

    def mean(self, rows: pd.DataFrame, stat: str) -> np.ndarray:
        scale, _ = self.params[stat]
        return np.clip(expected_count(rows, stat).to_numpy() * scale, 1e-3, None)

    def p_at_least(self, rows: pd.DataFrame) -> np.ndarray:
        """rows: one per market with stat, line (k) and the player's pre-game state."""
        out = np.full(len(rows), np.nan)
        for s, idx in rows.groupby("stat").indices.items():
            r = self.params[s][1]
            sub = rows.iloc[idx]
            mu = self.mean(sub, s)
            out[idx] = stats.nbinom.sf(sub.line.to_numpy() - 1, r, r / (r + mu))
        return out
