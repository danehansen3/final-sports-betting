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


# --- contextual negative binomial ------------------------------------------------------------------

CTX_FEATURES = ("pace", "blowout", "opp_def", "home", "b2b", "rest", "has_lines", "min_trend")


def context_matrix(rows: pd.DataFrame, stat: str) -> np.ndarray:
    """Covariates for log(mu). Missing context -> 0 (neutral) with has_lines flagging line availability."""
    has_lines = rows.total.notna() & rows.team_spread.notna()
    cols = {
        "pace": np.log(rows.implied_team_pts / 113.0).where(has_lines, 0.0),  # team's implied points
        "blowout": (rows.abs_spread / 10.0).where(has_lines, 0.0),  # starters sit in blowouts
        "opp_def": rows[f"opp_def_{stat}"].fillna(0.0),
        "home": rows.home - 0.5,
        "b2b": (rows.rest_days < 1.5).astype(float),
        "rest": np.minimum(rows.rest_days.fillna(3.0), 5.0) / 5.0,
        "has_lines": has_lines.astype(float),
        "min_trend": np.log(rows.m_short.clip(lower=1) / rows.m_proj.clip(lower=1)).fillna(0.0),
    }
    return np.column_stack([np.asarray(cols[c], dtype=float) for c in CTX_FEATURES])


@dataclass
class NegBinContext:
    """log mu = log(rate x minutes) + a + X b ; X ~ Var = mu + mu^2/r. Per stat, maximum likelihood with a
    small ridge on b. Warm-started from the previous fit (weekly refits barely move)."""
    l2: float = 1.0
    params: dict[str, np.ndarray] = field(default_factory=dict)  # stat -> [a, b..., log r]
    trained_through: pd.Timestamp | None = None

    def fit(self, train: pd.DataFrame, warm: "NegBinContext | None" = None) -> "NegBinContext":
        ok = train[(train.n_games >= MIN_PRIOR_GAMES) & (train.m_proj > 0)]
        k = len(CTX_FEATURES)
        for s in STATS:
            d = ok.dropna(subset=[s, f"rate_{s}"])
            x = d[s].to_numpy()
            off = np.log(np.clip(expected_count(d, s).to_numpy(), 1e-3, None))
            X = context_matrix(d, s)
            n = len(x)

            def nll(th, x=x, off=off, X=X, n=n):
                a, b, logr = th[0], th[1:k + 1], th[-1]
                r = np.exp(logr)
                eta = off + a + X @ b
                mu = np.exp(eta)
                ll = _nb_logpmf(x, mu, r)
                # gradients: d ll/d eta = r (x - mu) / (r + mu); d ll / d log r via digamma terms
                g_eta = r * (x - mu) / (r + mu)
                g_r = (special.digamma(x + r) - special.digamma(r) + np.log(r / (r + mu)) + 1 - (r + x) / (r + mu))
                obj = -ll.mean() + self.l2 * b @ b / n
                grad = np.concatenate([[-g_eta.mean()], -(X.T @ g_eta) / n + 2 * self.l2 * b / n,
                                       [-(g_r * r).mean()]])
                return obj, grad

            x0 = warm.params[s] if warm and s in warm.params else np.r_[0.0, np.zeros(k), np.log(5.0)]
            res = optimize.minimize(nll, x0, jac=True, method="L-BFGS-B",
                                    bounds=[(-0.7, 0.7)] + [(-3, 3)] * k + [(np.log(0.1), np.log(1e4))])
            self.params[s] = res.x
        return self

    def mean_var(self, rows: pd.DataFrame, stat: str) -> tuple[np.ndarray, np.ndarray]:
        th = self.params[stat]
        k = len(CTX_FEATURES)
        off = np.log(np.clip(expected_count(rows, stat).to_numpy(), 1e-3, None))
        mu = np.exp(off + th[0] + context_matrix(rows, stat) @ th[1:k + 1])
        r = np.exp(th[-1])
        return mu, mu + mu ** 2 / r

    def p_at_least(self, rows: pd.DataFrame) -> np.ndarray:
        out = np.full(len(rows), np.nan)
        for s, idx in rows.groupby("stat").indices.items():
            sub = rows.iloc[idx]
            mu, _ = self.mean_var(sub, s)
            r = np.exp(self.params[s][-1])
            out[idx] = stats.nbinom.sf(sub.line.to_numpy() - 1, r, r / (r + mu))
        return out


# --- ladder smoothing (market only) ----------------------------------------------------------------

def ladder_smooth(m: pd.DataFrame, min_rungs: int = 3) -> pd.Series:
    """For each (game, player, stat) ladder, fit one negative binomial to the rungs' mid prices (logit
    least squares, weighted by 1/spread so tight, liquid rungs dominate) and price every rung from it.
    A rung far from its own ladder's curve is either stale or mispriced. Market data only, no history."""
    out = pd.Series(np.nan, index=m.index)
    ok = m[(m.bid > 0) & (m.ask < 1) & (m.ask > m.bid)]
    for _, lad in ok.groupby(["game_id", "player_id", "stat"]):
        if len(lad) < min_rungs:
            continue
        lad = lad.sort_values("line")
        k = lad.line.to_numpy()
        target = special.logit(lad.mid.clip(0.01, 0.99).to_numpy())
        w = 1.0 / np.maximum(lad.ask - lad.bid, 0.01).to_numpy()
        guess_mu = float(np.interp(0.5, lad.mid.to_numpy()[::-1], k[::-1])) if lad.mid.is_monotonic_decreasing else k.mean()

        def loss(th, k=k, target=target, w=w):
            mu, r = np.exp(th)
            p = np.clip(stats.nbinom.sf(k - 1, r, r / (r + mu)), 1e-4, 1 - 1e-4)
            return float(np.sum(w * (special.logit(p) - target) ** 2))

        res = optimize.minimize(loss, np.log([max(guess_mu, 0.5), 10.0]), method="L-BFGS-B",
                                bounds=[(np.log(0.2), np.log(80)), (np.log(0.5), np.log(500))])
        mu, r = np.exp(res.x)
        out.loc[lad.index] = stats.nbinom.sf(k - 1, r, r / (r + mu))
    return out
