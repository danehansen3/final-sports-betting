"""Model definitions. Every model maps a feature frame to P(home win) and is fitted only on games
that tipped before the prediction window (enforced by the walk-forward driver, not here)."""

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from sports_betting.models.linear import MarketLogit

P_CLIP = (0.01, 0.99)
MAX_MISSING = 0.5  # drop a feature if more than this share of training rows lack it
MIN_MARKET_TRAIN = 500  # market-based models need at least this many training games with a market price


@dataclass
class ModelSpec:
    name: str
    kind: str  # elo | market | logreg | hgb | anchored | decorr
    features: list[str] | None = None  # None -> the frame's default feature list
    params: dict = field(default_factory=dict)


class FittedModel:
    def __init__(self, spec: ModelSpec, features: list[str], estimator=None, calibrator=None):
        self.spec, self.features, self.estimator, self.calibrator = spec, features, estimator, calibrator

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        if self.spec.kind == "elo":
            p = df["elo_p_home"].to_numpy(dtype=float)
        elif self.spec.kind == "market":
            p = df["market_p_home"].to_numpy(dtype=float)
        elif self.spec.kind in ("anchored", "decorr"):
            # needs the market prior; games without one get NaN (scored/bet only where a market exists)
            m = df["market_p_home"].to_numpy(dtype=float)
            p = np.full(len(df), np.nan)
            ok = ~np.isnan(m)
            if ok.any() and self.estimator is not None:
                p[ok] = self.estimator.predict(df.loc[ok, self.features].to_numpy(dtype=float), m[ok])
        else:
            p = self.estimator.predict_proba(df[self.features].to_numpy(dtype=float))[:, 1]
            if self.calibrator is not None:
                p = self.calibrator.predict(p)
        return np.clip(p, *P_CLIP)


def usable_features(train: pd.DataFrame, candidates: list[str]) -> list[str]:
    """Features with enough coverage in the training window. A feature that only exists for recent
    seasons (e.g. injury-based) is excluded until history covers the window, keeping backtests honest."""
    return [c for c in candidates if c in train and train[c].isna().mean() <= MAX_MISSING]


def fit(spec: ModelSpec, train: pd.DataFrame, default_features: list[str]) -> FittedModel:
    if spec.kind in ("elo", "market"):
        return FittedModel(spec, [])
    if spec.kind in ("anchored", "decorr"):
        train = train[train["market_p_home"].notna()]
        if len(train) < MIN_MARKET_TRAIN:  # e.g. seasons before market prices exist: no model, no predictions
            return FittedModel(spec, [])
        feats = usable_features(train, [c for c in (spec.features or default_features) if c != "market_p_home"])
        est = MarketLogit(anchored=spec.kind == "anchored", gamma=spec.params.get("gamma", 0.0),
                          l2=spec.params.get("l2", 50.0))
        est.fit(train[feats].to_numpy(dtype=float), train["y"].to_numpy(dtype=float),
                train["market_p_home"].to_numpy(dtype=float))
        return FittedModel(spec, feats, est)
    feats = usable_features(train, spec.features or default_features)
    X, y = train[feats].to_numpy(dtype=float), train["y"].to_numpy(dtype=float)
    if spec.kind == "logreg":
        est = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                            LogisticRegression(C=spec.params.get("C", 0.1), max_iter=2000))
        est.fit(X, y)
        return FittedModel(spec, feats, est)
    if spec.kind == "hgb":
        # Fit on the earlier 85% of the window, calibrate (isotonic) on the most recent 15%.
        cut = int(len(train) * 0.85)
        est = HistGradientBoostingClassifier(
            max_depth=spec.params.get("max_depth", 3), learning_rate=spec.params.get("learning_rate", 0.03),
            max_iter=spec.params.get("max_iter", 300), l2_regularization=spec.params.get("l2", 1.0),
            min_samples_leaf=spec.params.get("min_samples_leaf", 100), random_state=0)
        est.fit(X[:cut], y[:cut])
        cal = IsotonicRegression(out_of_bounds="clip", y_min=P_CLIP[0], y_max=P_CLIP[1])
        cal.fit(est.predict_proba(X[cut:])[:, 1], y[cut:])
        return FittedModel(spec, feats, est, cal)
    raise ValueError(f"unknown model kind {spec.kind}")


DEFAULT_SPECS = {
    "elo": ModelSpec("elo", "elo"),
    "market": ModelSpec("market", "market"),
    "logreg": ModelSpec("logreg", "logreg"),
    "hgb": ModelSpec("hgb", "hgb"),
    "anchored": ModelSpec("anchored", "anchored", params={"l2": 50.0}),
    "decorr": ModelSpec("decorr", "decorr", params={"gamma": 0.5, "l2": 1.0}),
}
