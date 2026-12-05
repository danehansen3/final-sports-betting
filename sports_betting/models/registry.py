"""Minimal model registry: versioned joblib artifacts + JSON metadata under data/models/<name>/.
The newest version is the production model unless one is explicitly promoted (models/<name>/PRODUCTION)."""

import json
from dataclasses import asdict
from datetime import datetime
from pathlib import Path

import joblib
import pandas as pd

from sports_betting.common.config import get_settings
from sports_betting.common.timeutil import utcnow
from sports_betting.features.build import FeatureFrame
from sports_betting.models.core import FittedModel, ModelSpec, fit


def models_dir() -> Path:
    return get_settings().raw_dir.parent / "models"


def train_production(ff: FeatureFrame, spec: ModelSpec) -> tuple[str, Path]:
    """Fit on every completed game (same eligibility rule as walk-forward) and save a new version."""
    train = ff.games[ff.games.final & ff.games.prev_final]
    model = fit(spec, train, ff.feature_cols)
    version = utcnow().strftime("%Y%m%dT%H%M%SZ")
    d = models_dir() / spec.name
    d.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, d / f"{version}.joblib")
    meta = {"name": spec.name, "version": version, "spec": asdict(spec), "features": model.features,
            "train_games": len(train), "trained_through": str(pd.Timestamp(train.scheduled_at.max()))}
    (d / f"{version}.json").write_text(json.dumps(meta, indent=2))
    return version, d / f"{version}.joblib"


def promote(name: str, version: str) -> None:
    (models_dir() / name / "PRODUCTION").write_text(version)


def load_production(name: str) -> tuple[str, FittedModel] | None:
    d = models_dir() / name
    if not d.exists():
        return None
    pinned = d / "PRODUCTION"
    if pinned.exists():
        version = pinned.read_text().strip()
    else:
        versions = sorted(p.stem for p in d.glob("*.joblib"))
        if not versions:
            return None
        version = versions[-1]
    return version, joblib.load(d / f"{version}.joblib")


def latest_version_age_days(name: str) -> float | None:
    d = models_dir() / name
    versions = sorted(p.stem for p in d.glob("*.joblib")) if d.exists() else []
    if not versions:
        return None
    trained = pd.Timestamp(datetime.strptime(versions[-1], "%Y%m%dT%H%M%SZ"), tz="UTC")
    return (pd.Timestamp(utcnow()) - trained).total_seconds() / 86400


def retrain_if_stale(retrain_days: int) -> str | None:
    """Same cadence as WalkForwardConfig.retrain_days, so live models are as fresh as backtested ones.
    Only retrains a model that already exists (the first one is trained deliberately with `sb train`)."""
    from sports_betting.db.session import get_engine
    from sports_betting.features.build import build_features
    from sports_betting.models.core import DEFAULT_SPECS

    name = get_settings().production_model
    age = latest_version_age_days(name)
    if age is None or age < retrain_days or (models_dir() / name / "PRODUCTION").exists():
        return None  # nothing trained yet, still fresh, or a version is pinned on purpose
    version, _ = train_production(build_features(get_engine()), DEFAULT_SPECS[name])
    return version
