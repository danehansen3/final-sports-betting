"""Minimal model registry: versioned joblib artifacts + JSON metadata under data/models/<name>/.
The newest version is the production model unless one is explicitly promoted (models/<name>/PRODUCTION)."""

import json
from dataclasses import asdict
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
