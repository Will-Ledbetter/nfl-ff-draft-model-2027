"""Shared model code: Ridge + gradient boosting blend (used by the notebooks and scripts)."""
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from features_v2 import feature_columns

POSITIONS = ["QB", "RB", "TE", "WR"]


def prep(m):
    """Add one-hot position columns."""
    d = pd.get_dummies(m.position, prefix="pos").reindex(columns=[f"pos_{p}" for p in POSITIONS], fill_value=0)
    return pd.concat([m, d], axis=1)


def ridge():
    return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), Ridge(alpha=10))


def hgb(**kw):
    p = dict(max_depth=3, learning_rate=0.05, max_iter=200, min_samples_leaf=20, random_state=0)
    p.update(kw)
    return HistGradientBoostingRegressor(**p)


def blend_fit_predict(tr, te, F=None):
    F = F or feature_columns(tr)
    a = ridge().fit(tr[F], tr.target_pts).predict(te[F])
    b = hgb().fit(tr[F], tr.target_pts).predict(te[F])
    return (a + b) / 2
