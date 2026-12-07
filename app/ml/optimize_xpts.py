"""Train, evaluate, and run ensemble xPts models and the haul classifier."""

import argparse
import hashlib
import json
import sys
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
import sklearn
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import (
    brier_score_loss,
    log_loss,
    mean_absolute_error,
    roc_auc_score,
    root_mean_squared_error,
)

from app.db import engine
from app.ml.artifacts import save_model_artifact
from app.ml.event_context import BLOCK_GAMEWEEKS, replay_context, upstream_context
from app.ml.event_data import UPSTREAM_COLUMNS, build_event_rows, scheduled_event_rows
from app.ml.expected_points import project_fixture_points, rare_event_rates
from app.ml.features import (
    BASE_FEATURE_COLUMNS,
    FIRST_DEFCON_SEASON,
    RESULT_DELAY,
    adjust_xpts_for_availability,
)
from app.ml.minutes_model import apply_calibration, model_inputs
from app.ml.player_events import PlayerEventModel
from app.ml.points_horizon import plan_gameweeks
from app.ml.team_data import (
    build_team_features,
    forecast_coverage,
    future_team_rows,
    load_cached_schedule,
    load_fixture_archive,
)
from app.ml.xpts import completed_at
from app.ml_data.dataset import load_matches
from app.ml_data.schema import MATCH_KEY, database_deadline, season_for_deadline
from app.ml_data.sync_current import current_roster

ENSEMBLE_SCHEMA = 1
DEFAULT_ENSEMBLE_PATH = Path("data/ml-models/xpts-ensemble.json")
VALIDATION_SEASON = "2024-25"
TEST_SEASON = "2025-26"
LIVE_SEASON = "2026-27"
TRAIN_STARTS = ("2020-21", "2022-23")
MAX_ROUNDS = 600
STOPPING_ROUNDS = 35
HAUL_THRESHOLD = 10
RETURN_THRESHOLD = 8
MIN_RETURN_THRESHOLD = 5
SIMPLEX_STEP = 0.05
EPSILON = 1e-6

TREE_SETTINGS = (
    {"num_leaves": 15, "min_data_in_leaf": 150},
    {"num_leaves": 31, "min_data_in_leaf": 100},
)
COMMON_LGB_PARAMS = {
    "learning_rate": 0.05,
    "lambda_l2": 2.0,
    "feature_fraction": 0.85,
    "force_col_wise": True,
    "deterministic": True,
    "seed": 42,
    "num_threads": 4,
    "verbosity": -1,
}

DIRECT_FEATURES = (*BASE_FEATURE_COLUMNS, *UPSTREAM_COLUMNS)
HURDLE_FEATURES = (
    *BASE_FEATURE_COLUMNS,
    "p_60_given_play",
    "team_expected_goals",
    "opponent_expected_goals",
)
HAUL_FEATURES_NO_M2 = (*BASE_FEATURE_COLUMNS, *UPSTREAM_COLUMNS)
HAUL_FEATURES_WITH_M2 = (*HAUL_FEATURES_NO_M2, "xpts_decomposed")


def add_hurdle_features(rows):
    """Derive conditional duration probability for the played-only hurdle head."""
    p_play = rows["p_play"].to_numpy(dtype=float)
    p_60 = rows["p_60"].to_numpy(dtype=float)
    cond = np.divide(
        p_60, p_play, out=np.zeros_like(p_play, dtype=float), where=p_play > EPSILON
    )
    return rows.assign(p_60_given_play=np.clip(cond, 0.0, 1.0))


def simplex_grid(step=SIMPLEX_STEP):
    """Generate non-negative (w2, w3, w4) triples summing to 1.0."""
    n = round(1.0 / step)
    triples = []
    for i in range(n + 1):
        for j in range(n - i + 1):
            k = n - i - j
            triples.append((round(i * step, 4), round(j * step, 4), round(k * step, 4)))
    return triples


def blend_predictions(m2, m3, m4, weights):
    """Compute a convex linear combination of M2, M3, and M4 forecasts."""
    if len(weights) != 3:
        raise ValueError("Expected exactly three ensemble weights")
    w2, w3, w4 = (float(w) for w in weights)
    if min(w2, w3, w4) < -1e-9 or abs((w2 + w3 + w4) - 1.0) > 1e-6:
        raise ValueError("Ensemble weights must be non-negative and sum to 1")
    a2 = np.asarray(m2, dtype=float)
    a3 = np.asarray(m3, dtype=float)
    a4 = np.asarray(m4, dtype=float)
    if not (a2.shape == a3.shape == a4.shape):
        raise ValueError("All model prediction arrays must have the same shape")
    blended = w2 * a2 + w3 * a3 + w4 * a4
    if not np.isfinite(blended).all():
        raise ValueError("Blended predictions must be finite")
    return blended


def hurdle_expected_points(p_play, conditional_points, defcon_points=0.0):
    """Combine appearance probability with conditional played points plus DefCon."""
    prob = np.asarray(p_play, dtype=float)
    cond = np.asarray(conditional_points, dtype=float)
    defcon = np.asarray(defcon_points, dtype=float)
    if not (np.all((prob >= 0.0) & (prob <= 1.0)) and np.isfinite(cond).all()):
        raise ValueError("Invalid hurdle inputs")
    expected = prob * cond + defcon
    if not np.isfinite(expected).all():
        raise ValueError("Hurdle predictions must be finite")
    return expected


def enforce_haul_hierarchy(p_8, p_10):
    """Ensure 0 <= P(>=10) <= P(>=8) <= 1 element-wise."""
    a8 = np.clip(np.asarray(p_8, dtype=float), 0.0, 1.0)
    a10 = np.clip(np.asarray(p_10, dtype=float), 0.0, 1.0)
    if not (np.isfinite(a8).all() and np.isfinite(a10).all()):
        raise ValueError("Haul probabilities must be finite")
    return a8, np.minimum(a10, a8)


def enforce_return_hierarchy(p_5, p_8, p_10):
    """Ensure 0 <= P(>=10) <= P(>=8) <= P(>=5) <= 1 element-wise."""
    a5 = np.clip(np.asarray(p_5, dtype=float), 0.0, 1.0)
    a8 = np.clip(np.asarray(p_8, dtype=float), 0.0, 1.0)
    a10 = np.clip(np.asarray(p_10, dtype=float), 0.0, 1.0)
    if not (np.isfinite(a5).all() and np.isfinite(a8).all() and np.isfinite(a10).all()):
        raise ValueError("Return probabilities must be finite")
    a8 = np.minimum(a8, a5)
    a10 = np.minimum(a10, a8)
    return a5, a8, a10


def compute_regression_metrics(df, pred_col, actual_col="total_points"):
    """Compute overall, played, cold-start, selection, and price-bucket metrics."""
    pred = df[pred_col].to_numpy(dtype=float)
    actual = df[actual_col].to_numpy(dtype=float)
    err = pred - actual
    played_mask = df["minutes"].to_numpy(dtype=float) > 0
    cold_mask = df["gw"].to_numpy(dtype=int) <= 5

    def _top_k(k):
        return float(
            df.groupby("gw", group_keys=False)
            .apply(
                lambda s: s.nlargest(k, pred_col)[actual_col].mean(),
                include_groups=False,
            )
            .mean()
        )

    out = {
        "n": int(len(df)),
        "overall": {
            "mae": float(np.abs(err).mean()),
            "rmse": float(np.sqrt((err**2).mean())),
            "pearson_r": float(np.corrcoef(pred, actual)[0, 1]),
            "spearman_r": float(
                pd.Series(pred).corr(pd.Series(actual), method="spearman")
            ),
            "bias": float(err.mean()),
            "pred_mean": float(pred.mean()),
            "actual_mean": float(actual.mean()),
        },
        "played": {
            "n": int(played_mask.sum()),
            "mae": float(np.abs(err[played_mask]).mean()),
            "pearson_r": float(np.corrcoef(pred[played_mask], actual[played_mask])[0, 1]),
        },
        "cold_start_gw1_5": {
            "n": int(cold_mask.sum()),
            "mae": float(np.abs(err[cold_mask]).mean()),
            "rmse": float(np.sqrt((err[cold_mask] ** 2).mean())),
        },
        "selection": {
            "top11_avg_pts": _top_k(11),
            "captain_top1_avg_pts": _top_k(1),
        },
        "price_buckets": {},
    }
    price = df["player_value"].to_numpy(dtype=float)
    for label, lo, hi in (
        ("4.0-5.5", 0.0, 5.5),
        ("5.5-7.5", 5.5, 7.5),
        ("7.5-9.5", 7.5, 9.5),
        (">=9.5", 9.5, 100.0),
    ):
        mask = (price >= lo) & (price < hi)
        if not mask.any():
            continue
        se = err[mask]
        out["price_buckets"][label] = {
            "n": int(mask.sum()),
            "pred_mean": float(pred[mask].mean()),
            "actual_mean": float(actual[mask].mean()),
            "bias": float(se.mean()),
            "mae": float(np.abs(se).mean()),
        }
    return out


def compute_haul_metrics(df, prob_col="p_haul", label_col="is_haul"):
    """Compute binary calibration, discrimination, and captain haul metrics."""
    y = df[label_col].to_numpy(dtype=int)
    p = np.clip(df[prob_col].to_numpy(dtype=float), EPSILON, 1.0 - EPSILON)
    bins = pd.cut(p, bins=np.linspace(0, 1, 11), include_lowest=True)
    calib = (
        pd.DataFrame({"observed": y, "predicted": p})
        .groupby(bins, observed=True)
        .agg(rows=("observed", "size"), predicted=("predicted", "mean"), observed=("observed", "mean"))
        .reset_index(drop=True)
        .to_dict(orient="records")
    )
    captain_pts = float(
        df.groupby("gw", group_keys=False)
        .apply(
            lambda s: s.nlargest(1, prob_col)["total_points"].mean(),
            include_groups=False,
        )
        .mean()
    )
    top5_hit = float(
        df.groupby("gw", group_keys=False)
        .apply(lambda s: s.nlargest(5, prob_col)[label_col].mean(), include_groups=False)
        .mean()
    )
    return {
        "n": int(len(df)),
        "positive": int(y.sum()),
        "positive_rate": float(y.mean()),
        "log_loss": float(log_loss(y, p, labels=[0, 1])),
        "brier": float(brier_score_loss(y, p)),
        "roc_auc": float(roc_auc_score(y, p)),
        "captain_top1_avg_pts": captain_pts,
        "top5_haul_hit_rate": top5_hit,
        "calibration": calib,
    }


def _decomposed_predictions(history, context_rows, event_model):
    parts = []
    for (_, _), targets in context_rows.groupby(
        ["season", (context_rows["gw"] - 1) // BLOCK_GAMEWEEKS], sort=True
    ):
        events = event_model.predict(targets)
        points = project_fixture_points(
            targets, events, rare_event_rates(targets, history)
        )
        parts.append(points)
    return pd.concat(parts).sort_index()


def _internal_split(train_df):
    latest = train_df["season"].max()
    early = train_df.loc[train_df["season"].eq(latest) & train_df["gw"].ge(31)]
    cutoff = early["feature_cutoff"].min()
    fit = train_df.loc[
        train_df["kickoff_time"].add(RESULT_DELAY).lt(cutoff)
        & (train_df["season"].lt(latest) | train_df["gw"].lt(31))
    ]
    return fit, early


def _fit_lgb_regressor(fit_df, early_df, feature_cols, target_col, objective, tree_cfg):
    params = {**COMMON_LGB_PARAMS, **tree_cfg, "objective": objective}
    if objective == "huber":
        params["alpha"] = 2.0
        params["metric"] = "huber"
    else:
        params["metric"] = "rmse"
    fit_ds = lgb.Dataset(model_inputs(fit_df, feature_cols), label=fit_df[target_col])
    early_ds = lgb.Dataset(
        model_inputs(early_df, feature_cols),
        label=early_df[target_col],
        reference=fit_ds,
    )
    return lgb.train(
        params,
        fit_ds,
        num_boost_round=MAX_ROUNDS,
        valid_sets=[early_ds],
        callbacks=[lgb.early_stopping(STOPPING_ROUNDS, verbose=False)],
    )


def _fit_lgb_binary(fit_df, early_df, feature_cols, target_col, tree_cfg):
    params = {
        **COMMON_LGB_PARAMS,
        **tree_cfg,
        "objective": "binary",
        "metric": "binary_logloss",
    }
    fit_ds = lgb.Dataset(model_inputs(fit_df, feature_cols), label=fit_df[target_col])
    early_ds = lgb.Dataset(
        model_inputs(early_df, feature_cols),
        label=early_df[target_col],
        reference=fit_ds,
    )
    return lgb.train(
        params,
        fit_ds,
        num_boost_round=MAX_ROUNDS,
        valid_sets=[early_ds],
        callbacks=[lgb.early_stopping(STOPPING_ROUNDS, verbose=False)],
    )


def _select_direct_model(train_df, val_df):
    candidates = []
    best = None
    x_val = model_inputs(val_df, DIRECT_FEATURES)
    val_defcon = np.where(
        val_df["season"].ge(FIRST_DEFCON_SEASON), val_df["defcon_points_pred"], 0.0
    )
    for start in TRAIN_STARTS:
        sub = train_df.loc[train_df["season"].ge(start)]
        fit_df, early_df = _internal_split(sub)
        for objective in ("regression", "huber"):
            for cfg in TREE_SETTINGS:
                booster = _fit_lgb_regressor(
                    fit_df, early_df, DIRECT_FEATURES, "base_points", objective, cfg
                )
                pred_val = booster.predict(x_val) + val_defcon
                rmse = float(root_mean_squared_error(val_df["total_points"], pred_val))
                mae = float(mean_absolute_error(val_df["total_points"], pred_val))
                cand = {
                    "first_season": start,
                    "objective": objective,
                    "settings": cfg,
                    "best_iteration": int(booster.best_iteration),
                    "val_rmse": rmse,
                    "val_mae": mae,
                }
                candidates.append(cand)
                if best is None or (rmse, mae) < (best["val_rmse"], best["val_mae"]):
                    best = {
                        **cand,
                        "features": list(DIRECT_FEATURES),
                        "booster": booster.model_to_string(),
                        "val_pred": pred_val,
                    }
    return best, candidates


def _select_hurdle_model(train_df, val_df):
    candidates = []
    best = None
    val_h = add_hurdle_features(val_df)
    x_val = model_inputs(val_h, HURDLE_FEATURES)
    val_defcon = np.where(
        val_df["season"].ge(FIRST_DEFCON_SEASON), val_df["defcon_points_pred"], 0.0
    )
    for start in TRAIN_STARTS:
        sub = train_df.loc[train_df["season"].ge(start) & train_df["minutes"].gt(0)]
        sub = add_hurdle_features(sub)
        fit_df, early_df = _internal_split(sub)
        for objective in ("regression", "huber"):
            for cfg in TREE_SETTINGS:
                booster = _fit_lgb_regressor(
                    fit_df, early_df, HURDLE_FEATURES, "base_points", objective, cfg
                )
                cond_val = booster.predict(x_val)
                pred_val = hurdle_expected_points(
                    val_df["p_play"], cond_val, val_defcon
                )
                rmse = float(root_mean_squared_error(val_df["total_points"], pred_val))
                mae = float(mean_absolute_error(val_df["total_points"], pred_val))
                cand = {
                    "first_season": start,
                    "objective": objective,
                    "settings": cfg,
                    "best_iteration": int(booster.best_iteration),
                    "val_rmse": rmse,
                    "val_mae": mae,
                }
                candidates.append(cand)
                if best is None or (rmse, mae) < (best["val_rmse"], best["val_mae"]):
                    best = {
                        **cand,
                        "features": list(HURDLE_FEATURES),
                        "booster": booster.model_to_string(),
                        "val_pred": pred_val,
                    }
    return best, candidates


def _select_haul_model(train_df, val_df, label_col="is_haul"):
    candidates = []
    best = None
    val_early = val_df.loc[val_df["gw"].le(19)]
    val_late = val_df.loc[val_df["gw"].gt(19)]
    val_early = val_early.loc[
        val_early["kickoff_time"].add(RESULT_DELAY).lt(val_late["feature_cutoff"].min())
    ]

    for start in TRAIN_STARTS:
        sub = train_df.loc[train_df["season"].ge(start)]
        fit_df, early_df = _internal_split(sub)
        for use_m2 in (False, True):
            feats = HAUL_FEATURES_WITH_M2 if use_m2 else HAUL_FEATURES_NO_M2
            for cfg in TREE_SETTINGS:
                booster = _fit_lgb_binary(
                    fit_df, early_df, feats, label_col, cfg
                )
                raw_early = booster.predict(model_inputs(val_early, feats))
                iso = IsotonicRegression(out_of_bounds="clip").fit(
                    raw_early, val_early[label_col]
                )
                mapping = {
                    "input": iso.X_thresholds_.tolist(),
                    "output": iso.y_thresholds_.tolist(),
                }
                raw_late = booster.predict(model_inputs(val_late, feats))
                cal_late = apply_calibration(raw_late, mapping)
                for cal_mode, probs in (("raw", raw_late), ("isotonic", cal_late)):
                    p_clip = np.clip(probs, EPSILON, 1.0 - EPSILON)
                    ll = float(log_loss(val_late[label_col], p_clip, labels=[0, 1]))
                    br = float(brier_score_loss(val_late[label_col], p_clip))
                    auc = float(roc_auc_score(val_late[label_col], p_clip))
                    cand = {
                        "first_season": start,
                        "use_m2": use_m2,
                        "settings": cfg,
                        "calibration_mode": cal_mode,
                        "best_iteration": int(booster.best_iteration),
                        "val_late_log_loss": ll,
                        "val_late_brier": br,
                        "val_late_auc": auc,
                    }
                    candidates.append(cand)
                    if best is None or (ll, br) < (
                        best["val_late_log_loss"],
                        best["val_late_brier"],
                    ):
                        raw_full = booster.predict(model_inputs(val_df, feats))
                        full_probs = (
                            apply_calibration(raw_full, mapping)
                            if cal_mode == "isotonic"
                            else raw_full
                        )
                        best = {
                            **cand,
                            "label_col": label_col,
                            "features": list(feats),
                            "booster": booster.model_to_string(),
                            "calibration": mapping if cal_mode == "isotonic" else None,
                            "val_prob": np.clip(full_probs, 0.0, 1.0),
                        }
    return best, candidates


class EnsembleXptsModel:
    """Combined xPts predictor (M2 + M3 + M4 simplex) and P(>=5), P(>=8), P(>=10) heads."""

    def __init__(self, artifact):
        if artifact["schema"] != ENSEMBLE_SCHEMA:
            raise ValueError("Unsupported ensemble xPts schema")
        self.artifact = artifact
        self.direct_booster = lgb.Booster(model_str=artifact["m3_direct"]["booster"])
        self.hurdle_booster = lgb.Booster(model_str=artifact["m4_hurdle"]["booster"])
        self.haul_5_booster = lgb.Booster(model_str=artifact["haul_5"]["booster"])
        self.haul_8_booster = lgb.Booster(model_str=artifact["haul_8"]["booster"])
        self.haul_booster = lgb.Booster(model_str=artifact["haul"]["booster"])

    @classmethod
    def load(cls, path=DEFAULT_ENSEMBLE_PATH):
        return cls(json.loads(Path(path).read_text(encoding="utf-8")))

    def _predict_binary_head(self, booster, head_cfg, haul_ctx):
        raw = booster.predict(
            model_inputs(haul_ctx, head_cfg["features"]),
            validate_features=True,
            num_threads=4,
        )
        return np.clip(apply_calibration(raw, head_cfg["calibration"]), 0.0, 1.0)

    def predict(self, context_rows, m2_points):
        """Predict M2, M3, M4, ensemble xPts, p_haul_8, and p_haul_10 per fixture row."""
        if not context_rows[MATCH_KEY].equals(m2_points[MATCH_KEY]):
            raise ValueError("Context and decomposed M2 rows must align")
        defcon = np.where(
            context_rows["season"].ge(FIRST_DEFCON_SEASON),
            m2_points["defcon_points"].to_numpy(dtype=float),
            0.0,
        )
        m2_raw = m2_points["xpts_raw"].to_numpy(dtype=float)

        m3_feats = self.artifact["m3_direct"]["features"]
        m3_raw = (
            self.direct_booster.predict(
                model_inputs(context_rows, m3_feats), validate_features=True, num_threads=4
            )
            + defcon
        )

        hurdle_ctx = add_hurdle_features(context_rows)
        m4_feats = self.artifact["m4_hurdle"]["features"]
        cond_pts = self.hurdle_booster.predict(
            model_inputs(hurdle_ctx, m4_feats), validate_features=True, num_threads=4
        )
        m4_raw = hurdle_expected_points(
            context_rows["p_play"].to_numpy(dtype=float), cond_pts, defcon
        )

        weights = self.artifact["ensemble"]["weights"]
        ens_raw = blend_predictions(m2_raw, m3_raw, m4_raw, weights)

        haul_ctx = context_rows.assign(xpts_decomposed=m2_raw)
        p_5 = self._predict_binary_head(
            self.haul_5_booster, self.artifact["haul_5"], haul_ctx
        )
        p_8 = self._predict_binary_head(
            self.haul_8_booster, self.artifact["haul_8"], haul_ctx
        )
        p_10 = self._predict_binary_head(
            self.haul_booster, self.artifact["haul"], haul_ctx
        )
        p_5, p_8, p_10 = enforce_return_hierarchy(p_5, p_8, p_10)
        return pd.DataFrame(
            {
                "xpts_m2": m2_raw,
                "xpts_m3": m3_raw,
                "xpts_m4": m4_raw,
                "xpts_ensemble": ens_raw,
                "p_haul_5": p_5,
                "p_haul_8": p_8,
                "p_haul_10": p_10,
                "p_haul": p_10,
            },
            index=context_rows.index,
        )


def _prepare_dataset(conn, event_model, *, max_season=None):
    matches = load_matches(conn)
    archive, deadlines, snapshots = load_fixture_archive(conn)
    if max_season is not None:
        matches = matches.loc[matches["season"].le(max_season)]
        archive = archive.loc[archive["season"].le(max_season)]
    history = build_event_rows(matches, deadlines, snapshots, include_rare=True)
    teams = build_team_features(archive, deadlines, snapshots)
    ctx = replay_context(history, teams)
    m2 = _decomposed_predictions(history, ctx, event_model)
    merged = ctx.join(
        m2[["xpts_raw", "defcon_points"]].rename(
            columns={"xpts_raw": "xpts_decomposed", "defcon_points": "defcon_points_pred"}
        )
    )
    merged["is_haul_5"] = merged["total_points"].ge(MIN_RETURN_THRESHOLD).astype(int)
    merged["is_haul_8"] = merged["total_points"].ge(RETURN_THRESHOLD).astype(int)
    merged["is_haul"] = merged["total_points"].ge(HAUL_THRESHOLD).astype(int)
    return merged, m2, history, teams


def train_ensemble(conn, event_model):
    """Run validation experiments on 2024-25 and save the winning ensemble artifact."""
    data, m2_all, _, _ = _prepare_dataset(conn, event_model, max_season=TEST_SEASON)
    train_df = data.loc[data["season"].lt(VALIDATION_SEASON)].copy()
    val_df = data.loc[data["season"].eq(VALIDATION_SEASON)].copy()

    # Keep only fixtures completed prior to validation cutoff
    train_df = train_df.loc[
        train_df["kickoff_time"].add(RESULT_DELAY).lt(val_df["feature_cutoff"].min())
    ]

    print("Training M3 (direct base_points)...", file=sys.stderr, flush=True)
    m3_best, m3_cands = _select_direct_model(train_df, val_df)
    print("Training M4 (hurdle base_points | played)...", file=sys.stderr, flush=True)
    m4_best, m4_cands = _select_hurdle_model(train_df, val_df)

    val_m2 = val_df["xpts_decomposed"].to_numpy(dtype=float)
    val_m3 = m3_best["val_pred"]
    val_m4 = m4_best["val_pred"]
    val_y = val_df["total_points"].to_numpy(dtype=float)
    val_gws = val_df["gw"].to_numpy(dtype=int)

    def _top11_for(pred_arr):
        tmp = pd.DataFrame({"gw": val_gws, "p": pred_arr, "y": val_y})
        return float(
            tmp.groupby("gw", group_keys=False)
            .apply(lambda s: s.nlargest(11, "p")["y"].mean(), include_groups=False)
            .mean()
        )

    best_blend = None
    for w in simplex_grid():
        blended = blend_predictions(val_m2, val_m3, val_m4, w)
        rmse = float(root_mean_squared_error(val_y, blended))
        mae = float(mean_absolute_error(val_y, blended))
        key = (round(rmse, 7), round(mae, 7))
        if best_blend is None or key < best_blend["key"]:
            best_blend = {"weights": list(w), "rmse": rmse, "mae": mae, "pred": blended, "key": key}
    # Refine tie-breaking if multiple within 1e-6 RMSE
    val_eval = val_df.assign(
        xpts_m2=val_m2,
        xpts_m3=val_m3,
        xpts_m4=val_m4,
        xpts_ensemble=best_blend["pred"],
    )

    print("Training 5-point return classifier P(total_points >= 5)...", file=sys.stderr, flush=True)
    haul5_best, haul5_cands = _select_haul_model(train_df, val_df, label_col="is_haul_5")
    print("Training 8-point return classifier P(total_points >= 8)...", file=sys.stderr, flush=True)
    haul8_best, haul8_cands = _select_haul_model(train_df, val_df, label_col="is_haul_8")
    print("Training Haul classifier P(total_points >= 10)...", file=sys.stderr, flush=True)
    haul_best, haul_cands = _select_haul_model(train_df, val_df, label_col="is_haul")
    p_5_val, p_8_val, p_10_val = enforce_return_hierarchy(
        haul5_best["val_prob"], haul8_best["val_prob"], haul_best["val_prob"]
    )
    val_eval = val_eval.assign(
        p_haul_5=p_5_val, p_haul_8=p_8_val, p_haul_10=p_10_val, p_haul=p_10_val
    )

    val_comparison = {
        "M2_decomposed_upgraded": compute_regression_metrics(val_eval, "xpts_m2"),
        "M3_direct": compute_regression_metrics(val_eval, "xpts_m3"),
        "M4_hurdle": compute_regression_metrics(val_eval, "xpts_m4"),
        "M5_ensemble": compute_regression_metrics(val_eval, "xpts_ensemble"),
        "haul_5_classifier": compute_haul_metrics(val_eval, "p_haul_5", "is_haul_5"),
        "haul_8_classifier": compute_haul_metrics(val_eval, "p_haul_8", "is_haul_8"),
        "haul_classifier": compute_haul_metrics(val_eval, "p_haul_10", "is_haul"),
    }

    artifact = {
        "schema": ENSEMBLE_SCHEMA,
        "upstream_event_model": event_model.artifact["model_version"],
        "validation_season": VALIDATION_SEASON,
        "test_season": TEST_SEASON,
        "m3_direct": {
            key: value for key, value in m3_best.items() if key != "val_pred"
        },
        "m4_hurdle": {
            key: value for key, value in m4_best.items() if key != "val_pred"
        },
        "ensemble": {
            "weights": best_blend["weights"],
            "weight_order": ["M2_decomposed", "M3_direct", "M4_hurdle"],
            "val_rmse": best_blend["rmse"],
            "val_mae": best_blend["mae"],
            "val_top11_avg_pts": _top11_for(best_blend["pred"]),
        },
        "haul_5": {
            key: value for key, value in haul5_best.items() if key != "val_prob"
        },
        "haul_8": {
            key: value for key, value in haul8_best.items() if key != "val_prob"
        },
        "haul": {
            key: value for key, value in haul_best.items() if key != "val_prob"
        },
        "validation_comparison": val_comparison,
        "candidates": {
            "m3_direct": m3_cands,
            "m4_hurdle": m4_cands,
            "haul_5": haul5_cands,
            "haul_8": haul8_cands,
            "haul": haul_cands,
        },
        "versions": {
            "lightgbm": lgb.__version__,
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "python": sys.version.split()[0],
            "scikit_learn": sklearn.__version__,
        },
    }
    artifact["model_version"] = (
        "xpts-ens-"
        + hashlib.sha256(json.dumps(artifact, sort_keys=True).encode()).hexdigest()[:16]
    )
    return artifact


def evaluate_test(conn, event_model, ens_model):
    """Run ONE final evaluation on 2025-26 holdout and 2026-27 live archive."""
    data, m2_all, _, _ = _prepare_dataset(conn, event_model)
    eval_seasons = (TEST_SEASON, LIVE_SEASON)
    sub = data.loc[data["season"].isin(eval_seasons)].copy()
    m2_sub = m2_all.loc[sub.index]
    preds = ens_model.predict(sub, m2_sub)
    sub = sub.join(preds)
    # Apply availability adjustment on live where snapshots exist
    sub["xpts_adjusted"] = adjust_xpts_for_availability(
        sub["xpts_ensemble"], sub
    )
    output = {"model_version": ens_model.artifact["model_version"], "seasons": {}}
    for season in eval_seasons:
        s_df = sub.loc[sub["season"].eq(season)]
        if s_df.empty:
            continue
        output["seasons"][season] = {
            "M2_decomposed_upgraded": compute_regression_metrics(s_df, "xpts_m2"),
            "M3_direct": compute_regression_metrics(s_df, "xpts_m3"),
            "M4_hurdle": compute_regression_metrics(s_df, "xpts_m4"),
            "M5_ensemble_raw": compute_regression_metrics(s_df, "xpts_ensemble"),
            "M5_ensemble_adjusted": compute_regression_metrics(s_df, "xpts_adjusted"),
            "haul_5_classifier": compute_haul_metrics(s_df, "p_haul_5", "is_haul_5"),
            "haul_8_classifier": compute_haul_metrics(s_df, "p_haul_8", "is_haul_8"),
            "haul_classifier": compute_haul_metrics(s_df, "p_haul_10", "is_haul"),
        }
    return output


def live_predict(conn, event_model, ens_model, as_of, horizon=1, gw=None):
    """Forecast upcoming fixture and GW xPts + p_haul as of a UTC timestamp."""
    first = database_deadline(conn)
    if first is None:
        raise ValueError("MySQL has no current season deadline")
    season = season_for_deadline(first)
    archive, deadlines, snapshots = load_fixture_archive(conn)
    schedule = load_cached_schedule(conn, season)
    official = deadlines.loc[
        deadlines["season"].eq(season) & deadlines["deadline_source"].eq("events"),
        ["gw", "deadline_time"],
    ].copy()
    official["deadline_time"] = pd.to_datetime(
        official["deadline_time"], utc=True
    ).dt.tz_convert(None)
    weeks, targets, _, _ = plan_gameweeks(schedule, official, as_of, horizon, gw)
    roster = current_roster(conn, season)
    coverage = forecast_coverage(
        archive.loc[archive["season"].eq(season)], schedule, as_of
    )
    history_matches = completed_at(load_matches(conn), as_of)
    archive_history = completed_at(archive, as_of)
    prior_seasons = sorted(s for s in archive_history["season"].unique() if s < season)
    previous_clubs = (
        set(archive_history.loc[archive_history["season"].eq(prior_seasons[-1]), "home_team"])
        | set(archive_history.loc[archive_history["season"].eq(prior_seasons[-1]), "away_team"])
        if prior_seasons
        else None
    )
    history = build_event_rows(history_matches, deadlines, snapshots, include_rare=True)
    teams = build_team_features(archive_history, deadlines, snapshots)
    target_teams = future_team_rows(
        archive_history.loc[archive_history["season"].eq(season)],
        targets,
        deadlines,
        snapshots,
        as_of,
        previous_clubs=previous_clubs,
    )
    players = scheduled_event_rows(
        roster,
        history_matches,
        target_teams,
        deadlines,
        snapshots,
        as_of,
        include_rare=True,
    )
    context = upstream_context(history, teams, players, target_teams)
    events = event_model.predict(context)
    m2 = project_fixture_points(context, events, rare_event_rates(context, history))
    ens = ens_model.predict(context, m2)
    combined = context[
        [*MATCH_KEY, "gw", "position", "team_name", "opponent_name", "was_home", "player_value", "status", "chance_of_playing_next_round"]
    ].join(ens)
    combined["p_play"] = events["p_play"]
    combined["xpts_adjusted"] = adjust_xpts_for_availability(
        combined["xpts_ensemble"], combined
    )
    combined["p_haul_5_adjusted"] = adjust_xpts_for_availability(
        combined["p_haul_5"], combined
    )
    combined["p_haul_8_adjusted"] = adjust_xpts_for_availability(
        combined["p_haul_8"], combined
    )
    combined["p_haul_10_adjusted"] = adjust_xpts_for_availability(
        combined["p_haul_10"], combined
    )
    combined["p_haul_adjusted"] = combined["p_haul_10_adjusted"]
    web_names = pd.read_sql("SELECT id AS element, web_name, ep_next FROM players", conn)
    combined = combined.merge(web_names, on="element", how="left")
    return {
        "model_version": ens_model.artifact["model_version"],
        "season": season,
        "as_of": as_of.tz_localize("UTC").isoformat(),
        "gameweeks": weeks["gw"].tolist(),
        **coverage,
        "predictions": json.loads(
            combined.sort_values(["gw", "xpts_adjusted"], ascending=[True, False]).to_json(
                orient="records", date_format="iso"
            )
        ),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("train", "evaluate-test", "predict"))
    parser.add_argument("--model", type=Path, default=DEFAULT_ENSEMBLE_PATH)
    parser.add_argument("--gw", type=int)
    parser.add_argument("--horizon", type=int, default=1)
    parser.add_argument("--as-of", help="ISO 8601 UTC cutoff")
    args = parser.parse_args()

    event_model = PlayerEventModel.load()
    with engine.connect() as conn:
        if args.action == "train":
            artifact = train_ensemble(conn, event_model)
            save_model_artifact(args.model, artifact)
            result = {
                "model_version": artifact["model_version"],
                "path": str(args.model),
                "ensemble": artifact["ensemble"],
                "validation_comparison": artifact["validation_comparison"],
            }
        elif args.action == "evaluate-test":
            ens_model = EnsembleXptsModel.load(args.model)
            result = evaluate_test(conn, event_model, ens_model)
        else:
            ens_model = EnsembleXptsModel.load(args.model)
            now = (
                pd.to_datetime(args.as_of, utc=True)
                if args.as_of
                else pd.Timestamp.now(tz="UTC")
            )
            result = live_predict(
                conn, event_model, ens_model, now.tz_convert(None), args.horizon, args.gw
            )
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
