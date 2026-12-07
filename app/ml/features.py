"""Build a player-fixture feature table as of each Gameweek deadline."""

from functools import partial

import numpy as np
import pandas as pd
from sqlalchemy import text

from app.db import engine
from app.ml_data.dataset import load_matches, split_by_season, validate_season_order
from app.ml_data.schema import MATCH_KEY, database_deadline, season_for_deadline

WEEK_KEY = ["season", "gw"]
SNAPSHOT_KEY = [*WEEK_KEY, "element"]
WINDOWS = (3, 6, 10)
FIRST_TRAINING_SEASON = "2020-21"
FIRST_DEFCON_SEASON = "2025-26"
DEFCON_THRESHOLDS = {"DEF": 10, "MID": 12, "FWD": 12}
PLAYER_POSITIONS = ("GK", *DEFCON_THRESHOLDS)
DEFCON_POINTS = 2
FALLBACK_LEAD = pd.Timedelta(hours=2)
RESULT_DELAY = np.timedelta64(3, "h")
EWMA_DECAY = 0.8

PLAYER_STATS = (
    "points",
    "base_points",
    "minutes",
    "starts",
    "xg",
    "xa",
    "ict_index",
    "threat",
    "creativity",
    "bps",
    "goals_scored",
    "assists",
    "saves",
    "played",
    "played_60",
    "clean_sheet_given_60",
    "defensive_contribution",
    "defcon_rate",
)
EWMA_STATS = ("points", "base_points", "minutes", "xg", "xa")
PER90_STATS = ("xg", "xa", "saves")
TEAM_STATS = ("goals_for", "goals_against", "shots_on_target_proxy", "xgc")
PRICE_COLUMNS = ("player_value", "value_vs_position")
PRIOR_SEASON_COLUMNS = (
    "prev_season_minutes",
    "prev_season_base_points_per90",
    "prev_season_xg_per90",
    "prev_season_xa_per90",
    "prev_season_goals_per90",
    "prev_season_assists_per90",
)
LAG1_COLUMNS = ("selected_lag1", "transfers_balance_lag1")
PLAYER_COLUMNS = (
    "player_rest_days",
    *LAG1_COLUMNS,
    *(f"{stat}_ewma" for stat in EWMA_STATS),
    *(
        f"{stat}_{size}"
        for size in WINDOWS
        for stat in (
            "prior_matches",
            *PLAYER_STATS,
            "xg_count",
            "xa_count",
            *(f"{stat}_per90" for stat in PER90_STATS),
        )
    ),
)
TEAM_COLUMNS = (
    "rest_days",
    *(f"{stat}_{size}" for size in WINDOWS for stat in ("prior_matches", *TEAM_STATS)),
)
SNAPSHOT_COLUMNS = ("status", "chance_of_playing_next_round", "snapshot_age_hours")
FEATURE_COLUMNS = (
    "position",
    "was_home",
    *PRICE_COLUMNS,
    *PRIOR_SEASON_COLUMNS,
    *PLAYER_COLUMNS,
    *(f"{side}_{stat}" for side in ("team", "opponent") for stat in TEAM_COLUMNS),
)
BASE_FEATURE_COLUMNS = tuple(
    name
    for name in FEATURE_COLUMNS
    if not name.startswith(("points_", "defensive_contribution_", "defcon_rate_"))
)
TARGET_COLUMNS = (
    "total_points",
    "minutes",
    "base_points",
    "defcon_points",
    "is_defcon",
)
CONTEXT_COLUMNS = (
    *MATCH_KEY,
    "gw",
    "player_key",
    "kickoff_time",
    "feature_cutoff",
    "deadline_source",
    "team_name",
    "opponent_name",
    *SNAPSHOT_COLUMNS,
)


def _utc(values):
    return pd.to_datetime(values, utc=True).dt.tz_convert(None)


def week_cutoffs(rows, deadlines=None, snapshots=None):
    weeks = rows.groupby(WEEK_KEY, as_index=False)["kickoff_time"].min()
    weeks["feature_cutoff"] = weeks["kickoff_time"] - FALLBACK_LEAD
    weeks["deadline_source"] = "estimated"
    sources = []
    if snapshots is not None and not snapshots.empty:
        candidates = snapshots[WEEK_KEY].assign(
            deadline_time=_utc(snapshots["deadline_time"]),
            captured_at=_utc(snapshots["captured_at"]),
        )
        advertised = candidates[candidates["captured_at"] < candidates["deadline_time"]]
        sources.append(
            advertised.groupby(WEEK_KEY, as_index=False)["deadline_time"]
            .min()
            .assign(deadline_source="snapshot")
        )
    if deadlines is not None and not deadlines.empty:
        sources.append(deadlines.assign(deadline_time=_utc(deadlines["deadline_time"])))
    if sources:
        # Apply candidates in priority order. A recorded kickoff can invalidate a deadline.
        official = pd.concat(sources).dropna(subset=["deadline_time"])
        for _, candidates in official.groupby("deadline_source", sort=False):
            candidates = candidates.groupby(WEEK_KEY, as_index=False, sort=False).agg(
                deadline_time=("deadline_time", "min"),
                source=("deadline_source", "first"),
            )
            weeks = weeks.merge(
                candidates, on=WEEK_KEY, how="left", validate="one_to_one"
            )
            usable = weeks["deadline_time"] < weeks["kickoff_time"]
            weeks.loc[usable, "feature_cutoff"] = weeks.loc[usable, "deadline_time"]
            weeks.loc[usable, "deadline_source"] = weeks.loc[usable, "source"]
            weeks = weeks.drop(columns=["deadline_time", "source"])
    return weeks.drop(columns="kickoff_time")


def eligible_history(group, has_result=True):
    kickoff = group["kickoff_time"].to_numpy(dtype="datetime64[ns]")
    cutoff = group["feature_cutoff"].to_numpy(dtype="datetime64[ns]")
    gameweek = group["gw"].to_numpy()
    eligible = (
        has_result
        & (kickoff + RESULT_DELAY < cutoff[:, None])
        & (gameweek < gameweek[:, None])
    )
    # Rank eligible fixtures from newest to oldest for each target row.
    ranks = eligible[:, ::-1].cumsum(axis=1)[:, ::-1]
    return eligible, ranks, kickoff, cutoff


def _divide(numerator, denominator):
    return np.divide(
        numerator,
        denominator,
        out=np.full_like(numerator, np.nan, dtype=float),
        where=denominator > 0,
    )


def _rest_days(eligible, kickoff, cutoff):
    last = np.where(eligible, np.arange(len(kickoff)), -1).max(axis=1)
    last_kickoff = np.where(last >= 0, kickoff[last], np.datetime64("NaT", "ns"))
    return (cutoff - last_kickoff) / np.timedelta64(1, "D")


def _player_history(group):
    eligible, ranks, kickoff, cutoff = eligible_history(
        group, group["minutes"].notna().to_numpy()
    )
    values = group[list(PLAYER_STATS)].to_numpy(dtype=float, na_value=np.nan)
    observed = ~np.isnan(values)
    observed[:, PLAYER_STATS.index("saves")] &= (
        group["position"].eq("GK").fillna(False).to_numpy(dtype=bool)
    )
    filled = np.where(observed, values, 0.0)
    ewma = np.where(eligible, EWMA_DECAY ** np.maximum(ranks - 1, 0), 0.0)
    ewma_cols = [PLAYER_STATS.index(stat) for stat in EWMA_STATS]
    rates = _divide(ewma @ filled[:, ewma_cols], ewma @ observed[:, ewma_cols])
    result = {f"{stat}_ewma": rates[:, i] for i, stat in enumerate(EWMA_STATS)}
    minutes = group["minutes"].to_numpy(dtype=float)
    result["player_rest_days"] = _rest_days(eligible & (minutes > 0), kickoff, cutoff)
    last = np.where(eligible, np.arange(len(kickoff)), -1).max(axis=1)
    for col, out_name in (
        ("selected", "selected_lag1"),
        ("transfers_balance", "transfers_balance_lag1"),
    ):
        if col in group.columns:
            col_vals = pd.to_numeric(group[col], errors="coerce").to_numpy(dtype=float)
            result[out_name] = np.where(
                last >= 0, col_vals[np.maximum(last, 0)], np.nan
            )
        else:
            result[out_name] = np.nan
    for size in WINDOWS:
        window = (eligible & (ranks <= size)).astype(float)
        totals, counts = window @ filled, window @ observed
        means = _divide(totals, counts)
        result[f"prior_matches_{size}"] = window.sum(axis=1).astype(int)
        result.update(
            {f"{stat}_{size}": means[:, i] for i, stat in enumerate(PLAYER_STATS)}
        )
        for stat in PER90_STATS:
            index = PLAYER_STATS.index(stat)
            if stat in ("xg", "xa"):
                result[f"{stat}_count_{size}"] = counts[:, index].astype(int)
            recorded_minutes = window @ np.where(observed[:, index], minutes, 0.0)
            result[f"{stat}_per90_{size}"] = _divide(
                90 * totals[:, index], recorded_minutes
            )
    return pd.DataFrame(result, index=group.index)


def team_history(group, stats=TEAM_STATS, *, require_score=False):
    has_result = group["goals_for"].notna().to_numpy() if require_score else True
    eligible, ranks, kickoff, cutoff = eligible_history(group, has_result)
    scores = group[list(stats)].to_numpy(dtype=float, na_value=np.nan)
    observed = ~np.isnan(scores)
    filled = np.where(observed, scores, 0.0)
    result = {"rest_days": _rest_days(eligible, kickoff, cutoff)}
    for size in WINDOWS:
        window = (eligible & (ranks <= size)).astype(float)
        means = _divide(window @ filled, window @ observed)
        result[f"prior_matches_{size}"] = window.sum(axis=1).astype(int)
        result.update({f"{stat}_{size}": means[:, i] for i, stat in enumerate(stats)})
    return pd.DataFrame(result, index=group.index)


def group_history(rows, keys, compute):
    ordered = rows.sort_values(["kickoff_time", "fixture"])
    return pd.concat([compute(group) for _, group in ordered.groupby(keys, sort=False)])


def _join_team_history(rows):
    team_key = ["season", "fixture", "team_name"]
    teams = rows.drop_duplicates(team_key)[
        [
            *team_key,
            "gw",
            "kickoff_time",
            "feature_cutoff",
            "opponent_name",
            "was_home",
            "team_h_score",
            "team_a_score",
        ]
    ].copy()
    home = teams["was_home"].astype(bool)
    teams["goals_for"] = teams["team_h_score"].where(home, teams["team_a_score"])
    teams["goals_against"] = teams["team_a_score"].where(home, teams["team_h_score"])
    events = rows.groupby(team_key, as_index=False)[["goals_scored", "saves"]].sum(
        min_count=1
    )
    if "expected_goals_conceded" in rows.columns:
        xgc_series = pd.to_numeric(rows["expected_goals_conceded"], errors="coerce")
    else:
        xgc_series = pd.Series(np.nan, index=rows.index, dtype=float)
    xgc_by_team = (
        rows[team_key]
        .assign(xgc=xgc_series)
        .groupby(team_key, as_index=False)["xgc"]
        .max()
    )
    opposition = events[["season", "fixture", "team_name", "saves"]].rename(
        columns={"team_name": "opponent_name", "saves": "opponent_saves"}
    )
    teams = teams.merge(
        events[team_key + ["goals_scored"]], on=team_key, validate="one_to_one"
    )
    teams = teams.merge(xgc_by_team, on=team_key, how="left", validate="one_to_one")
    teams = teams.merge(
        opposition,
        on=["season", "fixture", "opponent_name"],
        how="left",
        validate="many_to_one",
    )
    # Goals by this team's players exclude own goals. The other team's saves
    # and those goals cover the events we can observe as shots on target.
    teams["shots_on_target_proxy"] = teams["goals_scored"] + teams["opponent_saves"]
    history = teams[team_key].join(
        group_history(
            teams, ["season", "team_name"], partial(team_history, require_score=True)
        )
    )
    for side, team_col in (("team", "team_name"), ("opponent", "opponent_name")):
        context = history.rename(
            columns={
                "team_name": team_col,
                **{name: f"{side}_{name}" for name in TEAM_COLUMNS},
            }
        )
        rows = rows.merge(
            context,
            on=["season", "fixture", team_col],
            how="left",
            validate="many_to_one",
        )
    return rows


def _join_snapshots(rows, snapshots):
    if snapshots is None or snapshots.empty:
        return rows.assign(
            status=pd.NA, chance_of_playing_next_round=np.nan, snapshot_age_hours=np.nan
        )
    candidates = snapshots.copy()
    candidates["captured_at"] = _utc(candidates["captured_at"])
    candidates["deadline_time"] = _utc(candidates["deadline_time"])
    available = rows[[*SNAPSHOT_KEY, "player_key", "feature_cutoff"]].drop_duplicates()
    candidates = candidates.merge(available, on=SNAPSHOT_KEY, validate="many_to_one")
    known_code = candidates["player_key"].str.extract(r"^code:(\d+)$", expand=False)
    snapshot_code = candidates["fpl_code"].astype("Int64").astype("string")
    pre_deadline = (candidates["captured_at"] < candidates["feature_cutoff"]) & (
        candidates["captured_at"] < candidates["deadline_time"]
    )
    candidates = candidates[
        pre_deadline & (known_code.isna() | known_code.eq(snapshot_code))
    ].copy()
    age = candidates["feature_cutoff"] - candidates["captured_at"]
    candidates["snapshot_age_hours"] = age.dt.total_seconds() / 3600
    latest = candidates.sort_values("captured_at").drop_duplicates(
        SNAPSHOT_KEY, keep="last"
    )
    return rows.merge(
        latest[[*SNAPSHOT_KEY, *SNAPSHOT_COLUMNS]],
        on=SNAPSHOT_KEY,
        how="left",
        validate="many_to_one",
    )


def _add_point_targets(rows):
    threshold = rows["position"].map(DEFCON_THRESHOLDS)
    contribution = rows["defensive_contribution"]
    active = rows["season"] >= FIRST_DEFCON_SEASON
    labelled = active & threshold.notna() & contribution.notna()
    is_defcon = contribution.ge(threshold).astype("Int8").where(labelled)
    zero_defcon = ~active | rows["position"].eq("GK").fillna(False)
    rows["is_defcon"] = is_defcon
    rows["defcon_points"] = (DEFCON_POINTS * is_defcon).mask(zero_defcon, 0)
    rows["base_points"] = rows["total_points"] - rows["defcon_points"]
    rows["defensive_contribution"] = contribution.where(labelled)
    rows["defcon_rate"] = is_defcon


def _cross_season_priors(rows):
    """Aggregate completed stats from strictly earlier seasons per player_key."""
    completed = rows.loc[rows["minutes"].notna()].copy()
    targets = rows[["player_key", "season"]].drop_duplicates()
    if completed.empty:
        return targets.assign(**dict.fromkeys(PRIOR_SEASON_COLUMNS, np.nan))
    completed["_min"] = pd.to_numeric(completed["minutes"], errors="coerce").fillna(0.0)
    completed["_bp"] = pd.to_numeric(completed["base_points"], errors="coerce")
    completed["_g"] = pd.to_numeric(completed["goals_scored"], errors="coerce")
    completed["_a"] = pd.to_numeric(completed["assists"], errors="coerce")
    completed["_xg"] = pd.to_numeric(completed["xg"], errors="coerce")
    completed["_xa"] = pd.to_numeric(completed["xa"], errors="coerce")
    completed["_xg_min"] = np.where(completed["_xg"].notna(), completed["_min"], 0.0)
    completed["_xa_min"] = np.where(completed["_xa"].notna(), completed["_min"], 0.0)
    sum_cols = ["_min", "_bp", "_g", "_a", "_xg", "_xa", "_xg_min", "_xa_min"]
    summary = (
        completed.groupby(["player_key", "season"], as_index=False)[sum_cols]
        .sum(min_count=1)
        .rename(columns={"season": "prev_season"})
    )
    joined = targets.merge(summary, on="player_key", how="left")
    joined = joined.loc[joined["prev_season"].lt(joined["season"])].sort_values(
        "prev_season"
    )
    latest = joined.drop_duplicates(["player_key", "season"], keep="last")
    mins = latest["_min"]
    latest = latest.assign(
        prev_season_minutes=mins,
        prev_season_base_points_per90=np.where(
            mins >= 90, 90.0 * latest["_bp"] / mins, np.nan
        ),
        prev_season_xg_per90=np.where(
            latest["_xg_min"] >= 90, 90.0 * latest["_xg"] / latest["_xg_min"], np.nan
        ),
        prev_season_xa_per90=np.where(
            latest["_xa_min"] >= 90, 90.0 * latest["_xa"] / latest["_xa_min"], np.nan
        ),
        prev_season_goals_per90=np.where(
            mins >= 90, 90.0 * latest["_g"] / mins, np.nan
        ),
        prev_season_assists_per90=np.where(
            mins >= 90, 90.0 * latest["_a"] / mins, np.nan
        ),
    )
    return targets.merge(
        latest[["player_key", "season", *PRIOR_SEASON_COLUMNS]],
        on=["player_key", "season"],
        how="left",
        validate="one_to_one",
    )


def build_features(matches, deadlines=None, snapshots=None, *, as_of=None):
    """Build one row per fixture from archived matches and optional deadline data.

    Deadlines use season, gw, deadline_time, and deadline_source. Use
    FEATURE_COLUMNS to select model inputs and TARGET_COLUMNS for labels.
    """
    rows = matches.loc[~matches["is_manager"].astype(bool)].reset_index(drop=True)
    output_columns = [*CONTEXT_COLUMNS, *FEATURE_COLUMNS, *TARGET_COLUMNS]
    if rows.empty:
        return pd.DataFrame(columns=output_columns)
    if rows.duplicated(MATCH_KEY).any():
        raise ValueError("Expected one row per season, element and fixture")
    rows["kickoff_time"] = _utc(rows["kickoff_time"])
    rows["position"] = rows["position"].replace({"GKP": "GK"})
    if "value" in rows.columns:
        rows["player_value"] = pd.to_numeric(rows["value"], errors="coerce") / 10.0
    else:
        rows["player_value"] = np.nan
    pos_median = rows.groupby(["season", "gw", "position"], dropna=False)[
        "player_value"
    ].transform("median")
    rows["value_vs_position"] = rows["player_value"] - pos_median
    if "starts" in rows.columns:
        rows["starts"] = pd.to_numeric(rows["starts"], errors="coerce")
    else:
        rows["starts"] = np.nan
    cutoffs = week_cutoffs(rows, deadlines, snapshots)
    if as_of is not None:
        cutoffs["feature_cutoff"] = cutoffs["feature_cutoff"].clip(upper=as_of)
    rows = rows.merge(cutoffs, on=WEEK_KEY, validate="many_to_one")
    rows["points"] = rows["total_points"]
    rows["xg"] = rows["expected_goals"]
    rows["xa"] = rows["expected_assists"]
    rows["played"] = rows["minutes"] > 0
    rows["played_60"] = rows["minutes"] >= 60
    rows["clean_sheet_given_60"] = rows["clean_sheets"].where(rows["played_60"])
    _add_point_targets(rows)
    priors = _cross_season_priors(rows)
    rows = rows.merge(priors, on=["player_key", "season"], how="left", validate="many_to_one")
    history = group_history(rows, ["season", "element"], _player_history)
    rows = _join_team_history(rows.join(history))
    return _join_snapshots(rows, snapshots)[output_columns]


def adjust_xpts_for_availability(
    xpts: pd.Series, snapshot_context: pd.DataFrame
) -> pd.Series:
    """Adjust final xPts once using an eligible snapshot for the same player and GW.

    Match rows by index. A doubtful player with an unknown percentage keeps
    the original prediction until a valid forecast is available.
    """
    if not xpts.index.equals(snapshot_context.index):
        raise ValueError("xPts and snapshot rows must have the same index and order")
    status = snapshot_context["status"]
    chance = pd.to_numeric(
        snapshot_context["chance_of_playing_next_round"], errors="coerce"
    )
    doubtful = status.eq("d") & chance.between(0, 100)
    factor = (
        chance.div(100)
        .where(doubtful, 1.0)
        .mask(status.isin(("i", "s", "u", "n")), 0.0)
    )
    return xpts * factor


def load_deadline_inputs(conn, first_season):
    """Return official Gameweek deadlines and any archived pre-deadline snapshots."""
    snapshots = pd.read_sql(
        text("""
        SELECT season, gw, element, fpl_code, captured_at, deadline_time, status,
               chance_of_playing_next_round
        FROM deadline_snapshots
        WHERE season >= :first_season
    """),
        conn,
        params={"first_season": first_season},
    )
    first_deadlines = pd.read_sql(
        text("""
        SELECT season, 1 AS gw, gw1_deadline AS deadline_time
        FROM seasons WHERE season >= :first_season AND gw1_deadline IS NOT NULL
    """),
        conn,
        params={"first_season": first_season},
    ).assign(deadline_source="season_gw1")
    event_start = database_deadline(conn)
    if event_start and (season := season_for_deadline(event_start)) >= first_season:
        events = pd.read_sql(
            text("""
            SELECT id AS gw, deadline_time FROM events WHERE deadline_time IS NOT NULL
        """),
            conn,
        ).assign(season=season, deadline_source="events")
        first_deadlines = pd.concat([first_deadlines, events], ignore_index=True)
    return first_deadlines, snapshots


def load_features(conn, first_season=FIRST_TRAINING_SEASON):
    """Read the archive and construct its deadline-aligned player fixture features."""
    matches = load_matches(conn, first_season)
    deadlines, snapshots = load_deadline_inputs(conn, first_season)
    return build_features(matches, deadlines, snapshots)


def load_feature_splits(
    first_season=FIRST_TRAINING_SEASON,
    validation_season="2024-25",
    test_season="2025-26",
):
    """Build the table and reuse the archive's chronological split boundaries."""
    validate_season_order(first_season, validation_season, test_season)
    if first_season < FIRST_TRAINING_SEASON:
        raise ValueError(
            f"Training seasons must start at {FIRST_TRAINING_SEASON} or later"
        )
    with engine.connect() as conn:
        rows = load_features(conn, first_season)
    return split_by_season(
        rows[rows["position"].isin(PLAYER_POSITIONS)], validation_season, test_season
    )


def split_defcon_by_gameweek(
    rows, training_season=FIRST_DEFCON_SEASON, test_season="2026-27"
):
    """Use GW1–30 for training and GW31–38 for validation within the first season."""
    if not FIRST_DEFCON_SEASON <= training_season < test_season:
        raise ValueError(
            "DefCon needs an eligible training season and a later test season"
        )
    labelled = rows[rows["is_defcon"].notna()]
    development = labelled[labelled["season"].eq(training_season)]
    validation = development[development["gw"].between(31, 38)]
    train = development[development["gw"].between(1, 30)]
    if not validation.empty:
        # A rescheduled match from GW1–30 might have finished after GW31 started.
        cutoff = validation["feature_cutoff"].min()
        train = train[train["kickoff_time"] + RESULT_DELAY < cutoff]
    return {
        "train": train.copy(),
        "validation": validation.copy(),
        "test": labelled[labelled["season"].eq(test_season)].copy(),
    }


def load_defcon_splits(training_season=FIRST_DEFCON_SEASON, test_season="2026-27"):
    """Build and split the labelled player-fixture rows for the DefCon classifier."""
    with engine.connect() as conn:
        rows = load_features(conn, training_season)
    return split_defcon_by_gameweek(rows, training_season, test_season)
