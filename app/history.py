"""Season-scoped FPL results and model predictions from MySQL."""

import re
from collections import Counter, defaultdict
from difflib import SequenceMatcher

from sqlalchemy import func, inspect, select, text, tuple_

from app.db import engine
from app.ml_data.players import name_key
from app.ml_data.schema import metadata

MATCHES = metadata.tables["match_stats"]
PLAYERS = metadata.tables["player_seasons"]
MASTER = metadata.tables["players_master"]
PREDICTIONS = metadata.tables["predictions"]
STAT_FIELDS = (
    "total_points",
    "minutes",
    "goals_scored",
    "assists",
    "clean_sheets",
    "goals_conceded",
    "bonus",
    "bps",
    "starts",
    "saves",
    "own_goals",
    "penalties_missed",
    "penalties_saved",
    "yellow_cards",
    "red_cards",
    "defensive_contribution",
    "expected_goals",
    "expected_assists",
    "expected_goal_involvements",
    "expected_goals_conceded",
)
MATCH_FIELDS = (
    "fixture",
    "gw",
    "kickoff_time",
    "team_name",
    "opponent_name",
    "was_home",
    "position",
    *STAT_FIELDS,
)


def _normalize_season(season):
    if not season.strip():
        return ""
    match = re.fullmatch(r"(20\d{2})[-/–](\d{2}|\d{4})", season.strip())
    if not match:
        raise ValueError("Use YYYY-YY or YYYY/YYYY for season.")
    return f"{match[1]}-{match[2][-2:]}"


def _name_score(query, name):
    if query == name:
        return 4
    if name.endswith(" " + query):
        return 3
    words = query.split()
    tokens = name.split()
    if set(words) <= set(tokens):
        return 2
    if (
        1 < len(words) <= len(tokens)
        and words[-1] == tokens[-1]
        and all(
            token.startswith(part) for part, token in zip(words, tokens[-len(words) :])
        )
    ):
        return 1.5
    if len(query) < 4:
        return 0
    variants = [
        name,
        *(
            " ".join(tokens[i : i + len(words)])
            for i in range(len(tokens) - len(words) + 1)
        ),
    ]
    return max(
        SequenceMatcher(None, query, variant, autojunk=False).ratio()
        for variant in variants
    )


def _player_identity(row):
    return {
        "season": row.season,
        "element": row.element,
        "player": row.display_name,
        "team": row.team_name,
        "player_key": row.player_key,
    }


def _find_players(conn, player, season):
    """Look up names in the roster before fetching any match or prediction records."""
    query = name_key(player)
    if not query:
        return [], []
    stmt = (
        select(PLAYERS, MASTER.c.display_name.label("master_name"))
        .join(MASTER)
        .where(PLAYERS.c.is_manager.is_(False))
    )
    if season:
        stmt = stmt.where(PLAYERS.c.season == season)
    scored = []
    for row in conn.execute(stmt).mappings():
        names = {name_key(row.display_name), name_key(row.master_name)}
        score = max(_name_score(query, name) for name in names)
        if score >= 0.82:
            scored.append((score, row))
    if not scored:
        return [], []
    scored.sort(
        key=lambda result: (result[0], result[1].season, -result[1].element),
        reverse=True,
    )
    best = scored[0][0]
    closest = [
        row for score, row in scored if best - score <= (0.025 if best <= 1 else 0)
    ]
    # A code can have aliases. Keep name-only records separate by season, and ask for
    # clarification if two candidates use the same name within the requested scope.
    names = {name_key(row.master_name) for row in closest}
    codes = {row.player_key for row in closest if row.player_key.startswith("code:")}
    per_season = Counter(row.season for row in closest)
    if len(names) > 1 or len(codes) > 1 or max(per_season.values()) > 1:
        return [], [_player_identity(row) for row in closest[:8]]
    aliases = {row.player_key for row in closest}
    for _, row in scored:
        if row.player_key in aliases and row not in closest:
            closest.append(row)
    return closest, []


def _match_query(season, gw, players):
    stmt = select(
        *(MATCHES.c[field] for field in MATCH_FIELDS),
        MATCHES.c.season,
        MATCHES.c.element,
    )
    stmt = stmt.where(MATCHES.c.is_manager.is_(False))
    if season:
        stmt = stmt.where(MATCHES.c.season == season)
    if gw:
        stmt = stmt.where(MATCHES.c.gw == gw)
    if players:
        stmt = stmt.where(
            tuple_(MATCHES.c.season, MATCHES.c.element).in_(
                [(row.season, row.element) for row in players]
            )
        )
    return stmt


def _match_record(row):
    result = {field: row[field] for field in MATCH_FIELDS}
    result["kickoff_time"] = result["kickoff_time"].isoformat(timespec="seconds") + "Z"
    return result


def _totals(rows):
    totals = {}
    for field in STAT_FIELDS:
        values = [row[field] for row in rows if row[field] is not None]
        total = sum(values) if values else None
        totals[field] = round(total, 4) if isinstance(total, float) else total
    totals["fixtures_recorded"] = len(rows)
    totals["appearances"] = sum(row["minutes"] > 0 for row in rows)
    return totals


def historical_player_stats(player: str, season: str = "", gw: int = 0) -> dict:
    """Look up a player's recorded FPL points, minutes, goals, xG and other match statistics in MySQL.

    player: Full name, surname, or approximate spelling. Ambiguous names return candidates.
    season: Season in YYYY-YY format. Leave empty for a breakdown by available season.
    gw: Gameweek number for totals and individual fixtures, including Double Gameweeks. Use 0 for season totals.
    """
    try:
        season = _normalize_season(season)
    except ValueError as exc:
        return {"error": str(exc)}
    if not name_key(player) or gw < 0:
        return {"error": "Provide a player name and a non-negative Gameweek number."}
    result = {
        "source": "match_stats",
        "season": season,
        "gameweek": gw or None,
        "found": False,
        "results": [],
    }
    with engine.connect() as conn:
        players, candidates = _find_players(conn, player, season)
        if candidates:
            return {**result, "reason": "ambiguous_player", "candidates": candidates}
        if not players:
            return {**result, "reason": "player_not_found"}
        rows = conn.execute(
            _match_query(season, gw, players).order_by(
                MATCHES.c.season, MATCHES.c.kickoff_time, MATCHES.c.fixture
            )
        ).mappings()
        by_player = defaultdict(list)
        for row in rows:
            by_player[row.season, row.element].append(row)
    for entry in sorted(players, key=lambda row: row.season):
        rows = by_player.get((entry.season, entry.element))
        if not rows:
            continue
        summary = {
            **_player_identity(entry),
            "position": entry.position,
            "stats": _totals(rows),
        }
        if gw:
            summary["matches"] = [_match_record(row) for row in rows]
        elif season:
            weeks = defaultdict(list)
            for row in rows:
                weeks[row.gw].append(row)
            summary["gameweeks"] = [
                {
                    "gameweek": week,
                    "total_points": sum(row.total_points for row in matches),
                    "minutes": sum(row.minutes for row in matches),
                    "fixtures_recorded": len(matches),
                }
                for week, matches in sorted(weeks.items())
            ]
        result["results"].append(summary)
    result["found"] = bool(result["results"])
    if not result["found"]:
        result["reason"] = "no_matches_in_scope"
    return result


def historical_gameweeks(
    season: str = "",
    player_name: str = "",
    gameweek: int = 0,
    order: str = "lowest",
    limit: int = 10,
) -> dict:
    """Rank historical Gameweek points in MySQL, adding up all fixtures in Double Gameweeks.

    season: YYYY-YY or YYYY/YYYY. Leave empty for all recorded seasons.
    player_name: Optional full name, surname or approximate spelling.
    gameweek: Specific Gameweek, or 0 for all Gameweeks.
    order: Lowest or highest total FPL points.
    limit: Number of ranked groups (1-50), including ties at the cutoff.
    """
    try:
        season = _normalize_season(season)
    except ValueError as exc:
        return {"error": str(exc)}
    if order not in ("lowest", "highest") or gameweek < 0:
        return {"error": "Use lowest or highest and a non-negative Gameweek number."}
    limit = max(1, min(int(limit), 50))
    results = {}
    with engine.connect() as conn:
        available = list(
            conn.execute(
                select(MATCHES.c.season).distinct().order_by(MATCHES.c.season)
            ).scalars()
        )
        response = {
            "source": "match_stats",
            "available_seasons": available,
            "season": season,
            "found": False,
            "results": [],
        }
        players = []
        if player_name:
            players, candidates = _find_players(conn, player_name, season)
            if candidates:
                return {
                    **response,
                    "reason": "ambiguous_player",
                    "candidates": candidates,
                }
            if not players:
                return response
        matches = _match_query(season, gameweek, players).cte("filtered_matches")
        keys = (matches.c.season, matches.c.element, matches.c.gw)
        points = func.sum(matches.c.total_points)
        ordering = points.asc() if order == "lowest" else points.desc()
        ranked = select(
            *keys,
            points.label("gw_points"),
            func.rank().over(order_by=ordering).label("place"),
        )
        ranked = ranked.group_by(*keys).cte("ranked_gameweeks")
        row_key = tuple_(*keys)
        stmt = (
            select(matches, PLAYERS.c.display_name, ranked.c.gw_points)
            .join(
                ranked,
                row_key == tuple_(ranked.c.season, ranked.c.element, ranked.c.gw),
            )
            .join(
                PLAYERS,
                tuple_(matches.c.season, matches.c.element)
                == tuple_(PLAYERS.c.season, PLAYERS.c.element),
            )
        )
        stmt = stmt.where(ranked.c.place <= limit).order_by(
            ranked.c.place,
            matches.c.season,
            PLAYERS.c.display_name,
            matches.c.element,
            matches.c.gw,
            matches.c.kickoff_time,
            matches.c.fixture,
        )
        for row in conn.execute(stmt).mappings():
            group = results.setdefault(
                (row.season, row.element, row.gw),
                {
                    "season": row.season,
                    "player": row.display_name,
                    "gameweek": row.gw,
                    "total_points": int(row.gw_points),
                    "matches": [],
                },
            )
            group["matches"].append(_match_record(row))
    return {**response, "found": bool(results), "results": list(results.values())}


def _prob_or_none(value):
    if value is None:
        return None
    val = float(value)
    return round(val, 4) if val == val else None


def resolve_current_prediction_scope(
    conn, season: str = "", gw: int = 0, model_version: str = ""
) -> tuple[str | None, int | None, str | None]:
    """Resolve `(season, gw, model_version)` defaulting to current season, next GW, and newest model."""
    insp = inspect(conn)
    current = (
        conn.execute(
            text(
                "SELECT season FROM seasons WHERE is_current ORDER BY season DESC LIMIT 1"
            )
        ).scalar()
        if insp.has_table("seasons")
        else None
    )
    season = season or current
    if not season:
        return None, None, None

    season_filter = PREDICTIONS.c.season == season
    target_gw = int(gw) if gw else None
    if not target_gw:
        if season == current and insp.has_table("events"):
            target_gw = conn.execute(
                text(
                    """
                    SELECT id FROM (
                        SELECT id, 1 AS prio FROM events WHERE is_next = 1
                        UNION ALL
                        SELECT id, 2 AS prio FROM events WHERE deadline_time > UTC_TIMESTAMP()
                        UNION ALL
                        SELECT id, 3 AS prio FROM events WHERE finished = 0
                    ) t
                    ORDER BY prio ASC, id ASC
                    LIMIT 1
                    """
                )
            ).scalar()
        else:
            latest = select(func.max(PREDICTIONS.c.gw)).where(season_filter)
            if model_version:
                latest = latest.where(PREDICTIONS.c.model_version == model_version)
            target_gw = conn.execute(latest).scalar()

    if not target_gw:
        return season, None, None
    target_gw = int(target_gw)

    if not model_version and insp.has_table("predictions"):
        version = PREDICTIONS.c.model_version
        latest_ver = (
            select(version)
            .where(season_filter, PREDICTIONS.c.gw == target_gw)
            .group_by(version)
            .order_by(func.max(PREDICTIONS.c.created_at).desc(), version.desc())
            .limit(1)
        )
        model_version = conn.execute(latest_ver).scalar()

    return season, target_gw, model_version or None


def get_latest_predictions_map(conn, gw: int = 0) -> tuple[dict[int, dict], dict]:
    """Return `{element: {ml_ep, p_play, p_haul_5, p_haul_8, p_haul_10}}` and metadata."""
    season, target_gw, model_version = resolve_current_prediction_scope(conn, gw=gw)
    meta = {
        "season": season,
        "gw": target_gw,
        "model_version": model_version,
    }
    if not (season and target_gw and model_version):
        return {}, meta
    stmt = select(PREDICTIONS).where(
        PREDICTIONS.c.season == season,
        PREDICTIONS.c.gw == target_gw,
        PREDICTIONS.c.model_version == model_version,
    )
    rows = conn.execute(stmt).mappings()
    pred_map = {
        int(row.element): {
            "ml_ep": round(float(row.predicted_points), 2),
            "p_play": _prob_or_none(row.get("p_play")),
            "p_haul_5": _prob_or_none(row.get("p_haul_5")),
            "p_haul_8": _prob_or_none(row.get("p_haul_8")),
            "p_haul_10": _prob_or_none(row.get("p_haul_10")),
        }
        for row in rows
    }
    return pred_map, meta


def get_predicted_points(
    player: str = "",
    season: str = "",
    gw: int = 0,
    model_version: str = "",
    limit: int = 10,
) -> dict:
    """Read stored model-predicted FPL points for a Gameweek from MySQL.

    player: Optional player name, surname or approximate spelling. Omit for a ranked list.
    season: YYYY-YY. Defaults to the current season in MySQL.
    gw: Gameweek number. Use 0 for the next current-season Gameweek or latest predicted GW of a past season.
    model_version: Optional model version. Defaults to the most recently generated version for the season and GW.
    limit: Maximum number of players to return (1-50).
    """
    try:
        season = _normalize_season(season)
    except ValueError as exc:
        return {"error": str(exc)}
    if gw < 0:
        return {"error": "Use a non-negative Gameweek number."}
    model_version = model_version.strip()
    with engine.connect() as conn:
        current = conn.execute(
            text(
                "SELECT season FROM seasons WHERE is_current ORDER BY season DESC LIMIT 1"
            )
        ).scalar()
        resolved_season, resolved_gw, resolved_version = resolve_current_prediction_scope(
            conn, season=season, gw=gw, model_version=model_version
        )
        result = {
            "source": "predictions",
            "season": resolved_season,
            "gameweek": resolved_gw,
            "model_version": model_version or resolved_version,
            "found": False,
            "results": [],
        }
        if not resolved_season:
            return {**result, "reason": "no_current_season"}
        if not resolved_gw:
            reason = (
                "no_upcoming_gameweek"
                if resolved_season == current
                else "no_predictions_in_scope"
            )
            return {**result, "reason": reason}
        if not resolved_version:
            return {**result, "reason": "no_predictions_in_scope"}
        scope = (
            PREDICTIONS.c.season == resolved_season,
            PREDICTIONS.c.gw == resolved_gw,
        )
        stmt = (
            select(
                PREDICTIONS,
                PLAYERS.c.display_name,
                PLAYERS.c.team_name,
                PLAYERS.c.position,
            )
            .join(PLAYERS)
            .where(
                *scope,
                PREDICTIONS.c.model_version == resolved_version,
                PLAYERS.c.is_manager.is_(False),
            )
        )
        if player:
            players, candidates = _find_players(conn, player, resolved_season)
            if candidates:
                return {
                    **result,
                    "reason": "ambiguous_player",
                    "candidates": candidates,
                }
            if not players:
                return {**result, "reason": "player_not_found"}
            stmt = stmt.where(
                PREDICTIONS.c.element.in_([row.element for row in players])
            )
        stmt = stmt.order_by(
            PREDICTIONS.c.predicted_points.desc(), PREDICTIONS.c.element
        ).limit(max(1, min(int(limit), 50)))
        result["results"] = [
            {
                "player": row.display_name,
                "element": row.element,
                "team": row.team_name,
                "position": row.position,
                "predicted_points": round(float(row.predicted_points), 2),
                "ml_ep": round(float(row.predicted_points), 2),
                "p_play": _prob_or_none(row.get("p_play")),
                "p_haul_5": _prob_or_none(row.get("p_haul_5")),
                "p_haul_8": _prob_or_none(row.get("p_haul_8")),
                "p_haul_10": _prob_or_none(row.get("p_haul_10")),
                "created_at": row.created_at.isoformat(timespec="seconds") + "Z",
            }
            for row in conn.execute(stmt).mappings()
        ]
    result["found"] = bool(result["results"])
    if not result["found"]:
        result["reason"] = "no_predictions_in_scope"
    return result
