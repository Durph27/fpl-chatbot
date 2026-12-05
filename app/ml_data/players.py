"""Player identity using validated FPL codes and conservative name fallbacks."""

import re
import unicodedata

import pandas as pd

PLAYER_COLUMNS = [
    "season", "element", "player_key", "display_name", "position", "team_name",
    "is_manager", "source",
]


def clean_name(name):
    return re.sub(r"_\d+$", "", str(name)).replace("_", " ").strip()


def name_key(name):
    decomposed = unicodedata.normalize("NFKD", clean_name(name).lower().replace("đ", "d"))
    ascii_name = "".join(char for char in decomposed if not unicodedata.combining(char))
    return " ".join(re.findall(r"[^\W\d_]+", ascii_name))


def identify_players(players, aliases, api_players, past, confirmed):
    """Resolve CSV elements only when name, season, points and minutes agree."""
    api_aliases = {}
    for row in api_players.to_dict("records"):
        if pd.isna(row["code"]) or row["code"] <= 0 or row.get("has_temporary_code") == 1:
            continue
        names = [f"{row['first_name']} {row['second_name']}", row.get("known_name"), row["web_name"]]
        api_aliases[int(row["code"])] = {name_key(n) for n in names if pd.notna(n) and n}

    by_totals = {}
    for row in past.itertuples(index=False):
        key = (row.season_name.replace("/", "-"), row.total_points, row.minutes)
        by_totals.setdefault(key, []).append(int(row.element_code))
    by_element = aliases.groupby(["season", "element"])["name"].agg(
        lambda names: {name_key(name) for name in names}
    )
    resolved = []
    for row in players.itertuples(index=False):
        element = (row.season, row.element)
        candidates = [
            code for code in by_totals.get((row.season, row.total_points, row.minutes), ())
            if by_element[element] & api_aliases.get(code, set())
        ]
        existing = confirmed.get(element)
        if existing is not None and len(candidates) == 1 and existing != candidates[0]:
            raise ValueError(f"Conflicting FPL codes for {element}: {existing} and {candidates[0]}")
        resolved.append(existing if existing is not None else
                        candidates[0] if len(candidates) == 1 and not row.is_manager else None)

    players = players.copy()
    players["fpl_code"] = pd.array(resolved, dtype="Int64")
    # A code can appear only once in a season. Preserve prior verified links.
    for _, group in players.dropna(subset=["fpl_code"]).groupby(["season", "fpl_code"]):
        if len(group) > 1:
            for index, row in group.iterrows():
                if (row.season, row.element) not in confirmed:
                    players.loc[index, "fpl_code"] = pd.NA

    names = players["display_name"].map(name_key)
    homonyms = set(names[players.assign(name=names).duplicated(["season", "name"], keep=False)])
    ambiguous = players.assign(name=names).groupby("name")["fpl_code"].nunique().gt(1)
    homonyms.update(ambiguous[ambiguous].index)
    keys = []
    for row, name in zip(players.itertuples(index=False), names):
        if pd.notna(row.fpl_code):
            keys.append(f"code:{row.fpl_code}")
        elif row.is_manager or not name or name in homonyms:
            prefix = "manager" if row.is_manager else "name"
            keys.append(f"{prefix}:{name}:{row.season}:{row.element}")
        else:
            keys.append(f"name:{name}")
    players["player_key"] = keys
    return players


def write_players(conn, players):
    from app.dbutil import upsert

    master = players.sort_values("season").drop_duplicates("player_key", keep="last")
    upsert(master[["player_key", "fpl_code", "display_name"]], "players_master", conn)
    upsert(players[PLAYER_COLUMNS], "player_seasons", conn)
