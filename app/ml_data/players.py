"""Player name matching and roster storage for the ML archive."""

import re
import unicodedata

from app.dbutil import upsert

PLAYER_COLUMNS = [
    "season",
    "element",
    "player_key",
    "display_name",
    "position",
    "team_name",
    "is_manager",
    "source",
]


def name_key(name: str) -> str:
    cleaned = re.sub(r"_\d+$", "", name).replace("_", " ").lower().replace("đ", "d")
    decomposed = unicodedata.normalize("NFKD", cleaned)
    stripped = "".join(char for char in decomposed if not unicodedata.combining(char))
    return " ".join(re.findall(r"[^\W\d_]+", stripped))


def write_players(conn, players):
    master = players.sort_values("season").drop_duplicates("player_key", keep="last")
    upsert(master[["player_key", "fpl_code", "display_name"]], "players_master", conn)
    upsert(players[PLAYER_COLUMNS], "player_seasons", conn)
