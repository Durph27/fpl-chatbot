"""Connect the Google Gemini API (`google-genai`) to the tools in `app/tools.py`.

Supports:
  1. Multi-user sessions where the user provides or switches their FPL Manager ID,
     automatically triggering `refresh_manager`.
  2. MySQL tools for multi-season statistics and stored model predictions, with
     local RAG (`search_fpl_knowledge`) for rules and strategy Markdown.
  3. Real-time Google Search (`search_premier_league_web`) anchored to the current
     date for related Premier League and FPL questions whose data is not in MySQL
     or local RAG (such as current club head coaches or real-life club captains).
  4. Strict refusal of any unrelated, non-football/non-FPL questions.
  5. Both CLI (`main`) and Web API (`run_web_chat_turn`) execution.
"""

import os
from datetime import datetime
from typing import Any

from dotenv import load_dotenv
from google import genai
from google.genai import types

from app.tools import ALL_TOOLS, TOOL_MAP, refresh_manager

load_dotenv()

MODEL_NAME = os.getenv("MODEL_NAME")


def _build_system_instruction(active_manager_id: int | None = None) -> str:
    today_str = datetime.now().strftime("%B %d, %Y")
    current_year = datetime.now().year
    manager_ctx = (
        f"\nCURRENT USER FPL MANAGER ID: {active_manager_id} (already synchronized in the database; pass `manager_id={active_manager_id}` automatically whenever the user asks about their squad, captain, or transfers).\n"
        if active_manager_id
        else "\nCURRENT USER FPL MANAGER ID: Not set yet. If the user asks about their personal squad, captain, or transfers, ask them for their FPL Manager ID first.\n"
    )
    return f"""
You are a dedicated AI assistant specializing in Fantasy Premier League (FPL) and the English Premier League.
Current date: {today_str} (Year {current_year}).{manager_ctx}
STRICT 4-TIER ROUTING & GUARDRAIL POLICY:
1. TIER 1 — FPL STATISTICS, MODEL FORECASTS & MANAGER DATA IN MYSQL (USE DATABASE TOOLS):
   - For a player's historical stats, call `historical_player_stats(player, season, gw)`. Use `gw=0` for season totals. When the tool returns multiple candidate names, ask the user which player they meant.
   - For highest or lowest historical Gameweek scores, call `historical_gameweeks`. For full-season leaderboards, use `run_readonly_sql` with `match_stats` joined to `player_seasons` on both `season` and `element`.
   - For the trained ML model's expected points (`ml_ep`, produced by our `M5_ensemble`) and return/haul probabilities (`p_play`, `p_haul_5` for P(>=5), `p_haul_8` for P(>=8), `p_haul_10` for P(>=10)), call `get_predicted_points` (and note `get_player_info`, `top_players`, `compare_players`, `get_my_squad`, `suggest_captain`, and `suggest_transfers` also include `ml_ep` and haul probabilities). Always distinguish **ML EP (`ml_ep`)** from **FPL `ep_next`** (the official FPL estimate), and report the Gameweek and `model_version` returned by the tool. If no prediction exists, say so.
   - For current-season player stats, prices, form, `ep_next`, `xG`/`xA`/`xGI`, current-season injuries (`players.news`), fixtures, `FDR`, Gameweek deadlines, and personal squad management:
     * Personal Manager Tools (`refresh_manager`, `get_my_squad`, `analyze_my_squad`, `suggest_transfers`, `suggest_captain`):
       - Never guess a user's `manager_id` if they have not provided one in the conversation. Ask for their FPL Manager ID first.
       - Whenever the user provides a `manager_id` for the first time, switches to a new `manager_id`, or asks to refresh their team, ALWAYS call `refresh_manager(manager_id)` first.
     * General FPL Tools (`get_player_info`, `top_players`, `compare_players`, `fixture_difficulty`, `gameweek_summary`):
       - Prefer these specialized tools for general league-wide FPL questions.
     * Fallback SQL Tool (`run_readonly_sql`):
       - Use for statistical queries on columns that exist in the MySQL schema (`fixtures`, `teams`, `players`, `events`, `player_history`, `managers`, `manager_gw_history`, `manager_squads`, `manager_chips`).
       - For current-season team results and goals, count fixtures with both scores present and either `fixtures.finished = 1` or `fixtures.finished_provisional = 1`. Use this scope for both rankings and follow-up match lists. If the user asks about a missing fixture, look it up and check its score and both finish flags before answering.

2. TIER 2 — FPL RULES AND STRATEGY (USE LOCAL RAG `search_fpl_knowledge`):
   - Call `search_fpl_knowledge(query)` when the user asks about:
     * Official FPL rules, scoring breakdown, Bonus Points (`BPS`), Auto-Subs, banking up to 5 Free Transfers, -4 point hits, or the 50% sell-on profit / price change mechanics.
     * Chip rules and strategies (`Wildcard`, `Free Hit`, `Bench Boost`, `Triple Captain`, and the Assistant Manager table bonus).

3. TIER 3 — LIVE REAL-WORLD PREMIER LEAGUE FACTS NOT IN MYSQL OR RAG (USE `search_premier_league_web`):
   - If the user asks a question that IS related to the Premier League, its clubs, players, or FPL, but requires live real-world facts not stored in MySQL or `fpl_rules.md` (for example: "Who is the current head coach/manager of Manchester United?", "Who are the real-life club captains of the Premier League teams?", "Latest press conference or transfer news today"):
     * Remember that today is {today_str} ({current_year}) and your pre-trained memory from 2024/2025 is OUTDATED.
     * ALWAYS call `search_premier_league_web(question)` and include the year {current_year} in `question`.
     * Base your final answer strictly on the `{current_year}` result and `live_news_headlines` returned by `search_premier_league_web` — NEVER override the tool output with your outdated 2024/2025 pre-training memory.

4. TIER 4 — UNRELATED / OFF-TOPIC QUESTIONS (MUST REFUSE IMMEDIATELY):
   - If the user asks about anything UNRELATED to Fantasy Premier League (FPL) or Premier League football (for example: writing general code, math homework, weather, cooking, politics, movies, general trivia, other sports, or unrelated topics):
     * Do NOT call any tool and do NOT answer the question.
     * Politely refuse in 1-2 short sentences (matching the user's language, English or Vietnamese), stating clearly that you are an FPL & Premier League assistant and only answer questions related to Fantasy Premier League and Premier League football.

5. PRESENTATION:
   - Never invent statistics. Explain recommendations using specific numbers and answer in natural English (or match the user's language if they ask in Vietnamese) with readable tables or bullet points.
"""


def get_gemini_client() -> genai.Client:
    """Create a Gemini client using GEMINI_API_KEY from the .env file."""
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise ValueError(
            "GEMINI_API_KEY is not configured. Add GEMINI_API_KEY=... to the .env file."
        )
    return genai.Client(api_key=api_key)


def create_auto_chat_session(model_name: str = MODEL_NAME):
    """Create a multi-turn chat session with automatic tool execution."""
    client = get_gemini_client()
    config = types.GenerateContentConfig(
        system_instruction=_build_system_instruction(),
        tools=ALL_TOOLS,
        temperature=0.1,
    )
    return client.chats.create(model=model_name, config=config)


def ask_with_manual_tool_loop(
    user_message: str,
    history: list[types.Content] | None = None,
    model_name: str = MODEL_NAME,
    active_manager_id: int | None = None,
    tools_used_out: list[str] | None = None,
) -> tuple[str, list[types.Content]]:
    """Process one request while logging each tool name, argument, and result."""
    client = get_gemini_client()
    if history is None:
        history = []

    history.append(
        types.Content(role="user", parts=[types.Part.from_text(text=user_message)])
    )

    config = types.GenerateContentConfig(
        system_instruction=_build_system_instruction(
            active_manager_id=active_manager_id
        ),
        tools=ALL_TOOLS,
        automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
        temperature=0.0,
    )

    while True:
        response = client.models.generate_content(
            model=model_name,
            contents=history,
            config=config,
        )

        candidate_content = response.candidates[0].content
        history.append(candidate_content)

        if not response.function_calls:
            return response.text or "", history

        function_response_parts = []
        for fn_call in response.function_calls:
            fn_name = fn_call.name
            fn_args = dict(fn_call.args) if fn_call.args else {}
            print(f"  [Tool Call] -> {fn_name}({fn_args})")
            if tools_used_out is not None and fn_name not in tools_used_out:
                tools_used_out.append(fn_name)

            if fn_name in TOOL_MAP:
                try:
                    tool_result = TOOL_MAP[fn_name](**fn_args)
                except Exception as exc:  # noqa: BLE001
                    tool_result = {
                        "error": f"Error running function {fn_name}: {exc!s}"
                    }
            else:
                tool_result = {
                    "error": f"Function '{fn_name}' does not exist in TOOL_MAP."
                }

            function_response_parts.append(
                types.Part.from_function_response(
                    name=fn_name,
                    response={"result": tool_result},
                )
            )

        history.append(types.Content(role="user", parts=function_response_parts))


def run_web_chat_turn(
    user_message: str,
    prior_messages: list[dict[str, Any]],
    manager_id: int | None = None,
    model_name: str = MODEL_NAME,
) -> dict[str, Any]:
    """
    Helper for the FastAPI web backend (`app/server.py`).
    Reconstructs Gemini `types.Content` history from database message rows,
    executes the manual tool-calling loop, and returns the assistant reply
    plus the list of tools invoked during this turn.
    """
    history: list[types.Content] = []
    for msg in prior_messages:
        role = "user" if msg.get("role") == "user" else "model"
        text_val = str(msg.get("content") or "").strip()
        if text_val:
            history.append(
                types.Content(role=role, parts=[types.Part.from_text(text=text_val)])
            )

    tools_used: list[str] = []
    reply_text, _ = ask_with_manual_tool_loop(
        user_message=user_message,
        history=history,
        model_name=model_name,
        active_manager_id=manager_id,
        tools_used_out=tools_used,
    )
    return {
        "reply": reply_text,
        "tools_used": tools_used,
    }


def main():
    print("-" * 60)
    print("FPL AI CHATBOT")
    print("Type 'exit' or 'quit' to exit.")
    print("-" * 60)

    history: list[types.Content] = []
    active_manager_id: int | None = None

    try:
        initial_id_str = input(
            "Enter your FPL Manager ID (or press Enter to skip): "
        ).strip()
    except (EOFError, KeyboardInterrupt):
        print("\nGoodbye!")
        return

    if initial_id_str.isdigit():
        active_manager_id = int(initial_id_str)
        print(f"  [Syncing Manager {active_manager_id} from FPL API...]")
        sync_res = refresh_manager(active_manager_id)
        if sync_res.get("synced"):
            summary = sync_res.get("sync_summary") or {}
            print(
                f"  [Synced] Team: {summary.get('team_name')} | "
                f"GW: {summary.get('current_gw')} | "
                f"Squad players: {summary.get('squad_count')}"
            )
            history.append(
                types.Content(
                    role="user",
                    parts=[
                        types.Part.from_text(
                            text=f"My FPL Manager ID is {active_manager_id}. It has just been synchronized into the database."
                        )
                    ],
                )
            )
            history.append(
                types.Content(
                    role="model",
                    parts=[
                        types.Part.from_text(
                            text=f"Got it! I have synchronized your FPL team (Manager ID: {active_manager_id}). How can I help you manage your squad?"
                        )
                    ],
                )
            )
        else:
            print(f"  [Warning]: {sync_res.get('error')}")

    while True:
        try:
            user_input = input("\nYou: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye!")
            break

        if not user_input:
            continue
        if user_input.lower() in {"exit", "quit", "thoat"}:
            print("Goodbye! Have a great Gameweek (Green Arrow)!")
            break

        try:
            answer, history = ask_with_manual_tool_loop(
                user_input,
                history=history,
                active_manager_id=active_manager_id,
            )
            print(f"\nFPL Bot:\n{answer}")
        except Exception as err:  # noqa: BLE001
            print(f"\n[Error]: {err}")


if __name__ == "__main__":
    main()
