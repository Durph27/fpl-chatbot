# askFPL

**A Fantasy Premier League assistant for researching players, analyzing your squad, and planning your next Gameweek.**

askFPL uses Gemini to answer questions with FPL stats, fixture data, and the rules in its knowledge base. Link your FPL Manager ID to get captain and transfer suggestions tailored to your squad.

## Demo

### Chat Assistant

![askFPL in dark mode with prompts for squad analysis, captain picks, transfers, and FPL rules](docs/demo/chat-assistant.png)

### Players Explorer

![Player stats table with club, position, and price filters and columns for points, form, xG, and xA](docs/demo/players-explorer.png)

*The Players Explorer screenshot uses a 2026/27 FPL API snapshot from December 7, 2026.*

## Features

| Feature | What you can do |
| --- | --- |
| **Chat Assistant** | Ask about FPL rules, compare players, check fixture difficulty, and look up Gameweek points. Conversation history is saved in MySQL. |
| **My Squad Overview** | Enter a Manager ID or FPL team URL to sync your 15-player squad and view its Gameweek points. Ask the chatbot about captaincy, budget, and transfers. |
| **Players Explorer** | Search for players, filter by club, position, or price, and open a player's Gameweek history. |
| **Expected points (xPts)** | After forecasts are published, view model estimates in the `ml_ep` column and hover over a value for the probability of scoring at least 5, 8, or 10 points. The `ep_next` column shows FPL's estimate. |

Example prompts

- “Compare Haaland and Saka on points, form, and their next three fixtures.”
- “Who should I captain in my squad next Gameweek?”
- “How do saved free transfers and player selling prices work?”

## Run locally

You need Python 3.14, a running MySQL instance, and a Gemini API key. Run these PowerShell commands from the repository root.

### 1. Install dependencies

```powershell
python -m venv venv
.\venv\Scripts\python.exe -m pip install fastapi uvicorn sqlalchemy 'pymysql[rsa]' python-dotenv requests pandas google-genai chromadb -r app/ml/requirements.txt
```

### 2. Set up MySQL and Gemini

Use an existing FPL database or create one in MySQL. The database account needs permission to create tables and read and write data.

```sql
CREATE DATABASE IF NOT EXISTS fpl_chatbot CHARACTER SET utf8mb4;
```

Create a `.env` file in the repository root. URL-encode special characters in the MySQL password before putting it in `DB_URL`.

```dotenv
DB_URL=mysql+pymysql://YOUR_USER:YOUR_PASSWORD@127.0.0.1:3306/fpl_chatbot
GEMINI_API_KEY=YOUR_GEMINI_API_KEY
MODEL_NAME=YOUR_GEMINI_MODEL_ID
```

Create an API key and choose a Gemini model that supports function calling. [Gemini API keys](https://aistudio.google.com/docs/api-key) · [Gemini models](https://aistudio.google.com/docs/models)

### 3. Load season data and start the app

```powershell
.\venv\Scripts\python.exe -m app.ingest
.\venv\Scripts\python.exe -m uvicorn app.server:app --reload --port 8000
```

Open [askFPL](http://127.0.0.1:8000/) or inspect the endpoints in [Swagger UI](http://127.0.0.1:8000/docs). The initial import loads current-season players, clubs, Gameweeks, and fixtures. To populate player Gameweek histories and past-season summaries, run `python -m app.ingest_history` from the virtual environment. This makes one API request per player and can take several minutes.

## Data and forecasts

To reproduce the production forecast workflow on a new machine, restore a MySQL backup with the multi-season match archive and point `DB_URL` to that database. Run the sync with your own FPL Manager ID.

```powershell
.\venv\Scripts\python.exe -m app.sync --manager-id YOUR_MANAGER_ID
```

The sync refreshes fixtures, squad data, and player match history. It retrains the production bundle when the training data changes and publishes xPts for up to five Gameweeks using the bundle at `data/ml-models/production.json`. Add `--history` to refresh past-season player summaries.

The ML archive is keyed by season, player, and fixture. It retains both fixtures in a double Gameweek, rows for players who logged zero minutes, and negative scores. The default development split uses 2020/21–2023/24 for training, 2024/25 for validation, and 2025/26 for testing. The production model uses completed matches from 2020/21 onward, including 2025/26.

### Model development

Run these commands from the same virtual environment with `DB_URL` configured.

| Task | Command |
| --- | --- |
| Copy current MySQL history into the ML archive | `python -m app.ml_data.sync_current` |
| Backfill deadline snapshots from local API captures | `python -m app.ml_data.deadline_snapshots backfill` |
| Check training data quality | `python -m app.ml_data.quality` |
| Fit the production model from the archive | `python -m app.ml.production` |
| Train and evaluate individual models | Run `train` and then `evaluate-test` with `python -m app.ml.train_minutes`, `python -m app.ml.train_team_goals`, or `python -m app.ml.train_player_events` |
| Audit scoring and inspect xPts errors | Run `audit-rules` or `diagnose` with `python -m app.ml.xpts` |
| Generate fixture and Gameweek xPts | `python -m app.ml.xpts predict --horizon 8` (supports 1, 5, or 8 Gameweeks) |
| Preview a season rollover after FPL switches seasons | `python -m app.ml_data.season_rollover` |

For season rollover, run the full sync with `--history` after the last results are finalized and before the FPL API switches seasons. After the switch, review the rollover preview before applying it with `--apply`. The repository also includes a [Windows task installer for deadline snapshots](app/ml_data/install_deadline_task.ps1).

### 2025/26 model evaluation

The archived M5 ensemble scored **0.9943 MAE** and **1.9112 RMSE** over 29,747 player-fixture records across 38 Gameweeks. Its defensive contribution (DefCon) component used part of the 2025/26 season during training.

- [Model accuracy and comparison with FPL's estimates](docs/model-evaluation/2025-26/2025-26-model-vs-ep-next.html)
- [Predicted versus actual haul rates](docs/model-evaluation/2025-26/2025-26-haul-correlation.html)
- [Archived predictions](docs/model-evaluation/2025-26/predictions.csv.gz), [metrics](docs/model-evaluation/2025-26/metrics.json), and [archive manifest](docs/model-evaluation/2025-26/manifest.json)
- [Model experiment report](app/ml/EXPERIMENT_REPORT.md)

## Tech stack

- **Web app** · FastAPI, HTML, CSS, and JavaScript.
- **Chat and data** · Gemini calls Python tools that query MySQL. ChromaDB retrieves relevant passages from the [FPL rules knowledge base](data/knowledge/fpl_rules.md).
- **Forecasting** · LightGBM and scikit-learn.
