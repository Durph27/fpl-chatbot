"""Single entry point: python -m app.sync [--history] [--manager-id ID]"""

import argparse
import time

from app.ingest import sync_bootstrap
from app.ingest_history import ingest_history
from app.ingest_manager import sync_manager
from app.ml.production import refresh_production
from app.ml.publish_predictions import publish_predictions
from app.ml_data.schema import season_lock


def main():
    ap = argparse.ArgumentParser(description="Sync FPL data into MySQL")
    ap.add_argument(
        "--history",
        action="store_true",
        help="also refresh cross-season player summaries",
    )
    ap.add_argument(
        "--manager-id",
        type=int,
        default=4903271,
        help="FPL entry ID to synchronize (default: 4903271)",
    )
    args = ap.parse_args()

    t0 = time.time()
    with season_lock("sync"):
        print("[1] Bootstrap + fixtures", flush=True)
        sync_bootstrap()  # must run first: history needs players, fixtures

        print(f"[2] Manager {args.manager_id}", flush=True)
        result = sync_manager(args.manager_id)
        print(
            f"  {result['team_name']}: GW {result['current_gw']}, "
            f"{result['squad_count']} squad players"
        )

        print("[3] Player history + ML archive", flush=True)
        refresh_error = None
        try:
            ingest_history(include_past=args.history, strict=True)
            print("[4] Refreshing the production model", flush=True)
            bundle, retrained = refresh_production()
            action = "trained" if retrained else "reused"
            print(f"  {action} {bundle['ensemble']['model_version']}")
        except Exception as exc:  # Retain the last complete model pair.
            refresh_error = exc
            print(f"  Model refresh failed: {exc}", flush=True)

        print("[5] Publishing ML ensemble predictions", flush=True)
        summary = publish_predictions(horizon=5)
        print(
            f"  {summary['model_version']}: {summary['rows_written']} rows "
            f"for GWs {summary['gameweeks']}"
        )
        if refresh_error is not None:
            raise RuntimeError(
                "Published with the previous model after an FPL refresh failure"
            ) from refresh_error

    print(f"Done in {time.time() - t0:.0f} seconds.")


if __name__ == "__main__":
    main()
