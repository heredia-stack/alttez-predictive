"""Daily NBA stage: refresh data, grade finished predictions, predict upcoming games, send a message.

    python scripts/nba_daily.py [--date YYYY-MM-DD] [--database-url URL] [--dry-run] [--deliver] [--html PATH]
    python scripts/nba_daily.py --grade-only [--date YYYY-MM-DD] [--database-url URL] [--dry-run]

Without a database URL, or with ``--dry-run``, nothing is written to the database.
``--dry-run`` opens the database (for reads) only when ``--database-url`` is given
explicitly. The English digest is the run log and can be saved with ``--html``.
``--deliver`` sends the Spanish images of today's games. It sends the Spanish text message
instead on a day without games or when an image cannot be drawn or sent, and on exit 2 and 3
a short Spanish notice that there are no predictions today. ``--grade-only`` stops after
grading: no predictions, no freshness gate, no message. Exit codes: 0 ok, 1 delivery failed,
2 data or database error, 3 ``stale_data``, 4 images failed and the text was sent.
"""

from __future__ import annotations

import argparse
import html
import logging
import sys
from collections.abc import Callable
from dataclasses import dataclass, replace
from datetime import UTC, date, datetime, timedelta
from functools import partial
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import pandas as pd
from sqlalchemy.engine import Engine
from sqlalchemy.exc import SQLAlchemyError

from alttez.api.db import get_database_url, get_engine
from alttez.nba import data, predict, store
from alttez.nba.data import NbaDataError
from alttez.reports.nba_delivery import send_board
from alttez.reports.nba_digest import DigestInput, build_nba_digest, deliver_digest
from alttez.reports.nba_images import Board, build_board
from alttez.reports.nba_message import build_error_message, build_nba_message, build_stale_message

DEFAULT_CACHE_DIR = _REPO_ROOT / "artifacts" / "nba"
SNAPSHOT_DIR = _REPO_ROOT / "data" / "snapshot"
GRADING_LOOKBACK_DAYS = 3
EARLIEST_GAME_DATE = date(2000, 1, 1)
EXIT_DELIVERY_FAILED = 1
EXIT_DATA_ERROR = 2
EXIT_STALE_DATA = 3
EXIT_IMAGES_FAILED = 4
logger = logging.getLogger(__name__)

ScoreboardFetch = Callable[[date], list[data.NbaScheduledGame]]
BoardBuilder = Callable[[], Board | None]


@dataclass(frozen=True, slots=True)
class GradeReport:
    graded: int
    unresolved: int


def refresh_inputs(cache_dir: Path, notes: list[str]) -> predict.NbaInputs:
    """Force a download; on failure fall back to the cached copy and say so."""
    try:
        return predict.load_inputs(cache_dir, max_age_hours=0)
    except NbaDataError as exc:
        notes.append(f"data refresh failed, using cached copy: {exc}")
        return predict.load_inputs(cache_dir, max_age_hours=float("inf"))


def grade_finished(
    engine: Engine, today: date, *, now: datetime, fetch: ScoreboardFetch, write: bool, completed: pd.DataFrame
) -> GradeReport:
    """Grade every scheduled row, however old, whose game has a final score.

    Scores come from ``completed`` (the hoopR games, keyed by ESPN id), so an outage of any
    length is caught up; the ESPN scoreboard covers recent games hoopR does not list yet.
    A game with two rows (Elo+Platt and its later blend) gets both graded, each from its
    own probability. Idempotent: only rows still ``scheduled`` are loaded, and the update
    itself is conditioned on that status.
    """
    pending = store.load_ungraded(engine, store.DateWindow(EARLIEST_GAME_DATE, today + timedelta(days=1)))
    known = completed[completed["game_id"].isin({r.game_id for r in pending})]
    results = {
        int(game_id): (int(home), int(away))
        for game_id, home, away in zip(known["game_id"], known["home_score"], known["away_score"], strict=True)
    }
    scoreboard_from = today - timedelta(days=GRADING_LOOKBACK_DAYS + 1)
    if any(r.game_id not in results and r.game_date >= scoreboard_from for r in pending):
        for offset in range(GRADING_LOOKBACK_DAYS + 1):
            for game in fetch(today - timedelta(days=offset)):
                if game.completed and game.home_score is not None and game.away_score is not None:
                    results.setdefault(game.game_id, (game.home_score, game.away_score))
    graded: set[int] = set()
    for row in pending:
        score = results.get(row.game_id)
        if score is None:
            continue
        if not write:
            graded.add(row.game_id)
        else:
            try:
                if store.grade_prediction(
                    engine, row.game_id, row.model_version, row.served_model, *score, row.p_home_served, now=now
                ):
                    graded.add(row.game_id)
            except ValueError:
                logger.exception("Unable to grade NBA game %s", row.game_id)
    unresolved = {r.game_id for r in pending if r.game_id not in results and r.game_date < today}
    return GradeReport(graded=len(graded), unresolved=len(unresolved))


def store_predictions(
    engine: Engine, run: predict.PredictionRun, *, now: datetime | None = None
) -> dict[store.InsertOutcome, int]:
    counts = {outcome: 0 for outcome in store.InsertOutcome}
    for planned in run.predictions:
        counts[store.insert_prediction_if_absent(engine, planned.row, now=now or datetime.now(UTC))] += 1
    return counts


def resolve_engine(args: argparse.Namespace) -> Engine | None:
    if args.dry_run and not args.database_url:
        return None
    try:
        get_database_url(args.database_url)
    except RuntimeError:
        return None
    return get_engine(args.database_url)


def run(
    args: argparse.Namespace, *, fetch: ScoreboardFetch = data.fetch_espn_scoreboard, now: datetime | None = None
) -> tuple[int, str, str | None, BoardBuilder | None]:
    """Returns ``(exit code, log text, message to deliver, builder of the images that replace it)``."""
    fixed_now = now
    now = now or datetime.now(UTC)
    today = date.fromisoformat(args.date) if args.date else now.date()
    notes: list[str] = []
    engine = resolve_engine(args)
    write = engine is not None and not args.dry_run
    mode = "write" if write else "dry-run" if args.dry_run else "print-only (no database URL)"
    if engine is None:
        notes.append("no database connection: grading and the live scoreboard are skipped")

    try:
        notes_before_refresh = len(notes)
        inputs = refresh_inputs(args.cache_dir, notes)
        used_cache = len(notes) > notes_before_refresh
        report = GradeReport(0, 0)
        if engine is not None:
            report = grade_finished(engine, today, now=now, fetch=fetch, write=write, completed=inputs.games)
        if args.grade_only:
            lines = [f"NBA grading {today.isoformat()} (mode: {mode})", *(f"Note: {note}" for note in notes)]
            lines.append(f"Graded this run: {report.graded}; scheduled predictions still unresolved: {report.unresolved}")
            return 0, "\n".join(lines), None, None
        try:
            prediction_run = predict.predict_upcoming(inputs, today=today, now=now, fetch=fetch)
        except predict.StaleDataError as exc:
            print(f"ERROR: {exc}", file=sys.stderr)
            return EXIT_STALE_DATA, str(exc), build_stale_message(exc.newest_completed, now=now), None
        if write:
            counts = store_predictions(engine, prediction_run, now=fixed_now)
            notes.append(
                f"stored {counts[store.InsertOutcome.INSERTED]} new, "
                f"{counts[store.InsertOutcome.UPGRADED]} upgraded to the blend after a line appeared, "
                f"{counts[store.InsertOutcome.ALREADY_EXISTS]} already present, "
                f"{counts[store.InsertOutcome.PAST_TIPOFF]} past tipoff"
            )
        if engine is not None and prediction_run.predictions:
            game_dates = [planned.row.game_date for planned in prediction_run.predictions]
            window = store.DateWindow(min(game_dates), max(game_dates))
            stored_rows = store.served_rows(store.load_ungraded(engine, window))
            stored_by_game = {row.game_id: row for row in stored_rows}
            prediction_run = replace(
                prediction_run,
                predictions=tuple(
                    replace(
                        planned,
                        row=replace(
                            planned.row,
                            p_home_served=stored.p_home_served,
                            p_home_elo=stored.p_home_elo,
                            p_home_market=stored.p_home_market,
                            market_spread=stored.market_spread,
                            market_total=stored.market_total,
                            market_source=stored.market_source,
                            served_model=stored.served_model,
                        ),
                    )
                    if (stored := stored_by_game.get(planned.row.game_id)) is not None else planned
                    for planned in prediction_run.predictions
                ),
            )
        summary = store.load_graded_summary(engine, store.DateWindow(EARLIEST_GAME_DATE, today)) if engine is not None else None
    except (NbaDataError, SQLAlchemyError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return EXIT_DATA_ERROR, str(exc), None if args.grade_only else build_error_message(now=now), None

    digest = DigestInput(
        today=today, run=prediction_run, graded_this_run=report.graded, unresolved=report.unresolved,
        summary=summary, notes=notes, mode=mode, used_cache=used_cache,
    )
    board = partial(build_board, digest, inputs, SNAPSHOT_DIR, now=now)
    return 0, build_nba_digest(digest), build_nba_message(digest, now=now), board


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--date", help="UTC date to run for (default: today)")
    parser.add_argument("--database-url", default=None)
    parser.add_argument("--dry-run", action="store_true", help="never write to the database")
    parser.add_argument("--deliver", action="store_true", help="send the Spanish message through the Telegram sender")
    parser.add_argument("--grade-only", action="store_true", help="refresh and grade, without predictions or message")
    parser.add_argument("--html", type=Path, help="write a self-contained HTML digest")
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE_DIR)
    args = parser.parse_args(argv)

    code, text, message, board = run(args)
    if code == 0:
        print(text)
        if args.html:
            page = (
                "<!doctype html><html lang=\"en\"><head><meta charset=\"utf-8\">"
                "<meta name=\"viewport\" content=\"width=device-width, initial-scale=1\">"
                "<title>NBA digest</title><style>"
                "body{font-family:system-ui,sans-serif;max-width:70rem;margin:2rem auto;padding:0 1rem;"
                "background:#111827;color:#f9fafb}pre{white-space:pre-wrap;overflow-wrap:anywhere;"
                "line-height:1.6;background:#1f2937;padding:1.5rem;border-radius:.6rem}"
                "</style></head><body><h1>NBA digest</h1><pre>"
                f"{html.escape(text)}</pre></body></html>"
            )
            args.html.write_text(page, encoding="utf-8")
    if message is None:
        return code
    print(f"\n{message}")
    if not args.deliver:
        return code
    images_sent, image_error = send_board(board) if board else (False, None)
    if image_error:
        print(f"ERROR: NBA images failed, sending the text message: {image_error}", file=sys.stderr)
    if not images_sent:
        delivered, error = deliver_digest(message)
        if not delivered:
            print(f"ERROR: message delivery failed: {error}", file=sys.stderr)
            return code or EXIT_DELIVERY_FAILED
    print("images delivered" if images_sent else "message delivered")
    # A failed run is what tells the owner: the workflow's failure notice goes out on any non-zero exit.
    return EXIT_IMAGES_FAILED if image_error else code


if __name__ == "__main__":
    raise SystemExit(main())
