"""Tell the owner on Telegram that a scheduled run failed. Stdlib only.

    python scripts/notify_run_failure.py --pipeline {all,soccer,nba,nba-grade} --run-url URL [--dry-run]

Exit codes: 0 sent or dry run, 1 not configured or the send failed.
"""

from __future__ import annotations

import argparse
import html
import os
import sys
from datetime import UTC, datetime
from http.client import HTTPException
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from alttez.reports.locale_es import BOGOTA, clock, long_date
from alttez.reports.telegram_delivery import send_message

FAILURES = {
    "all": "Falló el proceso diario (fútbol y NBA).",
    "soccer": "Falló el proceso de fútbol.",
    "nba": "Falló el pronóstico NBA; puede que el mensaje de hoy no haya salido bien.",
    "nba-grade": "Falló la calificación NBA de la mañana.",
}
_PREFIXES = ("ALTTEZ_ALERTS_TELEGRAM", "ALTTEZ_DAILY_BRIEF_TELEGRAM")


def destination() -> tuple[str, str] | None:
    for prefix in _PREFIXES:
        token = os.getenv(f"{prefix}_BOT_TOKEN", "").strip()
        chat_id = os.getenv(f"{prefix}_CHAT_ID", "").strip()
        if token and chat_id:
            return token, chat_id
    return None


def build_failure_text(pipeline: str, run_url: str, *, now: datetime) -> str:
    return (
        "ALTTEZ · falló la corrida automática\n"
        f"{long_date(now.astimezone(BOGOTA).date())}, {clock(now)} (hora de Bogotá)\n"
        "\n"
        f"{FAILURES[pipeline]}\n"
        f"Detalle: {run_url}"
    )


def main(argv: list[str] | None = None, *, now: datetime | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--pipeline", required=True, choices=sorted(FAILURES))
    parser.add_argument("--run-url", required=True)
    parser.add_argument("--dry-run", action="store_true", help="print the message without sending it")
    args = parser.parse_args(argv)

    text = build_failure_text(args.pipeline, args.run_url, now=now or datetime.now(UTC))
    if args.dry_run:
        print(text)
        return 0
    target = destination()
    if target is None:
        print("ERROR: no Telegram bot token and chat id pair is configured", file=sys.stderr)
        return 1
    try:
        sent, error = send_message(*target, html.escape(text))
    except (HTTPException, ValueError) as exc:
        # A malformed token raises with the request path, which contains it: print the type only.
        sent, error = False, type(exc).__name__
    if not sent:
        print(f"ERROR: failure notice not sent: {error}", file=sys.stderr)
        return 1
    print("failure notice sent")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
