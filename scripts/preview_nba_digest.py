"""Write the three NBA digest previews for one fixture state. Nothing is sent anywhere.

    python scripts/preview_nba_digest.py --state {today,empty,edge,gapday} --out DIR [--snapshot DIR]

With ``--snapshot`` (default ``data/snapshot``) every preview carries the decision layer: how far to
trust each call, from the walk-forward snapshot. ``--no-decisions`` writes the plain P9 previews.

Files land in ``DIR/<state>/``: ``A.txt`` and ``A-mock.html`` (Telegram message), ``B.png`` and
``B-caption.txt`` (image card), ``C.html`` and ``C-message.txt`` (report plus its short message).
"""

from __future__ import annotations

import argparse
import html
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from alttez.reports.nba_card import nba_card_caption, render_nba_card
from alttez.reports.nba_decision_context import DecisionContext, build_decision_context
from alttez.reports.nba_preview_states import STATES
from alttez.reports.nba_report import build_nba_report_message, nba_report_filename, render_nba_report_html
from alttez.reports.nba_telegram import build_nba_telegram_messages
from alttez.snapshot import read_snapshot

DEFAULT_SNAPSHOT = _REPO_ROOT / "data" / "snapshot"

MOCK_CSS = """
body { margin: 0; padding: 32px 16px; background: #0e1621; color: #f5f5f5; font: 15px/1.4 -apple-system, "Segoe UI", Roboto, sans-serif; }
.note { max-width: 460px; margin: 0 auto 18px; color: #7d8b99; font-size: 12px; }
.bubble { max-width: 460px; margin: 0 auto 14px; padding: 8px 12px 10px; background: #182533; border-radius: 14px 14px 14px 4px; white-space: pre-wrap; overflow-wrap: anywhere; }
.bubble code { font: 13px/1.4 Consolas, "SF Mono", monospace; color: #8fd1ff; }
.bubble blockquote { margin: 4px 0; padding: 2px 0 2px 10px; border-left: 3px solid #5aa0d8; color: #cfd8e0; white-space: pre-wrap; }
.bubble b { font-weight: 600; }
.count { max-width: 460px; margin: 0 auto 4px; color: #7d8b99; font-size: 11px; }
"""


def telegram_mock(messages: list[str]) -> str:
    bubbles = "".join(
        f'<div class="count">message {i} of {len(messages)}, {len(m)} characters</div><div class="bubble">{m}</div>'
        for i, m in enumerate(messages, start=1)
    )
    note = html.escape(
        "Approximation of how Telegram draws this HTML message, not a screenshot. "
        "Fonts, bubble width and the monospace bar glyphs differ per device."
    )
    return (
        '<!doctype html><html lang="en"><head><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width, initial-scale=1">'
        f"<title>Telegram message approximation</title><style>{MOCK_CSS}</style></head>"
        f'<body><p class="note">{note}</p>{bubbles}</body></html>'
    )


def write_previews(state: str, out: Path, context: DecisionContext | None = None) -> list[Path]:
    digest = STATES[state]()
    target = out / state
    target.mkdir(parents=True, exist_ok=True)
    messages = build_nba_telegram_messages(digest, context)
    separator = "\n\n" + "=" * 12 + " next message " + "=" * 12 + "\n\n"
    files = {
        "A.txt": separator.join(messages),
        "A-mock.html": telegram_mock(messages),
        "B-caption.txt": nba_card_caption(digest, context),
        "C.html": render_nba_report_html(digest, context),
        "C-message.txt": build_nba_report_message(digest, context) + f"\n\n[attachment: {nba_report_filename(digest)}]",
    }
    written = []
    for name, content in files.items():
        path = target / name
        path.write_text(content, encoding="utf-8")
        written.append(path)
    card = target / "B.png"
    card.write_bytes(render_nba_card(digest, context))
    written.append(card)
    return written


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--state", choices=sorted(STATES), required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--snapshot", type=Path, default=DEFAULT_SNAPSHOT)
    parser.add_argument("--no-decisions", action="store_true")
    args = parser.parse_args(argv)
    context = None if args.no_decisions else build_decision_context(read_snapshot(args.snapshot), STATES[args.state]())
    for path in write_previews(args.state, args.out, context):
        print(path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
