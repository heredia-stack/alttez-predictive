"""Delivery of the NBA digest as a decision card, with the plain text digest as the fallback.

``text`` sends the digest as before. ``card`` sends the card as a photo with its caption and the
report as a document. Any failure before the photo is delivered, and an unknown format, sends the
text digest instead, so a failed card never costs the reader the day's digest. A failed document
after a delivered photo is logged and the digest still counts as delivered.
"""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

from alttez.reports.nba_card import nba_card_caption, render_nba_card
from alttez.reports.nba_decision_context import build_decision_context
from alttez.reports.nba_digest import DigestInput, deliver_digest
from alttez.reports.nba_report import build_nba_report_message, nba_report_filename, render_nba_report_html
from alttez.reports.telegram_delivery import send_document, send_photo, telegram_config
from alttez.snapshot import read_snapshot

FORMAT_TEXT = "text"
FORMAT_CARD = "card"


def _log(message: str) -> None:
    print(f"WARNING: {message}", file=sys.stderr)


def _deliver_card(digest: DigestInput, snapshot_dir: Path) -> tuple[bool, str | None] | None:
    """Send the card and the report. ``None`` means nothing was delivered and the caller falls back to text."""
    token, chat_id = telegram_config()
    if not token or not chat_id:
        return None
    try:
        context = build_decision_context(read_snapshot(snapshot_dir), digest)
        png = render_nba_card(digest, context)
        caption = nba_card_caption(digest, context)
        report = render_nba_report_html(digest, context)
        message = build_nba_report_message(digest, context)
    except Exception as exc:
        _log(f"NBA card could not be built ({type(exc).__name__}: {exc}); sending the text digest")
        return None
    sent, error = send_photo(token, chat_id, png, caption)
    if not sent:
        _log(f"NBA card photo was not delivered ({error}); sending the text digest")
        return None
    try:
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / nba_report_filename(digest)
            path.write_text(report, encoding="utf-8")
            sent, error = send_document(token, chat_id, path, message)
    except OSError as exc:
        sent, error = False, str(exc)
    if not sent:
        _log(f"NBA report document was not delivered ({error}); the card was")
    return True, None


def deliver_nba_digest(digest: DigestInput, text: str, *, snapshot_dir: Path, fmt: str) -> tuple[bool, str | None]:
    """Deliver the day's digest in ``fmt``. Returns (delivered, error) like ``deliver_digest``."""
    if fmt == FORMAT_CARD:
        result = _deliver_card(digest, snapshot_dir)
        if result is not None:
            return result
    elif fmt != FORMAT_TEXT:
        _log(f"unknown NBA digest format {fmt!r}; sending the text digest")
    return deliver_digest(text)
