"""Send the NBA images. Every failure is returned, never raised, so the text message can still go out."""

from __future__ import annotations

from collections.abc import Callable

from alttez.reports.nba_images import Board, board_caption, render_board
from alttez.reports.telegram_delivery import send_photo, telegram_config


def send_board(build: Callable[[], Board | None]) -> tuple[bool, str | None]:
    """``(True, None)`` when every image arrived; ``(False, reason)`` when one may not have.

    ``(False, None)`` means there is nothing to draw, or no Telegram to send it to, and the text
    message is the message of the day. Photos go one by one: an album shows them as small tiles.
    """
    token, chat_id = telegram_config()
    if not token or not chat_id:
        return False, None
    try:
        board = build()
        if board is None:
            return False, None
        caption = board_caption(board)
        for number, png in enumerate(render_board(board), start=1):
            sent, error = send_photo(token, chat_id, png, caption if number == 1 else None)
            if not sent:
                return False, f"image {number} was not confirmed by Telegram: {error}"
    except Exception as exc:  # A lost message is worse than any bug here; the reason is reported.
        # Only the type: a bad token or URL raises with the request path, which holds the token.
        return False, type(exc).__name__
    return True, None
