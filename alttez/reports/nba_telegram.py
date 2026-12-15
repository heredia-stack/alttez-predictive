"""NBA digest as Telegram HTML messages (``parse_mode=HTML``): the answer first, the full slate after.

Only tags Telegram accepts are used (``b``, ``i``, ``code``, ``blockquote``). Every message is
cut between lines, never inside a tag, and stays under the 4,096 character limit counted on
the markup itself, which is stricter than Telegram's own count of the visible text.
"""

from __future__ import annotations

import html
from dataclasses import dataclass

from alttez.reports.nba_decision_context import MODEL_ALONE, DecisionContext, GameReading, group_record
from alttez.reports.nba_digest import MIN_GAMES_FOR_INTERVAL, DigestInput
from alttez.reports.nba_view import (
    ACCURACY_EXPLAINER,
    BRIER_EXPLAINER,
    MARKET_EXPLAINER,
    DigestView,
    GameView,
    build_view,
    long_date,
    pct,
    pct_whole,
    short_date,
)
from alttez.reports.telegram_delivery import TELEGRAM_MESSAGE_LIMIT

BAR_CELLS = 10
MAX_MARKET_ROWS = 6
MAX_NOTE_CHARS = 300
PART_PREFIX_RESERVE = 60
MAX_CALLS = 3
RESEARCH_NOTE = "Statistical research on how far to trust a probability, not betting advice."
RECORD_EXPLAINER = (
    "A record counts earlier games in which the model gave a side the same range of probability and shows how often "
    "that side won, with a 95% range. The more games, the narrower the range."
)


def esc(text: str) -> str:
    return html.escape(text, quote=False)


def bold(text: str) -> str:
    return f"<b>{esc(text)}</b>"


def quote(text: str) -> str:
    return f"<blockquote>{esc(text)}</blockquote>"


def text_bar(p_home: float) -> str:
    filled = min(BAR_CELLS, max(0, round(p_home * BAR_CELLS)))
    return "█" * filled + "░" * (BAR_CELLS - filled)


@dataclass(frozen=True, slots=True)
class Section:
    heading: str | None
    lines: tuple[str, ...]

    def pieces(self, limit: int) -> list[str]:
        """Render the section in as few pieces as fit ``limit``, repeating the heading on each."""
        pieces: list[str] = []
        body: list[str] = []

        def render(lines: list[str]) -> str:
            if self.heading is None:
                return "\n".join(lines)
            suffix = " (continued)" if pieces else ""
            return "\n".join([bold(self.heading + suffix), *lines])

        for line in self.lines:
            if body and len(render([*body, line])) > limit:
                pieces.append(render(body))
                body = []
            body.append(line)
        if body:
            pieces.append(render(body))
        return pieces


def _tags(reading: GameReading | None) -> str:
    if reading is None:
        return ""
    flags = (("coin flip", reading.coin_flip), ("no line", reading.no_line), ("wide gap", reading.disagrees))
    tags = [name for name, on in flags if on]
    return f" <i>({', '.join(tags)})</i>" if tags else ""


def _game_line(game: GameView, reading: GameReading | None = None) -> str:
    away, home = esc(game.away), esc(game.home)
    if game.p_home >= 0.5:
        names = f"{away} at <b>{home}</b>"
    else:
        names = f"<b>{away}</b> at {home}"
    return f"<code>{text_bar(game.p_home)}</code> {pct_whole(game.p_home)} {names}{_tags(reading)}"


def _likes(view: DigestView) -> Section | None:
    if not view.games:
        return None
    lines = [
        f"{i}. {bold(g.favorite)} {pct_whole(g.favorite_probability)} over {esc(g.underdog)}"
        for i, g in enumerate(view.strongest, start=1)
    ]
    lines.append(quote(view.strongest[0].explainer))
    return Section("What the model likes", tuple(lines))


def _lean_on(context: DecisionContext) -> Section | None:
    if not context.per_game:
        return None
    lines: list[str] = []
    number = 0
    for group in context.strongest_groups:
        for r in group:
            number += 1
            lines.append(f"{number}. {bold(r.call)}{_tags(r)}")
        lines.append(esc(group_record(group)))
    lines.append(quote(RECORD_EXPLAINER))
    return Section("What to lean on", tuple(lines))


def _differ(context: DecisionContext) -> Section:
    lines = [f"{bold(r.gap_sentence)} {esc(r.tier_sentence)}" for r in context.disagreements[:MAX_CALLS]]
    if context.agreement_sentence:
        lines.append(esc(context.agreement_sentence))
    if context.tier_sentence:
        lines.append(esc(context.tier_sentence))
    return Section(f"Where the {MODEL_ALONE} and the market differ", tuple(lines))


def _ignore(context: DecisionContext) -> Section:
    sentences = (context.coin_flip_sentence, context.no_line_sentence, context.no_line_cost.sentence)
    return Section("What to ignore", tuple(esc(sentence) for sentence in sentences if sentence))


def _market_line(game: GameView) -> str:
    gap = game.gap_points or 0.0
    detail = f"model {pct(game.p_home)}, market {pct(game.p_market or 0.0)}, gap {gap:+.1f} points"
    name = f"{esc(game.home)}: "
    if game.disagrees:
        return f"<b>{name}{esc(detail)}</b>"
    return f"{name}{esc(detail)}"


def _market(view: DigestView) -> Section | None:
    if not view.games:
        return None
    ranked = sorted(view.lined, key=lambda g: -abs(g.gap_points or 0.0))
    lines = [esc(view.coverage_sentence)]
    lines.extend(_market_line(g) for g in ranked[:MAX_MARKET_ROWS])
    if len(ranked) > MAX_MARKET_ROWS:
        lines.append(esc(f"and {len(ranked) - MAX_MARKET_ROWS} more with a smaller gap"))
    if ranked:
        lines.append(quote(f"Disagreement means a gap of 3 points or more. {MARKET_EXPLAINER}"))
    return Section("Against the market", tuple(lines))


def _track_record(view: DigestView) -> Section | None:
    board = view.scoreboard
    if board is None:
        return None
    if board.n == 0:
        return Section("Track record", (esc("No finished games are graded yet."),))
    lines = [esc(f"{board.n} finished games. The model picked the winner in {pct(board.served_accuracy)}.")]
    if board.n_market:
        lines.append(
            esc(
                f"Brier score on the {board.n_market} games with a line: model {board.served_brier_market:.4f}, "
                f"market {board.market_brier:.4f}."
            )
        )
        if board.interval is not None:
            iv = board.interval
            lines.append(
                esc(f"Model minus market: {iv.mean:+.4f} (below zero favors the model), 95% range {iv.low:+.4f} to {iv.high:+.4f}.")
            )
            lines.append(bold(iv.sentence))
        else:
            lines.append(esc(f"Too few games with a line to say who is ahead; the comparison needs {MIN_GAMES_FOR_INTERVAL}."))
    lines.append(quote(f"{BRIER_EXPLAINER} {ACCURACY_EXPLAINER}"))
    return Section("Track record", tuple(lines))


def _slate(view: DigestView, context: DecisionContext | None = None) -> list[Section]:
    if not view.games:
        return []
    sections = [
        Section(
            "All games",
            (
                "<i>Bar and % are the chance the home team, named last, wins. Bold is the favorite. "
                "Times are UTC.</i>",
            ),
        )
    ]
    for day, games in view.by_day:
        sections.append(
            Section(short_date(day), tuple(_game_line(g, context.reading(g.game_id) if context else None) for g in games))
        )
    return sections


def _skipped(view: DigestView) -> Section | None:
    if not view.skipped:
        return None
    lines = tuple(esc(f"{s.label}: {s.reason}") for s in view.skipped)
    return Section("Not predicted", lines)


def _footer(view: DigestView, context: DecisionContext | None = None) -> Section:
    lines = [
        esc(f"{view.unresolved} earlier predictions are still waiting for a result."),
    ]
    if context is not None:
        lines.append(esc(RESEARCH_NOTE))
    if view.data_note:
        lines.append(esc(view.data_note))
    lines.extend(esc(note[:MAX_NOTE_CHARS]) for note in view.notes)
    lines.append(esc(view.attribution))
    return Section(None, ("<i>" + "\n".join(lines) + "</i>",))


def build_nba_telegram_messages(digest: DigestInput, context: DecisionContext | None = None) -> list[str]:
    view = build_view(digest)
    if context is None:
        head = [
            f"<b>ALTTEZ NBA</b>  {esc(long_date(view.today))}",
            "",
            bold(view.headline),
            esc(view.subhead),
        ]
        body = [_likes(view), _market(view)]
    else:
        head = [
            f"<b>ALTTEZ NBA</b>  {esc(long_date(view.today))}",
            "",
            bold(f"{context.headline}."),
            esc(view.coverage_sentence),
        ]
        body = [_lean_on(context), _differ(context), _ignore(context)]
    sections: list[Section | None] = [
        Section(None, tuple(head)),
        *body,
        _track_record(view),
        *_slate(view, context),
        _skipped(view),
        _footer(view, context),
    ]
    limit = TELEGRAM_MESSAGE_LIMIT - PART_PREFIX_RESERVE
    pieces = [piece for s in sections if s is not None for piece in s.pieces(limit)]
    messages: list[str] = []
    current = ""
    for piece in pieces:
        joined = f"{current}\n\n{piece}" if current else piece
        if current and len(joined) > limit:
            messages.append(current)
            current = piece
        else:
            current = joined
    messages.append(current)
    if len(messages) == 1:
        return messages
    total = len(messages)
    return [m if i == 1 else f"<b>ALTTEZ NBA</b>  part {i} of {total}\n\n{m}" for i, m in enumerate(messages, start=1)]
