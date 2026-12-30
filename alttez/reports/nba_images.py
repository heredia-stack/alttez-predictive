"""The delivered NBA images: today's games from the clearest to the closest, then how far to trust them.

Drawn with Pillow. Layout units are points of a 390 wide phone screen, so a size of 11 here reads
as 11 in the chat. Fonts are subsets of Sora and Inter under ``assets`` with their OFL licenses.
Wording, team names and dates are the text message's.
"""

from __future__ import annotations

import io
import math
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, date, datetime
from functools import lru_cache
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from alttez.nba import data
from alttez.nba.form import TeamForm, team_form
from alttez.nba.predict import NbaInputs, PlannedPrediction
from alttez.nba.store import ServedModel
from alttez.reports.brand import BLUE, COPPER, GRAPHITE, IVORY, WARNING
from alttez.reports.locale_es import BOGOTA, clock, long_date
from alttez.reports.nba_digest import DigestInput
from alttez.reports.nba_history import FLOAT_SLACK, WIDE_GAP, Band, History, load_history
from alttez.reports.nba_message import (
    LEGEND,
    SOURCE,
    TEAM_NAMES,
    confidence_label,
    note_lines,
    record_line,
    slate,
)

PHONE = 390
OUTPUT_WIDTH = 1080
SUPERSAMPLE = 2
SCALE = OUTPUT_WIDTH / PHONE * SUPERSAMPLE
GAMES_PER_PAGE = 3
MAX_PAGE_HEIGHT = 1000
MARGIN = 14
RIGHT = PHONE - MARGIN
ASSETS = Path(__file__).resolve().parent / "assets"
FONTS = {"display": "Sora-Bold.ttf", "body": "Inter-Regular.ttf", "strong": "Inter-SemiBold.ttf"}


def _rgb(value: str) -> tuple[int, int, int]:
    return int(value[1:3], 16), int(value[3:5], 16), int(value[5:7], 16)


def _mix(a: tuple[int, int, int], b: tuple[int, int, int], t: float) -> tuple[int, int, int]:
    return tuple(round(x + (y - x) * t) for x, y in zip(a, b, strict=True))


_IVORY, _INK, _COPPER = _rgb(IVORY), _rgb(GRAPHITE), _rgb(COPPER)
BACKGROUND = _mix(_IVORY, _COPPER, 0.025)
INK = _INK
DIM = _mix(_INK, _IVORY, 0.28)
RULE = _mix(_IVORY, _INK, 0.14)
TRACK = _mix(_IVORY, _INK, 0.11)
FAVORITE = _mix(_rgb(BLUE), _INK, 0.12)
UNDERDOG = _mix(_COPPER, _INK, 0.12)
UNDERDOG_TEXT = _mix(_COPPER, _INK, 0.32)
HIGHLIGHT = _mix(_IVORY, _rgb(WARNING), 0.36)


@dataclass(frozen=True, slots=True)
class Side:
    name: str
    home: bool
    percent: int
    form: TeamForm | None


@dataclass(frozen=True, slots=True)
class Matchup:
    """One game seen from the favorite of the served probability."""

    tipoff: datetime
    game_date: date
    tomorrow: bool
    neutral: bool
    favorite: Side
    underdog: Side
    model_percent: int
    """The model alone for the favorite, without the market line."""
    market_percent: int | None
    line: str | None
    wide_gap: bool
    band: Band | None
    """The record of favorites this confident; ``None`` when too few games back it."""


@dataclass(frozen=True, slots=True)
class Board:
    today: date
    us_today: date
    matchups: tuple[Matchup, ...]
    """Today's games from the clearest to the closest, then tomorrow's early ones the same way."""
    history: History
    record: str | None
    notes: tuple[str, ...]
    line_sources: tuple[str, ...]


def _line_text(planned: PlannedPrediction) -> str | None:
    margin = planned.row.market_spread
    if margin is None:
        return None
    if margin == 0:
        return "Línea pareja"
    abbreviation = planned.home_abbreviation if margin > 0 else planned.away_abbreviation
    return f"Línea {abbreviation} -{abs(margin):g}".replace(".", ",")


def _matchup(
    planned: PlannedPrediction, inputs: NbaInputs, history: History, us_today: date, tomorrow: bool
) -> Matchup:
    row = planned.row
    home_favored = row.p_home_served >= 0.5

    def for_favorite(p_home: float) -> int:
        return round(100 * (p_home if home_favored else 1 - p_home))

    def side(team_id: int, home: bool, percent: int) -> Side:
        form = team_form(inputs, team_id, season=planned.season, game_date=row.game_date, today=us_today)
        return Side(TEAM_NAMES[team_id], home, percent, form)

    percent = for_favorite(row.p_home_served)
    favorite_id, underdog_id = (row.home_team_id, row.away_team_id) if home_favored else (row.away_team_id, row.home_team_id)
    market = None if row.p_home_market is None else for_favorite(row.p_home_market)
    return Matchup(
        tipoff=row.tipoff_utc,
        game_date=row.game_date,
        tomorrow=tomorrow,
        neutral=planned.neutral,
        favorite=side(favorite_id, home_favored, percent),
        underdog=side(underdog_id, not home_favored, 100 - percent),
        model_percent=for_favorite(row.p_home_elo),
        market_percent=market,
        line=_line_text(planned),
        wide_gap=row.p_home_market is not None and abs(row.p_home_elo - row.p_home_market) >= WIDE_GAP - FLOAT_SLACK,
        band=history.band(row.served_model, row.p_home_served),
    )


def build_board(digest: DigestInput, inputs: NbaInputs, snapshot_dir: Path, *, now: datetime) -> Board | None:
    """``None`` when no game today is left to predict: that day keeps the text message."""
    todays, early, _ = slate(digest.run, now)
    if not todays:
        return None
    history = load_history(snapshot_dir)
    us_today = (now.astimezone(UTC) - data.LOCAL_DATE_OFFSET).date()
    matchups = []
    for group, tomorrow in ((todays, False), (early, True)):
        built = [_matchup(planned, inputs, history, us_today, tomorrow) for planned in group]
        matchups += sorted(built, key=lambda m: (-m.favorite.percent, m.tipoff))
    sources = {p.row.market_source.partition(":")[2] for p in (*todays, *early) if p.row.market_source}
    return Board(
        today=now.astimezone(BOGOTA).date(),
        us_today=us_today,
        matchups=tuple(matchups),
        history=history,
        record=None if digest.summary is None else record_line(digest.summary),
        notes=tuple(note_lines(digest)),
        line_sources=tuple(sorted(sources - {""})),
    )


def board_caption(board: Board) -> str:
    """Plain-text caption of the first photo: what a notification shows and the notes of the day."""
    today = sum(not m.tomorrow for m in board.matchups)
    early = len(board.matchups) - today
    count = f"{today} partido{'' if today == 1 else 's'} hoy"
    if early:
        count += f" y {early} mañana temprano"
    lines = [f"ALTTEZ NBA · {long_date(board.today)}", f"{count} (hora de Bogotá).", *board.notes]
    if board.record:
        lines.append(board.record)
    lines.append(SOURCE)
    return "\n".join(lines)


# Drawing


@lru_cache(maxsize=32)
def _font(weight: str, size: float) -> ImageFont.FreeTypeFont:
    return ImageFont.truetype(str(ASSETS / FONTS[weight]), round(size * SCALE))


class _Page:
    """A tall canvas that is cut to the height actually used."""

    def __init__(self) -> None:
        self.image = Image.new("RGB", (round(PHONE * SCALE), round(MAX_PAGE_HEIGHT * SCALE)), BACKGROUND)
        self.draw = ImageDraw.Draw(self.image)

    def width(self, text: str, weight: str, size: float) -> float:
        return _font(weight, size).getlength(text) / SCALE

    def text(self, x: float, y: float, text: str, weight: str, size: float, fill=INK, *, right: bool = False) -> float:
        """Draw with the baseline at ``y``; ``right`` ends the text at ``x``. Returns the width."""
        width = self.width(text, weight, size)
        left = x - width if right else x
        self.draw.text((left * SCALE, y * SCALE), text, font=_font(weight, size), fill=fill, anchor="ls")
        return width

    def paragraph(self, y: float, text: str, weight: str, size: float, fill=INK) -> float:
        """Wrap ``text`` between the margins; returns the baseline after the last line."""
        line = ""
        for word in text.split():
            candidate = f"{line} {word}" if line else word
            if line and self.width(candidate, weight, size) > RIGHT - MARGIN:
                self.text(MARGIN, y, line, weight, size, fill)
                y += size * 1.45
                line = word
            else:
                line = candidate
        self.text(MARGIN, y, line, weight, size, fill)
        return y + size * 1.45

    def rect(self, x: float, y: float, width: float, height: float, fill, radius: float = 0.0) -> None:
        box = (x * SCALE, y * SCALE, (x + width) * SCALE, (y + height) * SCALE)
        self.draw.rounded_rectangle(box, radius=min(radius, width / 2, height / 2) * SCALE, fill=fill)

    def diamond(self, x: float, y: float, r: float = 6.0) -> None:
        points = [(px * SCALE, py * SCALE) for px, py in ((x, y - r), (x + r, y), (x, y + r), (x - r, y))]
        self.draw.polygon(points, fill=_IVORY)
        self.draw.line(points + points[:2], fill=INK, width=round(1.6 * SCALE), joint="curve")

    def brand(self, today: date, page: int, pages: int) -> None:
        for shape in (
            ((4, 6), (22, 6), (22, 13), (16, 13), (16, 40), (9, 34), (9, 13), (4, 13)),
            ((26, 6), (44, 6), (44, 13), (39, 13), (39, 34), (32, 40), (32, 13), (26, 13)),
        ):
            self.draw.polygon([((14 + px / 48 * 22) * SCALE, (12 + py / 48 * 22) * SCALE) for px, py in shape], fill=_COPPER)
        self.text(42, 29, "ALTTEZ NBA", "display", 14)
        self.text(RIGHT, 29, f"{long_date(today)} · {page} de {pages}", "body", 11.5, DIM, right=True)

    def png(self, height: float) -> bytes:
        used = self.image.crop((0, 0, self.image.width, round(height * SCALE)))
        size = (OUTPUT_WIDTH, round(height * OUTPUT_WIDTH / PHONE))
        buffer = io.BytesIO()
        used.resize(size, Image.Resampling.LANCZOS).save(buffer, format="PNG")
        return buffer.getvalue()


def _streak_text(streak: int) -> str:
    if abs(streak) == 1:
        return f"{'ganó' if streak > 0 else 'perdió'} el último"
    return f"{'ganó' if streak > 0 else 'perdió'} {abs(streak)} seguidos"


def _rest_text(previous: date | None, game_date: date, us_today: date) -> str | None:
    if previous is None:
        return None
    days = (game_date - previous).days - 1
    if days <= 0:
        return "juega hoy" if previous >= us_today else "jugó ayer"
    return f"{days} día{'' if days == 1 else 's'} libre{'' if days == 1 else 's'}"


def _draw_team(page: _Page, side: Side, matchup: Matchup, us_today: date, top: float, *, right: bool) -> None:
    """Two lines under the bar: place, record and rest; then streak and the last ten."""
    edge = RIGHT if right else MARGIN
    place = "neutral" if matchup.neutral else "local" if side.home else "visita"
    form = side.form
    if form is None:
        page.text(edge, top, f"{place} · sin datos al día", "body", 11, DIM, right=right)
        return
    played = form.wins + form.losses
    start = f"{place} · {form.wins}-{form.losses}" if played else f"{place} · debuta"
    rest = _rest_text(form.previous_game, matchup.game_date, us_today)
    head = f"{start} · " if rest else start
    tired = rest in ("jugó ayer", "juega hoy")
    total = page.width(head, "body", 11) + (page.width(rest, "strong", 11) if rest else 0)
    x = edge - total if right else edge
    x += page.text(x, top, head, "body", 11)
    if rest:
        if tired:
            page.rect(x - 2, top - 10.5, page.width(rest, "strong", 11) + 4, 14, HIGHLIGHT, 3)
        page.text(x, top, rest, "strong" if tired else "body", 11, INK)
    if not form.last10:
        return
    step = 7.0
    squares = step * len(form.last10) - 1.4
    streak = _streak_text(form.streak)
    left = edge - squares if right else edge + page.width(streak, "body", 10.5) + 7
    page.text(edge - squares - 7 if right else edge, top + 16, streak, "body", 10.5, DIM, right=right)
    for i, won in enumerate(form.last10):
        if won:
            page.rect(left + i * step, top + 8, 5.6, 8, INK, 1.2)
        else:
            page.rect(left + i * step, top + 14, 5.6, 2, _mix(_IVORY, _INK, 0.34))


def _draw_matchup(page: _Page, matchup: Matchup, us_today: date, top: float) -> float:
    favorite, underdog = matchup.favorite, matchup.underdog
    page.rect(MARGIN, top, RIGHT - MARGIN, 0.8, RULE)
    label = confidence_label(favorite.percent)
    if label in ("alta", "muy alta"):
        label = f"confianza {label}"
    page.text(MARGIN, top + 16, f"{clock(matchup.tipoff)} · {label}", "body", 11, DIM)
    if matchup.band is not None:
        page.text(RIGHT, top + 16, f"favoritos así ganaron {round(100 * matchup.band.hit)} %", "body", 11, DIM, right=True)

    y = top + 40
    width = page.text(MARGIN, y, f"{favorite.percent} %", "display", 20, FAVORITE)
    page.text(MARGIN + width + 6, y, favorite.name, "strong", 13.5)
    width = page.text(RIGHT, y, f"{underdog.percent} %", "display", 20, UNDERDOG_TEXT, right=True)
    page.text(RIGHT - width - 6, y, underdog.name, "strong", 13.5, right=True)

    bar_top, bar_width = top + 49, RIGHT - MARGIN
    split = MARGIN + bar_width * favorite.percent / 100
    page.rect(MARGIN, bar_top, split - MARGIN - 1, 14, FAVORITE, 3)
    if underdog.percent:
        page.rect(split + 1, bar_top, RIGHT - split - 1, 14, UNDERDOG, 3)
    page.rect(MARGIN + bar_width / 2 - 0.7, bar_top - 3, 1.4, 20, INK)
    if matchup.market_percent is not None:
        page.diamond(MARGIN + bar_width * matchup.model_percent / 100, bar_top + 7)

    _draw_team(page, favorite, matchup, us_today, top + 80, right=False)
    _draw_team(page, underdog, matchup, us_today, top + 80, right=True)

    y = top + 115
    if matchup.market_percent is None:
        page.text(MARGIN, y, "Sin línea de mercado: el número es solo del modelo.", "body", 11, DIM)
        return top + 125
    if matchup.line:
        page.text(MARGIN, y, matchup.line, "strong", 11.5)
    compare = f"{favorite.name}: mercado {matchup.market_percent} %, modelo solo {matchup.model_percent} %"
    weight = "strong" if matchup.wide_gap else "body"
    if matchup.wide_gap:
        width = page.width(compare, weight, 11)
        page.rect(RIGHT - width - 4, y - 11.5, width + 8, 16, HIGHLIGHT, 4)
    page.text(RIGHT, y, compare, weight, 11, right=True)
    return top + 125


def _games_page(board: Board, games: Sequence[Matchup], number: int, pages: int) -> bytes:
    page = _Page()
    page.brand(board.today, number, pages)
    only_tomorrow = games[0].tomorrow
    page.text(MARGIN, 60, "Mañana temprano" if only_tomorrow else "¿Quién gana hoy?", "display", 23)
    page.text(MARGIN, 78, "Del más claro al más parejo · hora de Bogotá", "body", 11.5, DIM)
    y = 90.0
    for previous, matchup in zip((games[0], *games), games, strict=False):
        if matchup.tomorrow and not previous.tomorrow:
            page.text(MARGIN, y + 16, "Mañana temprano", "display", 14)
            y += 26
        y = _draw_matchup(page, matchup, board.us_today, y)
    page.rect(MARGIN, y, RIGHT - MARGIN, 0.8, RULE)
    if any(m.market_percent is not None for m in games):
        page.diamond(MARGIN + 6, y + 14)
        page.text(MARGIN + 18, y + 18, "modelo solo, sin mirar la línea. Raya central: 50 %.", "body", 11)
        y += 22
    if any(m.wide_gap for m in games):
        y = page.paragraph(
            y + 14,
            f"Resaltado: {round(100 * WIDE_GAP)} puntos o más entre ambos. En {_thousands(board.history.wide_n)} "
            f"casos así el mercado estuvo más cerca el {round(100 * board.history.wide_market_closer)} %.",
            "body",
            11,
        ) - 14
    y += 18
    page.text(MARGIN, y, SOURCE, "body", 9, DIM)
    if board.line_sources and any(m.market_percent is not None for m in games):
        y += 12
        page.text(MARGIN, y, f"Línea de hoy: {', '.join(board.line_sources)} vía ESPN.", "body", 9, DIM)
    return page.png(y + 12)


def _thousands(n: int) -> str:
    return f"{n:,}".replace(",", ".")


def _decimal(share: float) -> str:
    return f"{100 * share:.1f}".replace(".", ",")


def _trust_page(board: Board, number: int, pages: int) -> bytes:
    history = board.history
    page = _Page()
    page.brand(board.today, number, pages)
    page.text(MARGIN, 62, "¿Qué tanto creerle?", "display", 21)
    y = page.paragraph(
        81,
        f"Cuando el pronóstico con línea dijo esto, así salió ({_thousands(history.lined_n)} partidos, "
        f"{history.first_year} a {history.last_year}).",
        "body",
        11,
        DIM,
    )
    left, width = 102.0, 180.0
    for band in history.bands[ServedModel.BLEND]:
        today = sum(not m.tomorrow and m.market_percent is not None and m.band == band for m in board.matchups)
        page.text(MARGIN, y + 14, f"Dijo {round(100 * band.low)} a {round(100 * band.high)} %", "body", 11)
        page.rect(left, y + 2, width, 17, TRACK, 3)
        if not math.isnan(band.hit):
            page.rect(left, y + 2, width * band.hit, 17, FAVORITE if today else _mix(FAVORITE, _IVORY, 0.55), 3)
            page.text(left + width + 7, y + 15, f"{round(100 * band.hit)} %", "display", 13)
        if today:
            page.text(RIGHT, y + 14, f"hoy: {today}", "strong", 11, UNDERDOG_TEXT, right=True)
        page.text(left, y + 29, f"{_thousands(band.n)} partidos", "body", 9.5, DIM)
        y += 35

    y = page.paragraph(
        y + 18,
        f"El favorito ganó el {round(100 * history.hit)} % de {_thousands(history.n)} partidos "
        f"({history.first_year} a {history.last_year}).",
        "strong",
        11.5,
    )
    y = page.paragraph(
        y,
        f"Con línea acertó {_decimal(history.model_hit)} % y el mercado solo {_decimal(history.market_hit)} %.",
        "body",
        11,
        DIM,
    )
    if board.record:
        y = page.paragraph(y + 14, "Lo que ya publicamos", "display", 14)
        y = page.paragraph(y, board.record, "body", 11.5)
    for note in board.notes:
        y = page.paragraph(y + 6, note, "strong", 11, UNDERDOG_TEXT)
    y = page.paragraph(y + 10, LEGEND, "body", 11, DIM)
    y += 6
    page.text(MARGIN, y, SOURCE, "body", 9, DIM)
    page.text(MARGIN, y + 12, "Estadística, no consejo de apuesta.", "body", 9, DIM)
    return page.png(y + 24)


def render_board(board: Board) -> list[bytes]:
    """PNG pages: the games, at most ``GAMES_PER_PAGE`` each and evenly spread, then the trust page."""
    count = math.ceil(len(board.matchups) / GAMES_PER_PAGE)
    size, extra = divmod(len(board.matchups), count)
    pages, start = [], 0
    for number in range(1, count + 1):
        end = start + size + (number <= extra)
        pages.append(_games_page(board, board.matchups[start:end], number, count + 1))
        start = end
    pages.append(_trust_page(board, count + 1, count + 1))
    return pages
