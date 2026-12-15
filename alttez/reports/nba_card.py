"""NBA digest as a 1080 px wide PNG card plus its Telegram caption.

Drawn with Pillow at twice the output size and reduced with Lanczos, so shapes are smooth.
Fonts are the subsets of Sora and Inter committed under ``alttez/reports/assets``.
"""

from __future__ import annotations

import io
import re
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from alttez.reports.brand import BLUE, COPPER, GRAPHITE, ISOTYPE_SVG, IVORY, SITE, TAGLINE, WARNING
from alttez.reports.nba_decision_context import HEADLINE_GAP_POINTS, MODEL_ALONE, TIER_TITLE, DecisionContext, group_record
from alttez.reports.nba_digest import MIN_GAMES_FOR_INTERVAL, DigestInput
from alttez.reports.nba_telegram import RESEARCH_NOTE, esc
from alttez.reports.nba_view import (
    ACCURACY_EXPLAINER,
    BRIER_EXPLAINER,
    COIN_FLIP_BRIER,
    DISAGREEMENT_POINTS,
    MARKET_EXPLAINER,
    DigestView,
    GameView,
    build_view,
    long_date,
    pct,
    pct_whole,
    short_date,
)

ASSETS = Path(__file__).resolve().parent / "assets"
CARD_WIDTH = 1080
MAX_CARD_HEIGHT = 4000
CAPTION_LIMIT = 1024
SCALE = 2
MARGIN = 56
CONTENT = CARD_WIDTH - 2 * MARGIN
ROW_PADS = (26, 22, 18, 14, 10)
MIN_ROW_PAD = ROW_PADS[-1]
SUMMARY_TEXT_PX = 30
HEADLINE_PX = 42
HEADLINE_LEADING = 56
SUMMARY_PAD = 32
SUMMARY_PANEL_GAP = 28
TIER_BAR_AREA = 150
TIER_BAR_WIDTH = 64
TIER_AXIS_FLOOR = 0.5
TIER_AXIS_CEILING = 0.7

Rgb = tuple[int, int, int]


def _rgb(hex_color: str) -> Rgb:
    return int(hex_color[1:3], 16), int(hex_color[3:5], 16), int(hex_color[5:7], 16)


def _mix(a: Rgb, b: Rgb, t: float) -> Rgb:
    return (round(a[0] + (b[0] - a[0]) * t), round(a[1] + (b[1] - a[1]) * t), round(a[2] + (b[2] - a[2]) * t))


BG = _rgb(GRAPHITE)
INK = _rgb(IVORY)
COPPER_RGB = _rgb(COPPER)
BLUE_RGB = _rgb(BLUE)
WARN_RGB = _rgb(WARNING)
LABEL = _mix(BG, INK, 0.55)
DIM = _mix(BG, INK, 0.72)
FAINT = _mix(BG, INK, 0.12)
PANEL = _mix(BG, INK, 0.05)
DISPLAY = "Sora-Bold.ttf"
BODY = "Inter-Regular.ttf"
STRONG = "Inter-SemiBold.ttf"


@lru_cache(maxsize=64)
def _font(name: str, size: float) -> ImageFont.FreeTypeFont:
    return ImageFont.truetype(str(ASSETS / name), round(size * SCALE))


def _isotype_polygons() -> list[list[tuple[float, float]]]:
    polygons = []
    for d in re.findall(r' d="([^"]+)"', ISOTYPE_SVG):
        points: list[tuple[float, float]] = []
        x = y = 0.0
        tokens = re.findall(r"[MHVLZ]|-?\d+(?:\.\d+)?", d)
        i = 0
        while i < len(tokens):
            cmd = tokens[i]
            i += 1
            if cmd in "ML":
                x, y = float(tokens[i]), float(tokens[i + 1])
                i += 2
            elif cmd == "H":
                x = float(tokens[i])
                i += 1
            elif cmd == "V":
                y = float(tokens[i])
                i += 1
            else:
                continue
            points.append((x, y))
        polygons.append(points)
    return polygons


@dataclass
class Canvas:
    """Draws in 1080 px units; ``dry`` runs the same calls without painting, to measure height."""

    height: int
    dry: bool = False

    def __post_init__(self) -> None:
        self.image: Image.Image | None = None
        if self.dry:
            return
        self.image = _background(self.height)
        self.draw = ImageDraw.Draw(self.image, "RGBA")

    def _box(self, x: float, y: float, w: float, h: float) -> tuple[float, float, float, float]:
        return (x * SCALE, y * SCALE, (x + w) * SCALE - 1, (y + h) * SCALE - 1)

    def rect(self, x, y, w, h, fill) -> None:
        if not self.dry:
            self.draw.rectangle(self._box(x, y, w, h), fill=fill)

    def rrect(self, x, y, w, h, r, fill=None, outline=None, width=1) -> None:
        if not self.dry:
            self.draw.rounded_rectangle(
                self._box(x, y, w, h), radius=r * SCALE, fill=fill, outline=outline, width=round(width * SCALE)
            )

    def pill(self, x, y, w, h, fill) -> None:
        """Fully rounded bar. Built from two discs and a rectangle, which stays smooth where ``rounded_rectangle`` frays."""
        w = max(w, h)
        r = h / 2
        self.ellipse(x + r, y + r, r, fill=fill)
        self.ellipse(x + w - r, y + r, r, fill=fill)
        self.rect(x + r, y, w - h, h, fill)

    def ellipse(self, cx, cy, r, fill=None, outline=None, width=1) -> None:
        if not self.dry:
            self.draw.ellipse(
                ((cx - r) * SCALE, (cy - r) * SCALE, (cx + r) * SCALE, (cy + r) * SCALE),
                fill=fill,
                outline=outline,
                width=round(width * SCALE),
            )

    def line(self, x1, y1, x2, y2, fill, width=1) -> None:
        if not self.dry:
            self.draw.line((x1 * SCALE, y1 * SCALE, x2 * SCALE, y2 * SCALE), fill=fill, width=round(width * SCALE))

    def polygon(self, points, fill) -> None:
        if not self.dry:
            self.draw.polygon([(px * SCALE, py * SCALE) for px, py in points], fill=fill)

    def width_of(self, text: str, font: str, size: float, tracking: float = 0.0) -> float:
        base = _font(font, size).getlength(text) / SCALE
        return base + tracking * max(0, len(text) - 1)

    def text(self, x, y, text, font, size, fill, *, align="l", tracking=0.0) -> None:
        """Draw ``text`` with its baseline at ``y``; ``align`` is l, c or r around ``x``."""
        if self.dry:
            return
        width = self.width_of(text, font, size, tracking)
        left = x - width / 2 if align == "c" else x - width if align == "r" else x
        face = _font(font, size)
        if not tracking:
            self.draw.text((left * SCALE, y * SCALE), text, font=face, fill=fill, anchor="ls")
            return
        for ch in text:
            self.draw.text((left * SCALE, y * SCALE), ch, font=face, fill=fill, anchor="ls")
            left += face.getlength(ch) / SCALE + tracking

    def wrap(self, text: str, font: str, size: float, max_width: float) -> list[str]:
        lines: list[str] = []
        current = ""
        for word in text.split():
            candidate = f"{current} {word}" if current else word
            if current and self.width_of(candidate, font, size) > max_width:
                lines.append(current)
                current = word
            else:
                current = candidate
        if current:
            lines.append(current)
        return lines

    def paragraph(self, x, y, text, font, size, fill, max_width, leading) -> float:
        for line in self.wrap(text, font, size, max_width):
            self.text(x, y, line, font, size, fill)
            y += leading
        return y

    def isotype(self, x, y, size) -> None:
        if self.dry:
            return
        for points in _isotype_polygons():
            self.polygon([(x + px / 48 * size, y + py / 48 * size) for px, py in points], COPPER_RGB)

    def png(self) -> bytes:
        assert self.image is not None
        out = self.image.resize((CARD_WIDTH, self.height), Image.Resampling.LANCZOS)
        buffer = io.BytesIO()
        out.save(buffer, format="PNG", optimize=True)
        return buffer.getvalue()


def _background(height: int) -> Image.Image:
    """Vertical graphite gradient with the soft copper glow of the brand CSS, built at 1x then enlarged."""
    small = Image.new("RGB", (CARD_WIDTH // 2, height // 2), BG)
    ramp = Image.linear_gradient("L").resize(small.size)
    top, bottom = (13, 15, 17), (21, 24, 27)
    small = Image.composite(Image.new("RGB", small.size, bottom), Image.new("RGB", small.size, top), ramp)
    radius = 210
    glow = Image.radial_gradient("L").resize((2 * radius, 2 * radius)).point(lambda v: max(0.0, 1 - v / 181) ** 2 * 255 * 0.2)
    mask = Image.new("L", small.size, 0)
    mask.paste(glow, (-radius, -radius))
    small = Image.composite(Image.new("RGB", small.size, COPPER_RGB), small, mask)
    return small.resize((CARD_WIDTH * SCALE, height * SCALE), Image.Resampling.BICUBIC)


def _section_label(c: Canvas, y: float, text: str, right: str | None = None) -> float:
    c.text(MARGIN, y, text, STRONG, 18, COPPER_RGB, tracking=2.2)
    if right:
        c.text(MARGIN + CONTENT, y, right, BODY, 18, LABEL, align="r")
    c.rect(MARGIN, y + 14, CONTENT, 1, FAINT)
    return y + 44


def _header(c: Canvas, label_px: float = 18, brand_px: float = 26) -> float:
    c.isotype(MARGIN, 44, 40)
    x = MARGIN + 54
    c.text(x, 73, "ALT", DISPLAY, brand_px, INK, tracking=3.6)
    c.text(x + c.width_of("ALT", DISPLAY, brand_px, 3.6) + 3.6, 73, "TEZ", DISPLAY, brand_px, COPPER_RGB, tracking=3.6)
    c.text(MARGIN + CONTENT, 71, "NBA DAILY", STRONG, label_px, LABEL, align="r", tracking=2.4)
    c.rect(MARGIN, 104, CONTENT, 1, FAINT)
    return 104


def _hero(c: Canvas, view: DigestView, y: float) -> float:
    y += 56
    c.text(MARGIN, y, long_date(view.today).upper(), STRONG, 18, COPPER_RGB, tracking=2.6)
    y += 58
    for line in c.wrap(view.headline, DISPLAY, 50, CONTENT):
        c.text(MARGIN, y, line, DISPLAY, 50, INK)
        y += 62
    y -= 8
    for line in c.wrap(view.subhead, BODY, 26, CONTENT):
        c.text(MARGIN, y + 8, line, BODY, 26, DIM)
        y += 36
    return y + 36


@dataclass(frozen=True, slots=True)
class Tile:
    label: str
    value: str
    caption: str


def _tiles(view: DigestView) -> list[Tile]:
    tiles: list[Tile] = []
    if view.games:
        top = view.strongest[0]
        favorite_abbr = top.home_abbreviation if top.p_home >= 0.5 else top.away_abbreviation
        tiles.append(Tile("THE MODEL LIKES", f"{favorite_abbr} {pct_whole(top.favorite_probability)}", f"over {top.underdog}"))
        gap_game = view.biggest_gap
        if gap_game is None:
            tiles.append(Tile("VS THE MARKET", "No line", view.coverage_sentence))
        else:
            kind = "biggest disagreement" if gap_game.disagrees else "largest gap"
            tiles.append(
                Tile("VS THE MARKET", f"{abs(gap_game.gap_points or 0.0):.1f} pts", f"{kind}: {gap_game.home_abbreviation}, {len(view.lined)} of {len(view.games)} lined")
            )
    else:
        tiles.append(Tile("THE MODEL LIKES", "No games", "nothing scheduled in the window"))
        tiles.append(Tile("VS THE MARKET", "No line", "no games to compare"))
    board = view.scoreboard
    if board is None or board.n == 0:
        tiles.append(Tile("TRACK RECORD", "No data", "no finished games graded yet"))
    elif board.interval is None:
        tiles.append(Tile("TRACK RECORD", "Too early", f"{board.n} games graded, {board.n_market} with a line"))
    else:
        word = {"served better": "Ahead", "market better": "Behind"}.get(board.interval.verdict, "Level")
        tiles.append(
            Tile("TRACK RECORD", word, f"Brier {board.served_brier_market:.4f} vs market {board.market_brier:.4f}")
        )
    return tiles


def _tile_row(c: Canvas, view: DigestView, y: float) -> float:
    gap = 18
    width = (CONTENT - 2 * gap) / 3
    for i, tile in enumerate(_tiles(view)):
        x = MARGIN + i * (width + gap)
        c.rrect(x, y, width, 164, 16, fill=PANEL, outline=FAINT)
        c.text(x + 22, y + 38, tile.label, STRONG, 16, LABEL, tracking=1.8)
        size = 34 if c.width_of(tile.value, DISPLAY, 34) < width - 44 else 28
        c.text(x + 22, y + 88, tile.value, DISPLAY, size, INK)
        for j, line in enumerate(c.wrap(tile.caption, BODY, 18, width - 44)[:2]):
            c.text(x + 22, y + 120 + j * 23, line, BODY, 18, DIM)
    return y + 164 + 44


def _legend(c: Canvas, y: float) -> None:
    x = MARGIN
    for color, label in ((BLUE_RGB, "Away team wins"), (COPPER_RGB, "Home team wins")):
        c.rrect(x, y - 11, 22, 11, 5, fill=color)
        c.text(x + 30, y, label, BODY, 18, DIM)
        x += 30 + c.width_of(label, BODY, 18) + 28
    c.rect(x + 8, y - 17, 3, 22, INK)
    c.text(x + 22, y, "Market's view (no tick: no line yet)", BODY, 18, DIM)


def _game_row(c: Canvas, game: GameView, y: float, pad: float) -> float:
    x0, x1 = MARGIN, MARGIN + CONTENT
    cluster = 84 if game.p_market is not None else 56
    if game.disagrees:
        c.rrect(x0 - 14, y - 8, CONTENT + 28, cluster + 14, 14, fill=(*WARN_RGB, 22))
    away_dim = game.p_home >= 0.5
    name_y = y + 24
    away_pct, home_pct = pct(1 - game.p_home, 0), pct(game.p_home, 0)
    away_x = x0 + c.width_of(away_pct, DISPLAY, 26) + 14
    c.text(x0, name_y, away_pct, DISPLAY, 26, DIM if away_dim else INK)
    c.text(away_x, name_y, game.away, STRONG, 26, DIM if away_dim else INK)
    c.text(x1, name_y, home_pct, DISPLAY, 26, INK if away_dim else DIM, align="r")
    c.text(x1 - c.width_of(home_pct, DISPLAY, 26) - 14, name_y, game.home, STRONG, 26, INK if away_dim else DIM, align="r")
    mid = (x0 + x1) / 2
    c.text(mid, name_y - 2, game.clock, BODY, 17, LABEL, align="c")
    bar_y, bar_h = y + 38, 14
    split = x0 + CONTENT * (1 - game.p_home)
    gap = 1.5
    c.pill(x0, bar_y, split - x0 - gap, bar_h, BLUE_RGB)
    home_x = min(split + gap, x1 - bar_h)
    c.pill(home_x, bar_y, x1 - home_x, bar_h, COPPER_RGB)
    if game.p_market is None:
        return y + cluster + pad
    tick = x0 + CONTENT * (1 - game.p_market)
    c.rect(tick - 1.5, bar_y - 6, 3, bar_h + 12, WARN_RGB if game.disagrees else INK)
    label = f"market {pct(game.p_market)}  |  model {game.gap_points or 0.0:+.1f} pts"
    c.text(mid, bar_y + bar_h + 26, label, STRONG if game.disagrees else BODY, 18, WARN_RGB if game.disagrees else DIM, align="c")
    return y + cluster + pad


def _slate(c: Canvas, view: DigestView, y: float, pad: float, shown: int) -> float:
    if not view.games:
        return y
    y = _section_label(c, y, "THE SLATE", f"{len(view.games)} games, times in UTC")
    _legend(c, y)
    y += 40
    remaining = shown
    for day, games in view.by_day:
        if remaining <= 0:
            break
        y += 26
        c.text(MARGIN, y + 8, short_date(day), DISPLAY, 21, INK)
        c.text(MARGIN + c.width_of(short_date(day), DISPLAY, 21) + 14, y + 8, f"{len(games)} games", BODY, 18, LABEL)
        y += 34
        for game in games[:remaining]:
            y = _game_row(c, game, y, pad)
        remaining -= len(games)
    y += 14
    hidden = len(view.games) - shown
    if hidden > 0:
        c.text(MARGIN, y + 14, f"{hidden} more games are in the full report", BODY, 18, LABEL)
        y += 36
    return y + 20


def _callout(c: Canvas, view: DigestView, y: float) -> float:
    if not view.games:
        return y
    game = view.biggest_gap
    height = 226
    c.rrect(MARGIN, y, CONTENT, height, 18, fill=(*COPPER_RGB, 36), outline=(*COPPER_RGB, 110), width=1.5)
    if game is None:
        c.text(MARGIN + 28, y + 42, "NO MARKET LINES YET", STRONG, 17, COPPER_RGB, tracking=2.2)
        c.paragraph(MARGIN + 28, y + 94, "Every forecast above comes from the rating model alone. When a betting line appears, the model blends it in and this panel compares the two.", BODY, 22, DIM, CONTENT - 56, 32)
        return y + 150 + 44
    label = "WHERE THE MODEL DISAGREES MOST" if game.disagrees else "BIGGEST GAP WITH THE MARKET"
    c.text(MARGIN + 28, y + 42, label, STRONG, 17, COPPER_RGB, tracking=2.2)
    c.text(MARGIN + 28, y + 90, game.home, DISPLAY, 34, INK)
    c.text(MARGIN + CONTENT - 28, y + 90, f"{abs(game.gap_points or 0.0):.1f} pts", DISPLAY, 34, WARN_RGB if game.disagrees else INK, align="r")
    bar_x, bar_w = MARGIN + 28, CONTENT - 56
    for i, (name, p, color) in enumerate((("Model", game.p_home, COPPER_RGB), ("Market", game.p_market or 0.0, INK))):
        row_y = y + 124 + i * 34
        c.text(bar_x, row_y + 12, name, STRONG, 18, DIM)
        track_x = bar_x + 88
        track_w = bar_w - 88 - 80
        c.pill(track_x, row_y + 2, track_w, 10, FAINT)
        c.pill(track_x, row_y + 2, track_w * p, 10, color)
        c.text(bar_x + bar_w, row_y + 13, pct(p), STRONG, 20, INK, align="r")
    verdict = (
        f"Gap of {DISAGREEMENT_POINTS:.0f} points or more: this is where the model and the market part ways."
        if game.disagrees
        else f"Inside the {DISAGREEMENT_POINTS:.0f} point band, so the model and the market see this game the same way."
    )
    c.text(bar_x, y + height - 18, verdict, BODY, 19, DIM)
    return y + height + 44


def _skipped(c: Canvas, view: DigestView, y: float) -> float:
    if not view.skipped:
        return y
    height = 66 + 30 * len(view.skipped)
    c.rrect(MARGIN, y, CONTENT, height, 14, fill=(*WARN_RGB, 20), outline=(*WARN_RGB, 90))
    c.text(MARGIN + 24, y + 38, "NOT PREDICTED", STRONG, 17, WARN_RGB, tracking=2.2)
    for i, item in enumerate(view.skipped):
        c.text(MARGIN + 24, y + 72 + i * 30, f"{item.label}: {item.reason}", BODY, 20, DIM)
    return y + height + 44


def _brier_bars(c: Canvas, view: DigestView, y: float) -> float:
    board = view.scoreboard
    assert board is not None
    c.text(MARGIN, y, "Brier score on the games with a line (lower is better)", STRONG, 20, INK)
    y += 22
    left, width = MARGIN + 150, CONTENT - 150 - 90
    scale = 0.30
    for name, value, color in (("Model", board.served_brier_market, COPPER_RGB), ("Market", board.market_brier, BLUE_RGB)):
        y += 38
        c.text(MARGIN, y + 6, name, STRONG, 20, DIM)
        c.pill(left, y - 10, width, 20, FAINT)
        c.pill(left, y - 10, width * value / scale, 20, color)
        c.text(left + width + 82, y + 7, f"{value:.4f}", DISPLAY, 22, INK, align="r")
    coin_x = left + width * COIN_FLIP_BRIER / scale
    c.rect(coin_x - 1, y - 76, 2, 100, WARN_RGB)
    c.text(coin_x, y + 44, "coin flip 0.25", BODY, 18, WARN_RGB, align="c")
    c.text(left, y + 44, "0 is perfect", BODY, 18, LABEL)
    return y + 74


def _interval_plot(c: Canvas, view: DigestView, y: float) -> float:
    board = view.scoreboard
    assert board is not None
    interval = board.interval
    c.text(MARGIN, y, "Model minus market, with the 95% range", STRONG, 20, INK)
    y += 18
    if interval is None:
        c.text(MARGIN, y + 34, f"The range appears once {MIN_GAMES_FOR_INTERVAL} games with a line are graded; {board.n_market} so far.", BODY, 20, DIM)
        return y + 64
    span = max(abs(interval.low), abs(interval.high), abs(interval.mean)) * 1.7
    left, width = MARGIN + 20, CONTENT - 40
    cx = left + width / 2

    def px(v: float) -> float:
        return cx + width / 2 * v / span

    top, height = y + 14, 78
    c.rrect(left, top, width / 2, height, 10, fill=(*COPPER_RGB, 26))
    c.rrect(cx, top, width / 2, height, 10, fill=(*BLUE_RGB, 26))
    mid_y = top + height / 2
    c.rect(cx - 1, top - 6, 2, height + 12, INK)
    colour = COPPER_RGB if interval.verdict == "served better" else BLUE_RGB if interval.verdict == "market better" else INK
    c.rect(px(interval.low), mid_y - 3, px(interval.high) - px(interval.low), 6, colour)
    for v in (interval.low, interval.high):
        c.rect(px(v) - 1.5, mid_y - 13, 3, 26, colour)
    c.ellipse(px(interval.mean), mid_y, 9, fill=colour, outline=BG, width=2.5)
    c.text(left + 12, top + 24, "model better", STRONG, 17, COPPER_RGB)
    c.text(left + width - 12, top + 24, "market better", STRONG, 17, _mix(BLUE_RGB, INK, 0.4), align="r")
    c.text(cx, top - 12, "0 = level", BODY, 17, DIM, align="c")
    c.text(px(interval.low), top + height + 28, f"{interval.low:+.4f}", BODY, 17, DIM, align="c")
    c.text(px(interval.high), top + height + 28, f"{interval.high:+.4f}", BODY, 17, DIM, align="c")
    c.text(px(interval.mean), top + height + 28, f"{interval.mean:+.4f}", STRONG, 18, INK, align="c")
    return top + height + 50


def _scoreboard(c: Canvas, view: DigestView, y: float) -> float:
    board = view.scoreboard
    if board is None:
        return y
    y = _section_label(c, y, "THE SCOREBOARD", f"{board.n} finished games")
    if board.n == 0:
        c.text(MARGIN, y + 20, "No finished games are graded yet. This block fills in as results arrive.", BODY, 20, DIM)
        return y + 80
    gap = 18
    width = (CONTENT - 2 * gap) / 3
    figures = [(pct(board.served_accuracy), "picked the winner", f"{board.n} games")]
    if board.n_market:
        figures.append((f"{board.served_brier_market:.4f}", "model Brier score", f"{board.n_market} games with a line"))
        figures.append((f"{board.market_brier:.4f}", "market Brier score", "same games"))
    else:
        figures.append((f"{board.served_brier:.4f}", "model Brier score", f"{board.n} games"))
        figures.append(("n/a", "market Brier score", "no graded game had a line"))
    for i, (value, label, caption) in enumerate(figures):
        x = MARGIN + i * (width + gap)
        c.rrect(x, y, width, 122, 16, fill=PANEL, outline=FAINT)
        c.text(x + 22, y + 56, value, DISPLAY, 38, INK)
        c.text(x + 22, y + 84, label, STRONG, 19, DIM)
        c.text(x + 22, y + 106, caption, BODY, 17, LABEL)
    y += 122 + 44
    if board.n_market:
        y = _brier_bars(c, view, y)
        y += 28
        y = _interval_plot(c, view, y)
        verdict = board.interval.sentence if board.interval else "Too few games with a line to say who is ahead yet."
        y += 16
        for line in c.wrap(verdict, STRONG, 20, CONTENT):
            c.text(MARGIN, y + 8, line, STRONG, 20, INK)
            y += 30
        y += 14
    if board.upgrade is not None:
        up = board.upgrade
        c.text(
            MARGIN, y + 8,
            f"{up.n} games were first predicted without a line. Brier {up.elo_brier:.4f} before, {up.blend_brier:.4f} after the line arrived.",
            BODY, 19, DIM,
        )
        y += 38
    for text in (BRIER_EXPLAINER, ACCURACY_EXPLAINER, MARKET_EXPLAINER):
        y = c.paragraph(MARGIN, y + 8, text, BODY, 19, LABEL, CONTENT, 28)
    return y + 24


def _footer(c: Canvas, view: DigestView, y: float) -> float:
    c.rect(MARGIN, y, CONTENT, 1, FAINT)
    y += 40
    c.text(MARGIN, y, TAGLINE, STRONG, 17, COPPER_RGB, tracking=2.0)
    c.text(MARGIN + CONTENT, y, SITE, BODY, 18, LABEL, align="r")
    y += 14
    for text in (view.data_note, view.attribution):
        if text:
            y = c.paragraph(MARGIN, y + 20, text, BODY, 17, LABEL, CONTENT, 24)
    return y + 44


def _compose(c: Canvas, view: DigestView, pad: float, shown: int) -> float:
    y = _header(c)
    y = _hero(c, view, y)
    y = _tile_row(c, view, y)
    y = _callout(c, view, y)
    y = _skipped(c, view, y)
    y = _slate(c, view, y, pad, shown)
    y = _scoreboard(c, view, y)
    return _footer(c, view, y)


def _fit(view: DigestView) -> tuple[int, float, int]:
    """Pick the most generous row spacing that keeps the card within the limit, dropping games only if needed."""
    total = len(view.games)
    for pad in ROW_PADS:
        height = round(_compose(Canvas(0, dry=True), view, pad, total))
        if height <= MAX_CARD_HEIGHT:
            return height, pad, total
    shown = total
    while shown > 0:
        shown -= 1
        height = round(_compose(Canvas(0, dry=True), view, MIN_ROW_PAD, shown))
        if height <= MAX_CARD_HEIGHT:
            break
    return height, MIN_ROW_PAD, shown


@dataclass(frozen=True, slots=True)
class Item:
    title: str
    detail: str
    tag: str | None = None


@dataclass(frozen=True, slots=True)
class Panel:
    label: str
    items: tuple[Item, ...]


def _summary_panels(context: DecisionContext) -> tuple[Panel, ...]:
    lean: list[Item] = []
    for group in context.strongest_groups:
        for i, r in enumerate(group):
            last = i == len(group) - 1
            lean.append(Item(r.call, group_record(group) if last else "", "no line" if r.no_line else None))
    if not lean:
        lean.append(Item("No games today", "Nothing is scheduled in the window."))
    differ = [
        Item(f"{r.home_abbreviation} {abs(r.market_gap or 0.0):.1f} pts", f"{r.gap_sentence} {r.tier_sentence}")
        for r in context.disagreements[:2]
    ]
    if context.agreement_sentence:
        differ.append(Item("No wide gap", context.agreement_sentence))
    if not differ:
        differ.append(Item("Nothing to compare", "No games are scheduled in the window."))
    ignore: list[Item] = []
    if context.per_game:
        flips = len(context.coin_flips)
        ignore.append(Item(f"{flips} coin flip{'s' if flips != 1 else ''}" if flips else "No coin flips", context.coin_flip_sentence or ""))
    cost = context.no_line_cost.sentence
    if context.no_line:
        ignore.append(Item(f"{len(context.no_line)} without a line", f"{context.no_line_sentence} {cost}"))
    else:
        ignore.append(Item("Without a line", cost))
    return (
        Panel("WHAT TO LEAN ON", tuple(lean)),
        Panel(f"WHERE THE {MODEL_ALONE.upper()} AND MARKET DIFFER", tuple(differ)),
        Panel("WHAT TO IGNORE", tuple(ignore)),
    )


def _tier_panel(c: Canvas, context: DecisionContext, y: float) -> float:
    """The gap tiers as a row of bars: how often the market was closer, from 50%, with the games under each bar."""
    tiers = context.disagreement
    if not tiers:
        return y
    inner = CONTENT - 2 * SUMMARY_PAD
    title = c.wrap(TIER_TITLE, DISPLAY, 34, inner)
    note = c.wrap(f"Gap between the {MODEL_ALONE} and the market, in points. Games under each bar. Bars start at 50%.", BODY, SUMMARY_TEXT_PX, inner)
    base = y + SUMMARY_PAD + 42 * len(title) + 8 + 40 * len(note) + 16 + 40 + TIER_BAR_AREA
    height = base + 76 + SUMMARY_PAD - y
    c.rrect(MARGIN, y, CONTENT, height, 18, fill=PANEL, outline=FAINT)
    x = MARGIN + SUMMARY_PAD
    row = y + SUMMARY_PAD
    for line in title:
        row += 42
        c.text(x, row, line, DISPLAY, 34, INK)
    row += 8
    for line in note:
        row += 40
        c.text(x, row, line, BODY, SUMMARY_TEXT_PX, DIM)
    ceiling = max([TIER_AXIS_CEILING, *(t.market_closer_share for t in tiers if t.enough)])
    slot = inner / len(tiers)
    for i, tier in enumerate(tiers):
        mid = x + slot * (i + 0.5)
        if tier.enough:
            bar = max(6.0, (tier.market_closer_share - TIER_AXIS_FLOOR) / (ceiling - TIER_AXIS_FLOOR) * TIER_BAR_AREA)
            c.rrect(mid - TIER_BAR_WIDTH / 2, base - bar, TIER_BAR_WIDTH, bar, 8, fill=COPPER_RGB)
            c.text(mid, base - bar - 12, f"{round(100 * tier.market_closer_share)}%", STRONG, SUMMARY_TEXT_PX, INK, align="c")
        else:
            c.text(mid, base - 12, "too few", BODY, SUMMARY_TEXT_PX, DIM, align="c")
        c.text(mid, base + 38, f"{tier.gap_points}+", STRONG, SUMMARY_TEXT_PX, INK, align="c")
        c.text(mid, base + 76, f"{tier.n:,}", BODY, SUMMARY_TEXT_PX, DIM, align="c")
    c.rect(x, base, inner, 2, LABEL)
    return y + height + SUMMARY_PANEL_GAP


def _panel(c: Canvas, panel: Panel, y: float) -> float:
    width = CONTENT - 2 * SUMMARY_PAD
    laid_out = [(item, c.wrap(item.detail, BODY, SUMMARY_TEXT_PX, width)) for item in panel.items]
    height = SUMMARY_PAD + 30 + sum(58 + 40 * len(lines) + 22 for _, lines in laid_out) + SUMMARY_PAD - 22
    top = y
    c.rrect(MARGIN, top, CONTENT, height, 18, fill=PANEL, outline=FAINT)
    x = MARGIN + SUMMARY_PAD
    y += SUMMARY_PAD + 24
    c.text(x, y, panel.label, STRONG, SUMMARY_TEXT_PX, COPPER_RGB, tracking=2.0)
    for item, lines in laid_out:
        y += 58
        c.text(x, y, item.title, DISPLAY, 38, INK)
        if item.tag:
            c.text(MARGIN + CONTENT - SUMMARY_PAD, y, item.tag.upper(), STRONG, SUMMARY_TEXT_PX, WARN_RGB, align="r", tracking=1.2)
        for line in lines:
            y += 40
            c.text(x, y, line, BODY, SUMMARY_TEXT_PX, DIM)
        y += 22
    return top + height + SUMMARY_PANEL_GAP


def _summary_hero(c: Canvas, view: DigestView, context: DecisionContext, y: float) -> float:
    y += 60
    c.text(MARGIN, y, long_date(view.today).upper(), STRONG, SUMMARY_TEXT_PX, COPPER_RGB, tracking=2.4)
    y += 22
    for line in c.wrap(context.headline, DISPLAY, HEADLINE_PX, CONTENT):
        y += HEADLINE_LEADING
        c.text(MARGIN, y, line, DISPLAY, HEADLINE_PX, INK)
    for line in c.wrap(view.coverage_sentence, BODY, SUMMARY_TEXT_PX, CONTENT):
        y += 44
        c.text(MARGIN, y, line, BODY, SUMMARY_TEXT_PX, DIM)
    return y + 40


def _summary_footer(c: Canvas, view: DigestView, y: float) -> float:
    c.rect(MARGIN, y, CONTENT, 1, FAINT)
    y += 20
    y = c.paragraph(MARGIN, y + 36, RESEARCH_NOTE, BODY, SUMMARY_TEXT_PX, DIM, CONTENT, 40)
    y += 14
    c.text(MARGIN, y + 20, TAGLINE, STRONG, SUMMARY_TEXT_PX, COPPER_RGB, tracking=1.6)
    c.text(MARGIN + CONTENT, y + 20, SITE, BODY, SUMMARY_TEXT_PX, LABEL, align="r")
    y = c.paragraph(MARGIN, y + 66, view.attribution, BODY, SUMMARY_TEXT_PX, LABEL, CONTENT, 38)
    return y + 30


def _compose_summary(c: Canvas, view: DigestView, context: DecisionContext) -> float:
    y = _header(c, label_px=SUMMARY_TEXT_PX, brand_px=SUMMARY_TEXT_PX)
    y = _summary_hero(c, view, context, y)
    lean, differ, ignore = _summary_panels(context)
    y = _panel(c, lean, y)
    y = _panel(c, differ, y)
    y = _tier_panel(c, context, y)
    y = _panel(c, ignore, y)
    return _summary_footer(c, view, y)


def _render_summary(view: DigestView, context: DecisionContext) -> bytes:
    height = round(_compose_summary(Canvas(0, dry=True), view, context))
    canvas = Canvas(height)
    _compose_summary(canvas, view, context)
    return canvas.png()


def render_nba_card(digest: DigestInput, context: DecisionContext | None = None) -> bytes:
    """The full card, or with a decision context the short summary card (the slate stays in the report)."""
    view = build_view(digest)
    if context is not None:
        return _render_summary(view, context)
    height, pad, shown = _fit(view)
    canvas = Canvas(height)
    _compose(canvas, view, pad, shown)
    return canvas.png()


def _decision_caption(view: DigestView, context: DecisionContext) -> list[str]:
    parts = [f"<b>ALTTEZ NBA</b>  {esc(long_date(view.today))}", f"<b>{esc(context.headline)}.</b>"]
    if context.per_game:
        calls = [
            ", ".join(f"{r.favorite_abbreviation} {pct_whole(r.confidence)}" for r in group) + f" ({group[0].short_record})"
            for group in context.strongest_groups
        ]
        parts.append("<b>Lean on:</b> " + esc("; ".join(calls)) + ".")
    if context.disagreements:
        gaps = ", ".join(f"{r.home_abbreviation} {abs(r.market_gap or 0.0):.1f} pts" for r in context.disagreements[:3])
        differ = f"{gaps}; {context.disagreements[0].tier.record_clause}."
    else:
        differ = f"none at {HEADLINE_GAP_POINTS} points or more today. {context.tier_sentence or ''}".strip()
    parts.append("<b>Differ:</b> " + esc(differ))
    ignore = []
    if context.per_game:
        flips = len(context.coin_flips)
        ignore.append(f"{flips} coin flip{'' if flips == 1 else 's'}")
        unlined = len(context.no_line)
        ignore.append(f"{unlined} game{'' if unlined == 1 else 's'} with no line")
    parts.append("<b>Ignore:</b> " + esc(", ".join(ignore) + ". Details in the report." if ignore else "nothing today."))
    return parts


def nba_card_caption(digest: DigestInput, context: DecisionContext | None = None) -> str:
    """Telegram caption (HTML parse mode) for the card, within the 1,024 character limit."""
    view = build_view(digest)
    if context is not None:
        return "\n\n".join(_decision_caption(view, context))
    parts = [f"<b>ALTTEZ NBA</b>  {esc(long_date(view.today))}", f"<b>{esc(view.headline)}.</b>", esc(view.subhead)]
    likes = [f"{esc(g.favorite)} {pct_whole(g.favorite_probability)}" for g in view.strongest]
    if likes:
        parts.append("Top calls: " + ", ".join(likes) + ".")
    board = view.scoreboard
    if board is not None and board.n_market:
        parts.append(
            esc(f"Track record: Brier {board.served_brier_market:.4f} vs market {board.market_brier:.4f} on {board.n_market} games. ")
            + esc(board.interval.sentence if board.interval else "")
        )
    elif board is not None and board.n:
        parts.append(esc(board.sentence))
    parts.append("<i>Bars: blue is the away side, copper the home side, the white tick is the market.</i>")
    caption = "\n\n".join(parts)
    while len(caption) > CAPTION_LIMIT and len(parts) > 3:
        parts.pop(-2 if len(parts) > 4 else -1)
        caption = "\n\n".join(parts)
    return caption
