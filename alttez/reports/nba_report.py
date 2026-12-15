"""NBA digest as a self-contained HTML report plus the short Telegram message that announces it.

The page embeds its fonts and brand CSS, loads nothing from the network, and reflows from a
360 px phone to a 1440 px desktop.
"""

from __future__ import annotations

import base64
import html
from functools import lru_cache

from alttez.reports.brand import ISOTYPE_SVG, SITE, TAGLINE, brand_css
from alttez.reports.nba_card import ASSETS, BODY, DISPLAY, STRONG
from alttez.reports.nba_decision_context import (
    MODEL_ALONE,
    HEADLINE_GAP_POINTS,
    SERVED_MODEL_IDS,
    TIER_TITLE,
    ConfidenceBand,
    DecisionContext,
    DisagreementTier,
    GameReading,
)
from alttez.reports.nba_digest import MIN_GAMES_FOR_INTERVAL, DigestInput
from alttez.reports.nba_telegram import RECORD_EXPLAINER, RESEARCH_NOTE, esc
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

MESSAGE_LIMIT = 600
BRIER_AXIS_MAX = 0.30
TIER_AXIS_FLOOR = 0.5
TIER_AXIS_CEILING = 0.7

REPORT_CSS = """
    html { color-scheme: dark; }
    body { min-height: 100vh; font-size: 16px; line-height: 1.5; }
    .wrap { max-width: 1040px; padding: 22px 18px 48px; }
    .topbar svg { flex: none; }
    .kicker { margin: 30px 0 0; color: var(--copper); font-size: 13px; font-weight: 600; letter-spacing: 0.14em; text-transform: uppercase; }
    .hero h1 { font-size: clamp(28px, 6vw, 48px); line-height: 1.12; margin: 10px 0 12px; }
    .hero .sub { margin: 0; color: rgba(245,247,248,0.72); font-size: clamp(16px, 2.4vw, 20px); }
    .tiles { display: grid; grid-template-columns: repeat(auto-fit, minmax(230px, 1fr)); gap: 14px; margin: 28px 0 0; }
    .tile { background: var(--panel); border: 1px solid var(--line); border-radius: 16px; padding: 18px 20px; }
    .tile .label { color: rgba(245,247,248,0.58); font-size: 12px; font-weight: 600; letter-spacing: 0.12em; text-transform: uppercase; }
    .tile .value { font-family: "Sora", "Inter", sans-serif; font-weight: 700; font-size: 30px; line-height: 1.2; margin: 8px 0 4px; }
    .tile .caption { color: rgba(245,247,248,0.72); font-size: 14px; }
    .callout { margin: 28px 0 0; padding: 20px 22px; border-radius: 18px;
      background: linear-gradient(120deg, rgba(194,122,66,0.20), rgba(63,109,181,0.10)); border: 1px solid rgba(194,122,66,0.42); }
    .callout .label { color: var(--copper); font-size: 12px; font-weight: 600; letter-spacing: 0.14em; text-transform: uppercase; }
    .callout .head { display: flex; justify-content: space-between; gap: 12px; align-items: baseline; margin: 8px 0 14px; }
    .callout .team { font-family: "Sora", "Inter", sans-serif; font-weight: 700; font-size: clamp(22px, 4vw, 30px); }
    .callout .gap { font-family: "Sora", "Inter", sans-serif; font-weight: 700; font-size: clamp(22px, 4vw, 30px); white-space: nowrap; }
    .callout .gap.warn { color: var(--warning); }
    .compare { display: grid; grid-template-columns: 64px 1fr 56px; align-items: center; gap: 10px; margin: 8px 0; font-size: 14px; }
    .compare .name { color: rgba(245,247,248,0.72); font-weight: 600; }
    .compare .value { text-align: right; font-weight: 600; }
    .compare.wide { grid-template-columns: 104px 1fr 56px; }
    .meter { height: 10px; border-radius: 99px; background: rgba(245,247,248,0.10); overflow: hidden; }
    .meter span { display: block; height: 100%; border-radius: 99px; background: var(--copper); }
    .meter.market span { background: var(--ivory); }
    .callout p { margin: 14px 0 0; color: rgba(245,247,248,0.72); font-size: 14px; }
    h2.section { margin-top: 40px; display: flex; justify-content: space-between; gap: 12px; align-items: baseline; }
    h2.section small { color: rgba(245,247,248,0.58); font-size: 12px; letter-spacing: 0.04em; text-transform: none; font-weight: 400; font-family: "Inter", sans-serif; }
    .legend { display: flex; flex-wrap: wrap; gap: 8px 22px; margin: 0 0 6px; color: rgba(245,247,248,0.72); font-size: 14px; }
    .legend i { display: inline-block; width: 22px; height: 10px; border-radius: 99px; vertical-align: -1px; margin-right: 8px; }
    .legend i.tick { width: 3px; height: 18px; border-radius: 0; vertical-align: -5px; background: var(--ivory); margin-right: 10px; }
    h3.day { font-size: 18px; margin: 26px 0 10px; }
    h3.day small { color: rgba(245,247,248,0.58); font-family: "Inter", sans-serif; font-weight: 400; font-size: 14px; margin-left: 8px; }
    .games { display: grid; grid-template-columns: 1fr; gap: 10px; }
    .game { padding: 14px 16px 12px; border-radius: 14px; border: 1px solid var(--line); background: var(--panel); }
    .game.flag { background: rgba(245,158,11,0.09); border-color: rgba(245,158,11,0.40); }
    .teams { display: flex; justify-content: space-between; gap: 16px; align-items: baseline; font-weight: 600; font-size: 16px; }
    .teams .home { text-align: right; }
    .teams .fade { color: rgba(245,247,248,0.62); }
    .teams time { flex: none; color: rgba(245,247,248,0.5); font-size: 12px; font-weight: 400; }
    .bar { position: relative; display: flex; gap: 3px; height: 14px; margin: 14px 0 12px; }
    .bar .away, .bar .home { border-radius: 99px; min-width: 14px; }
    .bar .away { background: var(--blue); flex: 0 0 calc(var(--away) * 1% - 1.5px); }
    .bar .home { background: var(--copper); flex: 1 1 0; }
    .bar .tick { position: absolute; left: calc(var(--market) * 1%); top: -6px; bottom: -6px; width: 3px; margin-left: -1.5px; background: var(--ivory); border-radius: 2px; }
    .bar .tick.warn { background: var(--warning); }
    .nums { display: flex; justify-content: space-between; align-items: baseline; gap: 10px; font-family: "Sora", "Inter", sans-serif; font-weight: 700; font-size: 20px; }
    .nums .fade { color: rgba(245,247,248,0.62); }
    .nums .mid { font-family: "Inter", sans-serif; font-weight: 400; font-size: 13px; color: rgba(245,247,248,0.72); text-align: center; }
    .nums .mid.warn { color: var(--warning); font-weight: 600; }
    .skipped { margin: 28px 0 0; padding: 16px 20px; border-radius: 14px; border: 1px solid rgba(245,158,11,0.40); background: rgba(245,158,11,0.09); }
    .skipped .label { color: var(--warning); font-size: 12px; font-weight: 600; letter-spacing: 0.14em; text-transform: uppercase; }
    .skipped ul { margin: 8px 0 0; padding-left: 18px; color: rgba(245,247,248,0.80); }
    .figures { display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 14px; }
    .figure .value { font-family: "Sora", "Inter", sans-serif; font-weight: 700; font-size: 32px; line-height: 1.15; }
    .figure .label { font-weight: 600; font-size: 15px; letter-spacing: 0; text-transform: none; color: rgba(245,247,248,0.78); }
    .figure .caption { font-size: 13px; color: rgba(245,247,248,0.58); }
    .chart { margin: 30px 0 0; }
    .chart h3 { font-family: "Inter", sans-serif; font-size: 16px; margin: 0 0 12px; }
    .brier { display: grid; grid-template-columns: 62px 1fr 56px; align-items: center; gap: 10px; margin: 10px 0; font-size: 14px; }
    .brier .track { position: relative; height: 18px; border-radius: 99px; background: rgba(245,247,248,0.10); }
    .brier .fill { display: block; height: 100%; min-width: 18px; border-radius: 99px; }
    .brier .fill.model { background: var(--copper); }
    .brier .fill.market { background: var(--blue); }
    .brier .coin { position: absolute; top: -6px; bottom: -6px; left: calc(var(--coin) * 1%); width: 2px; background: var(--warning); }
    .brier .value { text-align: right; font-family: "Sora", "Inter", sans-serif; font-weight: 700; }
    .axis { display: flex; justify-content: space-between; margin: 4px 0 0 72px; padding-right: 66px; color: rgba(245,247,248,0.58); font-size: 12px; position: relative; }
    .axis .coin-label { position: absolute; left: calc(var(--coin) * 1%); transform: translateX(-50%); color: var(--warning); white-space: nowrap; }
    .ci { position: relative; height: 130px; margin: 6px 8px 0; }
    .ci .zone { position: absolute; top: 24px; height: 66px; border-radius: 10px; }
    .ci .zone.model { left: 0; width: 50%; background: rgba(194,122,66,0.14); }
    .ci .zone.market { left: 50%; width: 50%; background: rgba(63,109,181,0.16); }
    .ci .zone span { position: absolute; top: 8px; font-size: 12px; font-weight: 600; }
    .ci .zone.model span { left: 10px; color: var(--copper); }
    .ci .zone.market span { right: 10px; color: #7fa3de; }
    .ci .zero { position: absolute; top: 18px; height: 78px; left: 50%; width: 2px; margin-left: -1px; background: var(--ivory); }
    .ci .zero-label { position: absolute; top: 0; left: 50%; transform: translateX(-50%); font-size: 12px; color: rgba(245,247,248,0.72); white-space: nowrap; }
    .ci .range { position: absolute; top: 54px; height: 6px; background: var(--ivory); border-radius: 3px; }
    .ci .cap { position: absolute; top: 46px; height: 22px; width: 3px; margin-left: -1.5px; background: var(--ivory); border-radius: 2px; }
    .ci .dot { position: absolute; top: 57px; width: 18px; height: 18px; margin: -9px 0 0 -9px; border-radius: 50%; background: var(--ivory); border: 3px solid #14171a; }
    .ci .val { position: absolute; top: 100px; transform: translateX(-50%); font-size: 12px; color: rgba(245,247,248,0.72); white-space: nowrap; }
    .ci .val.mean { color: var(--ivory); font-weight: 600; top: 112px; }
    .verdict { font-weight: 600; font-size: 17px; margin: 8px 0 0; }
    .note { margin: 14px 0 0; color: rgba(245,247,248,0.72); font-size: 15px; }
    .explain { margin: 26px 0 0; display: grid; gap: 8px; color: rgba(245,247,248,0.62); font-size: 14px; }
    .explain p { margin: 0; }
    .fineprint { margin: 28px 0 0; color: rgba(245,247,248,0.5); font-size: 12px; }
    .fineprint p { margin: 2px 0; }
    .footer { flex-wrap: wrap; gap: 6px 16px; }
    .chips { display: flex; flex-wrap: wrap; gap: 6px; margin: 10px 0 0; }
    .chip { padding: 2px 10px; border-radius: 99px; border: 1px solid var(--line); color: rgba(245,247,248,0.72); font-size: 12px; font-weight: 600; }
    .chip.warn { color: var(--warning); border-color: rgba(245,158,11,0.45); }
    .record { margin: 10px 0 0; color: rgba(245,247,248,0.72); font-size: 13px; }
    .scroll { overflow-x: auto; }
    table.bands { width: 100%; border-collapse: collapse; font-size: 14px; margin: 8px 0 0; }
    table.bands caption { text-align: left; font-weight: 600; font-size: 16px; padding: 14px 0 6px; }
    table.bands th, table.bands td { padding: 8px 10px; text-align: right; border-bottom: 1px solid var(--line); }
    table.bands td { white-space: nowrap; }
    table.bands td[colspan] { white-space: normal; }
    table.bands th:first-child, table.bands td:first-child { text-align: left; }
    table.bands th { color: rgba(245,247,248,0.58); font-size: 12px; font-weight: 600; letter-spacing: 0.06em; text-transform: uppercase; }
    table.bands tr.thin td { color: rgba(245,247,248,0.5); }
    table.bands small { display: block; color: var(--copper); font-size: 11px; font-weight: 600; }
    .note + .figures { margin-top: 14px; }
    .tiers { margin: 22px 0 0; padding: 18px 20px 16px; border-radius: 16px; border: 1px solid var(--line); background: var(--panel); }
    .tiers figcaption { font-family: "Sora", "Inter", sans-serif; font-weight: 700; font-size: clamp(18px, 3.4vw, 22px); line-height: 1.25; }
    .tiers .tnote { margin: 6px 0 0; color: rgba(245,247,248,0.62); font-size: 13px; }
    .tcols { display: grid; grid-template-columns: repeat(6, minmax(0, 1fr)); gap: 8px; margin: 14px 0 0; }
    .tcol { display: flex; flex-direction: column; align-items: center; text-align: center; min-width: 0; }
    .ttrack { display: flex; flex-direction: column; justify-content: flex-end; align-items: center; width: 100%; height: 150px; border-bottom: 2px solid rgba(245,247,248,0.45); }
    .tval { font-weight: 600; font-size: 15px; line-height: 28px; height: 28px; white-space: nowrap; }
    .tbar { display: block; width: min(56px, 72%); height: calc((100% - 28px) * var(--h)); min-height: 6px; border-radius: 8px 8px 0 0; background: var(--copper); }
    .tgap { margin-top: 6px; font-weight: 600; font-size: 15px; }
    .tn { color: rgba(245,247,248,0.62); font-size: 13px; }
    .versus { display: grid; grid-template-columns: repeat(auto-fit, minmax(200px, 1fr)); gap: 14px; margin: 14px 0 0; }
    @media (min-width: 880px) {
      .games { grid-template-columns: 1fr 1fr; gap: 12px; }
      .wrap { padding: 30px 28px 64px; }
    }
    @media (max-width: 520px) {
      .opt { display: none; }
      table.bands { font-size: 13px; }
      table.bands th, table.bands td { padding: 7px 6px; }
      .tile { padding: 14px 16px; }
      .tile .value { font-size: 26px; margin: 6px 0 2px; }
      .tiles { gap: 10px; }
      .figures { gap: 8px; }
      .figure { padding: 12px 12px; }
      .figure .value { font-size: 21px; }
      .figure .label { font-size: 12px; line-height: 1.3; margin-top: 2px; }
      .figure .caption { font-size: 11px; line-height: 1.3; margin-top: 2px; }
      .teams { font-size: 15px; }
      .nums { font-size: 18px; }
    }
"""


@lru_cache(maxsize=1)
def _font_face_css() -> str:
    faces = []
    for family, weight, name in (("Sora", 700, DISPLAY), ("Inter", 400, BODY), ("Inter", 600, STRONG)):
        data = base64.b64encode((ASSETS / name).read_bytes()).decode("ascii")
        faces.append(
            f'@font-face {{ font-family: "{family}"; font-weight: {weight}; font-style: normal; font-display: swap; '
            f'src: url(data:font/ttf;base64,{data}) format("truetype"); }}'
        )
    return "\n".join(faces)


def _esc(text: str) -> str:
    return html.escape(text, quote=True)


def _isotype() -> str:
    return ISOTYPE_SVG.replace(' xmlns="http://www.w3.org/2000/svg"', "")


def _tile(label: str, value: str, caption: str) -> str:
    return (
        f'<div class="tile"><div class="label">{_esc(label)}</div><div class="value">{_esc(value)}</div>'
        f'<div class="caption">{_esc(caption)}</div></div>'
    )


def _tiles(view: DigestView) -> str:
    tiles = []
    if view.games:
        top = view.strongest[0]
        abbr = top.home_abbreviation if top.p_home >= 0.5 else top.away_abbreviation
        tiles.append(_tile("The model likes", f"{abbr} {pct_whole(top.favorite_probability)}", f"over {top.underdog}"))
        gap = view.biggest_gap
        if gap is None:
            tiles.append(_tile("Versus the market", "No line", view.coverage_sentence))
        else:
            kind = "biggest disagreement" if gap.disagrees else "largest gap"
            tiles.append(
                _tile("Versus the market", f"{abs(gap.gap_points or 0.0):.1f} pts", f"{kind}: {gap.home_abbreviation}, {len(view.lined)} of {len(view.games)} games have a line")
            )
    else:
        tiles.append(_tile("The model likes", "No games", "nothing scheduled in the window"))
        tiles.append(_tile("Versus the market", "No line", "no games to compare"))
    board = view.scoreboard
    if board is None or board.n == 0:
        tiles.append(_tile("Track record", "No data", "no finished games graded yet"))
    elif board.interval is None:
        tiles.append(_tile("Track record", "Too early", f"{board.n} games graded, {board.n_market} with a line"))
    else:
        word = {"served better": "Ahead", "market better": "Behind"}.get(board.interval.verdict, "Level")
        tiles.append(_tile("Track record", word, f"Brier {board.served_brier_market:.4f} vs market {board.market_brier:.4f}"))
    return f'<div class="tiles">{"".join(tiles)}</div>'


def _callout(view: DigestView) -> str:
    if not view.games:
        return ""
    game = view.biggest_gap
    if game is None:
        return (
            '<section class="callout"><div class="label">No market lines yet</div>'
            "<p>Every forecast below comes from the rating model alone. When a betting line appears, "
            "the model blends it in and this panel compares the two.</p></section>"
        )
    label = "Where the model disagrees most" if game.disagrees else "Biggest gap with the market"
    verdict = (
        f"A gap of {DISAGREEMENT_POINTS:.0f} points or more: this is where the model and the market part ways."
        if game.disagrees
        else f"Inside the {DISAGREEMENT_POINTS:.0f} point band, so the model and the market see this game the same way."
    )
    gap_class = "gap warn" if game.disagrees else "gap"
    return (
        f'<section class="callout"><div class="label">{label}</div>'
        f'<div class="head"><span class="team">{_esc(game.home)}</span>'
        f'<span class="{gap_class}">{abs(game.gap_points or 0.0):.1f} pts</span></div>'
        f'<div class="compare"><span class="name">Model</span><span class="meter"><span style="width:{100 * game.p_home:.1f}%"></span></span>'
        f'<span class="value">{pct(game.p_home)}</span></div>'
        f'<div class="compare"><span class="name">Market</span><span class="meter market"><span style="width:{100 * (game.p_market or 0):.1f}%"></span></span>'
        f'<span class="value">{pct(game.p_market or 0.0)}</span></div>'
        f"<p>{_esc(game.gap_sentence)} {_esc(verdict)}</p></section>"
    )


def _chips(reading: GameReading | None) -> str:
    if reading is None:
        return ""
    chips = []
    if reading.coin_flip:
        chips.append('<span class="chip warn">coin flip: no edge</span>')
    if reading.no_line:
        chips.append('<span class="chip">no line: model alone</span>')
    if reading.disagrees:
        chips.append(f'<span class="chip warn">{MODEL_ALONE.capitalize()} differs from the market</span>')
    shown = f'<div class="chips">{"".join(chips)}</div>' if chips else ""
    tier = f'<p class="record">{_esc(reading.tier_sentence)}</p>' if reading.tier is not None else ""
    return f'{shown}<p class="record">{_esc(reading.trust_sentence)}.</p>{tier}'


def _game(game: GameView, reading: GameReading | None = None) -> str:
    away_fav = game.p_home < 0.5
    away_fade = "" if away_fav else ' class="fade"'
    home_fade = ' class="fade"' if away_fav else ""
    home_class = "home fade" if away_fav else "home"
    away_pct, home_pct = 100 * (1 - game.p_home), 100 * game.p_home
    tick = ""
    mid = ""
    gap = reading.market_gap if reading is not None else game.gap_points
    disagrees = reading.disagrees if reading is not None else game.disagrees
    if game.p_market is not None:
        warn = " warn" if disagrees else ""
        tick = f'<span class="tick{warn}" style="--market:{100 * (1 - game.p_market):.2f}"></span>'
        who = "model" if reading is None else MODEL_ALONE
        mid = f'<span class="mid{warn}">market {pct(game.p_market)} &middot; {who} {(gap or 0.0):+.1f} pts</span>'
    label = f"{game.away} {away_pct:.0f}%, {game.home} {home_pct:.0f}%"
    if game.p_market is not None:
        label += f", market has {game.home} at {pct(game.p_market)}"
    flag = " flag" if disagrees else ""
    return (
        f'<article class="game{flag}">'
        f'<div class="teams"><span{away_fade}>{_esc(game.away)}</span><time>{_esc(game.clock)}</time>'
        f'<span class="{home_class}">{_esc(game.home)}</span></div>'
        f'<div class="bar" role="img" aria-label="{_esc(label)}" style="--away:{away_pct:.2f}">'
        f'<span class="away"></span><span class="home"></span>{tick}</div>'
        f'<div class="nums"><span{away_fade}>{away_pct:.0f}%</span>{mid}'
        f"<span{home_fade}>{home_pct:.0f}%</span></div>{_chips(reading)}</article>"
    )


def _slate(view: DigestView, context: DecisionContext | None = None) -> str:
    if not view.games:
        return ""
    parts = [
        f'<h2 class="section">The slate <small>{len(view.games)} games, times in UTC</small></h2>',
        '<div class="legend"><span><i style="background:var(--blue)"></i>Away team wins</span>'
        '<span><i style="background:var(--copper)"></i>Home team wins</span>'
        '<span><i class="tick"></i>Market\'s view (no tick: no line yet)</span></div>',
    ]
    for day, games in view.by_day:
        parts.append(f'<h3 class="day">{_esc(short_date(day))}<small>{len(games)} games</small></h3>')
        cards = "".join(_game(g, context.reading(g.game_id) if context else None) for g in games)
        parts.append(f'<div class="games">{cards}</div>')
    return "".join(parts)


def _skipped(view: DigestView) -> str:
    if not view.skipped:
        return ""
    items = "".join(f"<li>{_esc(s.label)}: {_esc(s.reason)}</li>" for s in view.skipped)
    return f'<section class="skipped"><div class="label">Not predicted</div><ul>{items}</ul></section>'


def _figure(value: str, label: str, caption: str) -> str:
    return (
        f'<div class="tile figure"><div class="value">{_esc(value)}</div><div class="label">{_esc(label)}</div>'
        f'<div class="caption">{_esc(caption)}</div></div>'
    )


def _brier_chart(view: DigestView) -> str:
    board = view.scoreboard
    assert board is not None
    rows = "".join(
        f'<div class="brier"><span>{name}</span><span class="track"><span class="fill {kind}" style="width:{100 * value / BRIER_AXIS_MAX:.2f}%"></span>'
        f'<span class="coin" style="--coin:{100 * COIN_FLIP_BRIER / BRIER_AXIS_MAX:.2f}"></span></span>'
        f'<span class="value">{value:.4f}</span></div>'
        for name, kind, value in (("Model", "model", board.served_brier_market), ("Market", "market", board.market_brier))
    )
    return (
        '<div class="chart"><h3>Brier score on the games with a line (lower is better)</h3>'
        f"{rows}"
        f'<div class="axis" style="--coin:{100 * COIN_FLIP_BRIER / BRIER_AXIS_MAX:.2f}"><span>0 is perfect</span>'
        '<span class="coin-label">coin flip 0.25</span></div></div>'
    )


def _interval_chart(view: DigestView) -> str:
    board = view.scoreboard
    assert board is not None
    iv = board.interval
    if iv is None:
        return (
            '<div class="chart"><h3>Model minus market, with the 95% range</h3>'
            f'<p class="note">The range appears once {MIN_GAMES_FOR_INTERVAL} games with a line are graded; {board.n_market} so far.</p></div>'
        )
    span = max(abs(iv.low), abs(iv.high), abs(iv.mean)) * 1.7

    def at(value: float) -> float:
        return 50 + 50 * value / span

    left, right, mean = at(iv.low), at(iv.high), at(iv.mean)
    summary = f"Model minus market {iv.mean:+.4f}, 95% range {iv.low:+.4f} to {iv.high:+.4f}"
    return (
        '<div class="chart"><h3>Model minus market, with the 95% range</h3>'
        f'<div class="ci" role="img" aria-label="{_esc(summary)}">'
        '<span class="zone model"><span>model better</span></span><span class="zone market"><span>market better</span></span>'
        '<span class="zero-label">0 = level</span><span class="zero"></span>'
        f'<span class="range" style="left:{left:.2f}%;width:{right - left:.2f}%"></span>'
        f'<span class="cap" style="left:{left:.2f}%"></span><span class="cap" style="left:{right:.2f}%"></span>'
        f'<span class="dot" style="left:{mean:.2f}%"></span>'
        f'<span class="val" style="left:{left:.2f}%">{iv.low:+.4f}</span>'
        f'<span class="val" style="left:{right:.2f}%">{iv.high:+.4f}</span>'
        f'<span class="val mean" style="left:{mean:.2f}%">{iv.mean:+.4f}</span></div>'
        f'<p class="verdict">{_esc(iv.sentence)}</p></div>'
    )


def _scoreboard(view: DigestView) -> str:
    board = view.scoreboard
    if board is None:
        return ""
    head = f'<h2 class="section">The scoreboard <small>{board.n} finished games</small></h2>'
    if board.n == 0:
        return head + '<p class="note">No finished games are graded yet. This block fills in as results arrive.</p>'
    figures = [_figure(pct(board.served_accuracy), "picked the winner", f"{board.n} games")]
    if board.n_market:
        figures.append(_figure(f"{board.served_brier_market:.4f}", "model Brier score", f"{board.n_market} games with a line"))
        figures.append(_figure(f"{board.market_brier:.4f}", "market Brier score", "same games"))
    else:
        figures.append(_figure(f"{board.served_brier:.4f}", "model Brier score", f"{board.n} games"))
        figures.append(_figure("n/a", "market Brier score", "no graded game had a line"))
    body = [head, f'<div class="figures">{"".join(figures)}</div>']
    if board.n_market:
        body += [_brier_chart(view), _interval_chart(view)]
    if board.upgrade is not None:
        up = board.upgrade
        body.append(
            f'<p class="note">{up.n} games were first predicted without a line. Brier {up.elo_brier:.4f} before, '
            f"{up.blend_brier:.4f} after the line arrived.</p>"
        )
    explain = "".join(f"<p>{_esc(t)}</p>" for t in (BRIER_EXPLAINER, ACCURACY_EXPLAINER, MARKET_EXPLAINER))
    body.append(f'<div class="explain">{explain}</div>')
    return "".join(body)


def _fineprint(view: DigestView) -> str:
    lines = [view.data_note, f"{view.unresolved} earlier predictions are still waiting for a result.", *view.notes, view.attribution]
    return '<div class="fineprint">' + "".join(f"<p>{_esc(t)}</p>" for t in lines if t) + "</div>"


def _decision_tiles(context: DecisionContext) -> str:
    games = context.per_game
    if games:
        top = context.strongest[0]
        lean = _tile("What to lean on", top.call, top.short_record)
        flagged = context.disagreements
        if flagged:
            differ = _tile("Where they differ", f"{len(flagged)} of {len(games)} games", f"widest: {flagged[0].home}, {abs(flagged[0].market_gap or 0.0):.1f} pts")
        else:
            differ = _tile("Where they differ", "No wide gap", f"the {MODEL_ALONE} is within {HEADLINE_GAP_POINTS} points of the market on every lined game")
        flips, unlined = len(context.coin_flips), len(context.no_line)
        ignore = _tile("What to ignore", f"{flips} coin flip{'s' if flips != 1 else ''}", f"{unlined} of {len(games)} games have no line")
    else:
        lean = _tile("What to lean on", "No games", "nothing scheduled in the window")
        differ = _tile("Where they differ", "No games", "nothing to compare today")
        ignore = _tile("What to ignore", "No games", "nothing to set aside today")
    return f'<div class="tiles">{lean}{differ}{ignore}</div>'


def _band_rows(bands: tuple[ConfidenceBand, ...], today_band: dict[tuple[str, float], int]) -> str:
    rows = []
    for band in bands:
        today = today_band.get((band.model_id, band.low), 0)
        mark = f"<small>{today} today</small>" if today else ""
        if band.enough:
            cells = (
                f"<td>{band.n:,}</td><td>{pct(band.hit_rate)}</td>"
                f"<td>{100 * band.ci_low:.1f} to {100 * band.ci_high:.1f}%</td>"
            )
            cls = ""
        else:
            cells = f'<td>{band.n:,}</td><td colspan="2">too few games to say</td>'
            cls = ' class="thin"'
        rows.append(f"<tr{cls}><td>{round(100 * band.low)} to {round(100 * band.high)}%{mark}</td>{cells}</tr>")
    return "".join(rows)


def _band_tables(context: DecisionContext) -> str:
    today_band: dict[tuple[str, float], int] = {}
    for reading in context.per_game:
        key = (SERVED_MODEL_IDS[reading.served_model], reading.band.low)
        today_band[key] = today_band.get(key, 0) + 1
    captions = {
        "p_blend": "Calls made with a betting line (the blend of the model and the line)",
        "p_elo_platt": "Calls made without a line (the rating model alone)",
    }
    tables = "".join(
        f'<div class="scroll"><table class="bands"><caption>{_esc(captions[model_id])}</caption>'
        "<thead><tr><th>Model gave a side</th><th>Games</th><th>Won</th><th>95% range</th></tr></thead>"
        f"<tbody>{_band_rows(context.bands_for(model_id), today_band)}</tbody></table></div>"
        for model_id in ("p_blend", "p_elo_platt")
    )
    return (
        '<h2 class="section">How far to trust a call <small>earlier games, walk-forward</small></h2>'
        f'<p class="note">{_esc(RECORD_EXPLAINER)} A band with fewer than 50 games is not read.</p>{tables}'
    )


def _tier_bars(tiers: tuple[DisagreementTier, ...]) -> str:
    ceiling = max([TIER_AXIS_CEILING, *(t.market_closer_share for t in tiers if t.enough)])
    columns = []
    for tier in tiers:
        if tier.enough:
            height = max(0.0, (tier.market_closer_share - TIER_AXIS_FLOOR) / (ceiling - TIER_AXIS_FLOOR))
            value, bar = pct(tier.market_closer_share, 0), f'<span class="tbar" style="--h:{height:.4f}"></span>'
        else:
            value, bar = "too few", ""
        columns.append(
            f'<div class="tcol"><span class="ttrack"><span class="tval">{value}</span>{bar}</span>'
            f'<span class="tgap">{tier.gap_points}+</span><span class="tn">{tier.n:,}</span></div>'
        )
    return (
        f'<figure class="tiers"><figcaption>{_esc(TIER_TITLE)}</figcaption>'
        f'<div class="tcols">{"".join(columns)}</div>'
        f'<p class="tnote">{_esc(f"Gap between the {MODEL_ALONE} and the market, in points; games under each bar; bars start at 50%, an even split.")}</p></figure>'
    )


def _tier_table(tiers: tuple[DisagreementTier, ...], today: dict[int, int]) -> str:
    rows = []
    for tier in tiers:
        mark = f"<small>{today[tier.gap_points]} today</small>" if today.get(tier.gap_points) else ""
        if tier.enough:
            cells = (
                f'<td>{tier.n:,}</td><td class="opt">{pct(tier.share_of_lined, 1)}</td><td>{pct(tier.market_closer_share, 1)}</td>'
                f"<td>{tier.brier_market:.4f}</td><td>{tier.brier_model:.4f}</td>"
            )
            cls = ""
        else:
            cells = f'<td>{tier.n:,}</td><td colspan="4">too few games to say</td>'
            cls = ' class="thin"'
        rows.append(f"<tr{cls}><td>{tier.gap_points} points{mark}</td>{cells}</tr>")
    return (
        f'<div class="scroll"><table class="bands"><caption>Gap tiers: {MODEL_ALONE} against the market, earlier lined games</caption>'
        '<thead><tr><th>Gap at least</th><th>Games</th><th class="opt">Share of lined</th><th>Market closer</th>'
        f"<th>Brier market</th><th>Brier {MODEL_ALONE}</th></tr></thead><tbody>{''.join(rows)}</tbody></table></div>"
    )


def _disagreement_section(context: DecisionContext) -> str:
    today = "".join(
        f'<section class="callout"><div class="label">{_esc(r.away)} at {_esc(r.home)}</div>'
        f'<div class="head"><span class="team">{_esc(r.home)}</span><span class="gap warn">{abs(r.market_gap or 0.0):.1f} pts</span></div>'
        f'<div class="compare wide"><span class="name">{MODEL_ALONE.capitalize()}</span><span class="meter"><span style="width:{100 * r.p_home_elo:.1f}%"></span></span>'
        f'<span class="value">{pct(r.p_home_elo)}</span></div>'
        f'<div class="compare wide"><span class="name">Market</span><span class="meter market"><span style="width:{100 * (r.p_home_market or 0):.1f}%"></span></span>'
        f'<span class="value">{pct(r.p_home_market or 0.0)}</span></div>'
        f"<p>{_esc(r.tier_sentence or '')}</p></section>"
        for r in context.disagreements
    )
    note = context.agreement_sentence or ""
    today_tiers: dict[int, int] = {}
    for r in context.disagreements:
        today_tiers[r.tier.gap_points] = today_tiers.get(r.tier.gap_points, 0) + 1
    return (
        f'<h2 class="section">Where the {MODEL_ALONE} and the market differ '
        f"<small>flagged at {HEADLINE_GAP_POINTS} points or more</small></h2>"
        f'{today}{f"<p class=\"note\">{_esc(note)}</p>" if note else ""}'
        f"{_tier_bars(context.disagreement)}{_tier_table(context.disagreement, today_tiers)}"
        '<p class="note">Brier score: lower is better. A game counts in every tier up to its own gap.</p>'
    )


def _ignore_section(context: DecisionContext) -> str:
    sentences = (context.coin_flip_sentence, context.no_line_sentence, context.no_line_cost.sentence)
    items = "".join(f"<li>{_esc(t)}</li>" for t in sentences if t)
    return f'<h2 class="section">What to set aside</h2><ul class="note">{items}</ul>'


def render_nba_report_html(digest: DigestInput, context: DecisionContext | None = None) -> str:
    view = build_view(digest)
    title = f"ALTTEZ NBA {view.today.isoformat()}"
    headline, sub = (view.headline, view.subhead) if context is None else (f"{context.headline}.", view.coverage_sentence)
    if context is None:
        top = f"{_tiles(view)}{_callout(view)}{_skipped(view)}{_slate(view)}"
    else:
        top = (
            f"{_decision_tiles(context)}{_skipped(view)}{_band_tables(context)}{_disagreement_section(context)}"
            f"{_ignore_section(context)}{_slate(view, context)}"
        )
    research = f'<p class="note">{_esc(RESEARCH_NOTE)}</p>' if context is not None else ""
    return (
        '<!doctype html><html lang="en"><head><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width, initial-scale=1">'
        f"<title>{_esc(title)}</title>"
        f"<style>{_font_face_css()}{brand_css()}{REPORT_CSS}</style></head><body><div class=\"wrap\">"
        f'<div class="topbar">{_isotype()}<span class="brand">ALT<b>TEZ</b></span><span class="subtitle">NBA daily</span></div>'
        f'<header class="hero"><p class="kicker">{_esc(long_date(view.today))}</p>'
        f'<h1>{_esc(headline)}</h1><p class="sub">{_esc(sub)}</p></header>'
        f"{top}{_scoreboard(view)}{research}{_fineprint(view)}"
        f'<div class="footer"><span class="tag">{_esc(TAGLINE)}</span><span>{_esc(SITE)}</span></div>'
        "</div></body></html>"
    )


def nba_report_filename(digest: DigestInput) -> str:
    return f"alttez-nba-{digest.today.isoformat()}.html"


def _decision_message(view: DigestView, context: DecisionContext, filename: str) -> str:
    parts = [f"<b>ALTTEZ NBA</b>  {esc(short_date(view.today))}", f"<b>{esc(context.headline)}.</b>"]
    if context.per_game:
        flips = len(context.coin_flips)
        parts.append(esc(f"{flips} of {len(context.per_game)} games are close to a coin flip; the model has no edge there."))
    parts.append(f"Open the attached file {filename} for every game, the evidence behind each call and the scoreboard.")
    message = "\n\n".join(parts)
    if len(message) > MESSAGE_LIMIT:
        message = "\n\n".join([parts[0], parts[1], parts[-1]])
    return message


def build_nba_report_message(digest: DigestInput, context: DecisionContext | None = None) -> str:
    """Telegram message (HTML parse mode) that goes with the report file, at most 600 characters."""
    view = build_view(digest)
    if context is not None:
        return _decision_message(view, context, nba_report_filename(digest))
    parts = [f"<b>ALTTEZ NBA</b>  {esc(short_date(view.today))}", f"<b>{esc(view.headline)}.</b>"]
    if view.games:
        top = view.strongest[0]
        parts.append(f"Top call: {esc(top.favorite)} {pct_whole(top.favorite_probability)} over {esc(top.underdog)}.")
    board = view.scoreboard
    if board is not None and board.n_market and board.interval is not None:
        word = {"served better": "ahead of", "market better": "behind"}.get(board.interval.verdict, "level with")
        parts.append(f"Track record: {word} the market (Brier {board.served_brier_market:.4f} vs {board.market_brier:.4f}).")
    parts.append(f"Open the attached file {nba_report_filename(digest)} for every game, the bars and the scoreboard.")
    message = "\n\n".join(parts)
    if len(message) > MESSAGE_LIMIT:
        message = "\n\n".join([parts[0], parts[1], parts[-1]])
    return message
