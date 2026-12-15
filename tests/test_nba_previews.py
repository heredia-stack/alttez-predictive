import io
import re
import unittest
from datetime import UTC, datetime
from html.parser import HTMLParser
from pathlib import Path
from unittest import mock

from PIL import Image

from alttez.nba import predict
from alttez.nba.store import ServedModel
from alttez.reports import nba_card, nba_preview_states, nba_report, nba_telegram
from alttez.reports.nba_decision_context import build_decision_context
from alttez.reports.nba_preview_states import STATES
from alttez.reports.telegram_delivery import TELEGRAM_MESSAGE_LIMIT
from alttez.snapshot import read_snapshot
from tests.test_nba_decision_context import filler
from tests.test_nba_decision_context import snapshot as small_snapshot
from tests.test_nba_store import make_row

TELEGRAM_TAGS = {"b", "i", "u", "s", "code", "pre", "a", "blockquote"}
VOID_TAGS = {"meta", "link", "br", "hr", "img", "input"}
CREATED = datetime(2026, 12, 14, 18, 0, tzinfo=UTC)
SNAPSHOT = read_snapshot(Path(__file__).resolve().parents[1] / "data" / "snapshot")
DASH_OR_EMOJI = "[\u2014\u2013\U0001F000-\U0001FFFF\u2600-\u27BF]"


class _Balance(HTMLParser):
    def __init__(self, allowed=None):
        super().__init__()
        self.allowed = allowed
        self.stack = []
        self.errors = []
        self.tags = set()

    def handle_starttag(self, tag, attrs):
        self.tags.add(tag)
        if self.allowed is not None and tag not in self.allowed:
            self.errors.append(f"tag not allowed: {tag}")
        if tag not in VOID_TAGS:
            self.stack.append(tag)

    def handle_endtag(self, tag):
        if tag in VOID_TAGS:
            return
        if not self.stack or self.stack.pop() != tag:
            self.errors.append(f"unbalanced </{tag}>")


def check_markup(testcase, text, allowed=None):
    parser = _Balance(allowed)
    parser.feed(text)
    parser.close()
    testcase.assertEqual(parser.errors, [])
    testcase.assertEqual(parser.stack, [])
    return parser


def planned(game_id, spec):
    away, home, day, p_home, margin, market = spec
    month_day = datetime(2026, int(day[:2]), int(day[3:5]), int(day[6:8]), 30, tzinfo=UTC)
    row = make_row(
        game_id,
        p_served=p_home / 100,
        market=market[0] / 100 if market else None,
        market_spread=0.0 - market[1] if market else None,
        expected_margin=margin,
        tipoff_utc=month_day,
        created_at=CREATED,
        served_model=ServedModel.BLEND if market else ServedModel.ELO_PLATT,
    )
    return predict.PlannedPrediction(row, home, away)


def digest_with(specs, **overrides):
    base = STATES["today"]()
    run = predict.PredictionRun(
        predictions=tuple(planned(5000 + i, spec) for i, spec in enumerate(specs)),
        skipped=overrides.pop("skipped", ()),
        newest_completed=base.run.newest_completed,
        train_seasons=base.run.train_seasons,
        n_lined_train=base.run.n_lined_train,
    )
    return type(base)(
        today=base.today, run=run, graded_this_run=0, unresolved=0, summary=overrides.pop("summary", base.summary),
        notes=overrides.pop("notes", ()),
    )


def many_games(count, days=3):
    teams = list(nba_preview_states.ESPN_TEAM_IDS)
    return [
        (teams[i % 30], teams[(i + 7) % 30], f"12-{15 + i % days} {i % 6:02d}:30", 40.0 + i % 40, 1.0, None)
        for i in range(count)
    ]


class TelegramMessageTests(unittest.TestCase):
    def test_every_state_fits_the_limit_uses_allowed_tags_and_stays_balanced(self):
        for name, build in STATES.items():
            messages = nba_telegram.build_nba_telegram_messages(build())
            self.assertTrue(messages, name)
            for message in messages:
                self.assertLessEqual(len(message), TELEGRAM_MESSAGE_LIMIT, name)
                check_markup(self, message, TELEGRAM_TAGS)
                self.assertFalse(re.search("[\u2014\u2013\U0001F000-\U0001FFFF\u2600-\u27BF]", message), name)

    def test_a_long_slate_splits_between_games_and_loses_none(self):
        messages = nba_telegram.build_nba_telegram_messages(digest_with(many_games(120)))
        self.assertGreater(len(messages), 1)
        for message in messages:
            self.assertLessEqual(len(message), TELEGRAM_MESSAGE_LIMIT)
            check_markup(self, message, TELEGRAM_TAGS)
        self.assertEqual(sum(m.count("<code>") for m in messages), 120)
        self.assertTrue(messages[1].startswith("<b>ALTTEZ NBA</b>  part 2 of"))

    def test_one_day_longer_than_a_message_repeats_its_heading(self):
        messages = nba_telegram.build_nba_telegram_messages(digest_with(many_games(150, days=1)))
        self.assertGreater(len(messages), 1)
        self.assertEqual(sum(m.count("<code>") for m in messages), 150)
        self.assertIn("<b>Tue 15 Dec (continued)</b>", messages[-1])
        for message in messages:
            self.assertLessEqual(len(message), TELEGRAM_MESSAGE_LIMIT)
            check_markup(self, message, TELEGRAM_TAGS)

    def test_team_names_are_escaped_so_markup_cannot_leak(self):
        specs = [("A&B", "<i>X", "12-15 02:00", 60.0, 1.0, (55.0, -1.0))]
        messages = nba_telegram.build_nba_telegram_messages(digest_with(specs, skipped=(predict.SkippedGame(1, "Q<Z @ R&S", "bad <reason>"),)))
        text = "\n".join(messages)
        self.assertIn("A&amp;B", text)
        self.assertIn("&lt;i&gt;X", text)
        self.assertIn("bad &lt;reason&gt;", text)
        self.assertNotIn("<i>X", text)
        for message in messages:
            check_markup(self, message, TELEGRAM_TAGS)

    def test_empty_day_says_so_and_keeps_the_scoreboard(self):
        (message,) = nba_telegram.build_nba_telegram_messages(STATES["empty"]())
        self.assertIn("No NBA games to predict today", message)
        self.assertIn("Track record", message)
        self.assertNotIn("What the model likes", message)
        self.assertNotIn("All games", message)

    def test_game_without_a_line_is_listed_but_not_compared(self):
        (message,) = nba_telegram.build_nba_telegram_messages(STATES["edge"]())
        self.assertIn("4 of 5 games have a betting line", message)
        self.assertIn("<b>Miami Heat</b> at Orlando Magic", message)
        market_section = message.split("<b>Against the market</b>")[1].split("<b>Track record</b>")[0]
        self.assertNotIn("Orlando Magic", market_section)

    def test_skipped_game_is_reported_with_its_reason(self):
        (message,) = nba_telegram.build_nba_telegram_messages(STATES["edge"]())
        self.assertIn("<b>Not predicted</b>\nToronto Raptors at Washington Wizards: no rating for team id(s) [99]", message)

    def test_disagreement_is_named_in_the_headline(self):
        (message,) = nba_telegram.build_nba_telegram_messages(STATES["edge"]())
        self.assertIn("The model disagrees with the market on 1 of 4 games that have a line", message)
        self.assertIn("5.8 points below the market", message)

    def test_a_day_with_no_lines_has_nothing_to_compare(self):
        messages = nba_telegram.build_nba_telegram_messages(digest_with([("BOS", "NY", "12-15 02:00", 60.0, 1.0, None)]))
        self.assertIn("none with a betting line yet", messages[0])
        self.assertIn("No game has a betting line yet", messages[0])


class CardTests(unittest.TestCase):
    def test_png_is_1080_wide_and_within_the_height_limit_for_every_state(self):
        for name, build in STATES.items():
            image = Image.open(io.BytesIO(nba_card.render_nba_card(build())))
            self.assertEqual(image.format, "PNG", name)
            self.assertEqual(image.width, 1080, name)
            self.assertLessEqual(image.height, 4000, name)
        today = Image.open(io.BytesIO(nba_card.render_nba_card(STATES["today"]())))
        empty = Image.open(io.BytesIO(nba_card.render_nba_card(STATES["empty"]())))
        self.assertGreater(today.height, empty.height)

    def test_a_crowded_slate_still_fits_the_height_limit(self):
        image = Image.open(io.BytesIO(nba_card.render_nba_card(digest_with(many_games(60)))))
        self.assertEqual(image.width, 1080)
        self.assertLessEqual(image.height, 4000)

    def test_caption_fits_the_photo_limit_and_is_balanced(self):
        for name, build in STATES.items():
            caption = nba_card.nba_card_caption(build())
            self.assertLessEqual(len(caption), 1024, name)
            check_markup(self, caption, TELEGRAM_TAGS)
        crowded = nba_card.nba_card_caption(digest_with(many_games(60)))
        self.assertLessEqual(len(crowded), 1024)


class ReportTests(unittest.TestCase):
    def test_report_is_self_contained_valid_and_responsive(self):
        for name, build in STATES.items():
            report = nba_report.render_nba_report_html(build())
            check_markup(self, report)
            self.assertNotIn("http", report, name)
            self.assertNotRegex(report, r"""(src|href)\s*=\s*["']?(?!data:|#)""", name)
            self.assertIn('name="viewport"', report)
            self.assertIn("@media", report)
            self.assertIn("<h1>", report)

    def test_report_carries_the_same_numbers_as_the_digest(self):
        report = nba_report.render_nba_report_html(STATES["today"]())
        for expected in ("0.2331", "0.2335", "-0.0009", "+0.0001", "63.5%", "114 games were first predicted without a line"):
            self.assertIn(expected, report)

    def test_report_escapes_names_and_lists_the_skipped_game(self):
        specs = [("A&B", "<i>X", "12-15 02:00", 60.0, 1.0, None)]
        report = nba_report.render_nba_report_html(digest_with(specs))
        self.assertIn("A&amp;B", report)
        self.assertNotIn("<i>X", report)
        edge = nba_report.render_nba_report_html(STATES["edge"]())
        self.assertIn("Toronto Raptors at Washington Wizards: no rating for team id(s) [99]", edge)
        self.assertEqual(edge.count('class="game flag"'), 1)
        self.assertEqual(len(re.findall(r'class="game( flag)?"', edge)), 5)

    def test_empty_day_report_has_no_slate_but_keeps_the_scoreboard(self):
        report = nba_report.render_nba_report_html(STATES["empty"]())
        self.assertNotIn("The slate", report)
        self.assertIn("The scoreboard", report)

    def test_short_message_names_the_file_and_stays_under_600_characters(self):
        for name, build in STATES.items():
            digest = build()
            message = nba_report.build_nba_report_message(digest)
            self.assertLessEqual(len(message), 600, name)
            self.assertIn(nba_report.nba_report_filename(digest), message)
            check_markup(self, message, TELEGRAM_TAGS)


def with_context(digest):
    return digest, build_decision_context(SNAPSHOT, digest)


class DecisionPreviewTests(unittest.TestCase):
    def test_every_state_message_stays_within_limits_and_names_the_three_decisions(self):
        for name, build in STATES.items():
            digest, context = with_context(build())
            messages = nba_telegram.build_nba_telegram_messages(digest, context)
            for message in messages:
                self.assertLessEqual(len(message), TELEGRAM_MESSAGE_LIMIT, name)
                check_markup(self, message, TELEGRAM_TAGS)
                self.assertFalse(re.search(DASH_OR_EMOJI, message), name)
            text = "\n".join(messages)
            for heading in ("Where the model alone and the market differ", "What to ignore"):
                self.assertIn(heading, text, name)
            self.assertIn(context.headline, text, name)
            self.assertEqual("What to lean on" in text, bool(context.per_game), name)

    def test_today_marks_coin_flips_and_unlined_games_in_the_slate(self):
        digest, context = with_context(STATES["today"]())
        text = "\n".join(nba_telegram.build_nba_telegram_messages(digest, context))
        tags = re.findall(r"<i>\((.*?)\)</i>", text.split("<b>All games</b>")[1])
        self.assertEqual(sum("coin flip" in t for t in tags), 3)
        self.assertEqual(sum("no line" in t for t in tags), 15)
        self.assertIn("3 of 18 games are close to a coin flip", text)

    def test_a_gap_under_ten_points_is_not_flagged_and_the_tier_claim_is_still_made(self):
        digest, context = with_context(STATES["edge"]())
        text = "\n".join(nba_telegram.build_nba_telegram_messages(digest, context))
        self.assertEqual(context.disagreements, ())
        self.assertNotIn("wide gap", text)
        self.assertIn("no call is flagged", text)
        self.assertIn("The wider the gap, the more often the market was right", text)

    def test_the_headline_fires_on_gapday_and_not_on_today(self):
        today = with_context(STATES["today"]())[1]
        gapday = with_context(STATES["gapday"]())[1]
        self.assertEqual(today.disagreements, ())
        self.assertNotIn("model alone", today.headline)
        self.assertEqual(
            gapday.headline,
            "Portland Trail Blazers 60% on the model alone, market 45%. At gaps this wide the market was closer in 65% of 1,561 games",
        )
        self.assertEqual([r.tier.gap_points for r in gapday.disagreements], [12, 10])
        self.assertEqual(len(gapday.per_game), 11)
        self.assertEqual(len(gapday.no_line), 6)

    def test_gapday_flags_both_games_in_every_format_with_their_tier_record(self):
        digest, context = with_context(STATES["gapday"]())
        text = "\n".join(nba_telegram.build_nba_telegram_messages(digest, context))
        self.assertEqual(text.count("wide gap"), 2)
        self.assertIn("In 2,154 earlier games with a gap of 10 points or more, the market was closer 64% of the time.", text)
        report = nba_report.render_nba_report_html(digest, context)
        check_markup(self, report)
        self.assertEqual(report.count('class="game flag"'), 2)
        self.assertEqual(report.count("Model alone differs from the market"), 2)
        caption = nba_card.nba_card_caption(digest, context)
        self.assertIn("POR 14.9 pts, CLE 10.9 pts", caption)
        self.assertIn("with a gap of 12 points or more", caption)

    def test_team_names_stay_escaped_with_a_context(self):
        digest, context = with_context(digest_with([("A&B", "<i>X", "12-15 02:00", 60.0, 1.0, (55.0, -1.0))]))
        for message in nba_telegram.build_nba_telegram_messages(digest, context):
            check_markup(self, message, TELEGRAM_TAGS)
        self.assertNotIn("<i>X", "\n".join(nba_telegram.build_nba_telegram_messages(digest, context)))
        report = nba_report.render_nba_report_html(digest, context)
        check_markup(self, report)
        self.assertNotIn("<i>X", report)

    def test_caption_and_short_message_fit_for_every_state_and_a_crowded_day(self):
        digests = [build() for build in STATES.values()] + [digest_with(many_games(60))]
        for digest in digests:
            context = build_decision_context(SNAPSHOT, digest)
            caption = nba_card.nba_card_caption(digest, context)
            self.assertLessEqual(len(caption), 1024)
            check_markup(self, caption, TELEGRAM_TAGS)
            message = nba_report.build_nba_report_message(digest, context)
            self.assertLessEqual(len(message), 600)
            self.assertIn(nba_report.nba_report_filename(digest), message)
            check_markup(self, message, TELEGRAM_TAGS)
            for text in (caption, message):
                self.assertFalse(re.search(DASH_OR_EMOJI, text))

    def test_report_has_the_band_tables_the_record_and_a_flag_per_disagreement(self):
        digest, context = with_context(STATES["edge"]())
        report = nba_report.render_nba_report_html(digest, context)
        check_markup(self, report)
        self.assertNotIn("http", report)
        self.assertEqual(report.count('<table class="bands">'), 3, "two band tables and the gap tier table")
        self.assertEqual(len(re.findall(r"<tr[^>]*><td>80 to 90%", report)), 2)
        self.assertEqual(len(re.findall(r"<tr[^>]*><td>\d+ points", report)), len(context.disagreement))
        self.assertEqual(report.count('<span class="tbar"'), len(context.disagreement))
        self.assertIn("The wider the gap, the more often the market was right", report)
        self.assertIn(f"{context.disagreement[0].n:,}", report)
        self.assertEqual(report.count('class="game flag"'), len(context.disagreements))
        self.assertEqual(report.count("coin flip: no edge"), len(context.coin_flips))
        self.assertEqual(report.count("no line: model alone"), len(context.no_line))
        self.assertIn("Statistical research", report)

    def test_report_marks_bands_too_thin_to_read(self):
        digest = digest_with([("BOS", "NY", "12-15 02:00", 95.0, 1.0, None)])
        context = build_decision_context(small_snapshot(filler(60, p=0.65)), digest)
        report = nba_report.render_nba_report_html(digest, context)
        self.assertRegex(report, r'<tr class="thin"><td>90 to 100%<small>1 today</small></td><td>0</td><td colspan="2">too few games to say</td>')
        self.assertIn("too few games to say how often that side wins", report)

    def test_empty_day_report_keeps_the_evidence_without_a_slate(self):
        digest, context = with_context(STATES["empty"]())
        report = nba_report.render_nba_report_html(digest, context)
        check_markup(self, report)
        self.assertNotIn("The slate", report)
        self.assertIn("How far to trust a call", report)
        self.assertIn("No strong calls today", report)

    def test_summary_card_is_short_readable_and_leaves_the_slate_to_the_report(self):
        sizes: list[float] = []
        drawn: list[str] = []
        real_text = nba_card.Canvas.text

        def spy(canvas, x, y, text, font, size, fill, **kwargs):
            sizes.append(size)
            drawn.append(text)
            return real_text(canvas, x, y, text, font, size, fill, **kwargs)

        digest, context = with_context(STATES["today"]())
        with mock.patch.object(nba_card.Canvas, "text", spy):
            png = nba_card.render_nba_card(digest, context)
        image = Image.open(io.BytesIO(png))
        self.assertEqual(image.width, 1080)
        self.assertLessEqual(image.height, 3000)
        self.assertGreaterEqual(min(sizes), 30, "11 px at 400 px wide needs 30 px on a 1080 px card")
        self.assertFalse([t for t in drawn if "UTC" in t], "the slate belongs in the report")
        plain = Image.open(io.BytesIO(nba_card.render_nba_card(digest)))
        self.assertLess(image.height, plain.height)

    def test_the_headline_takes_at_most_three_lines_on_every_state(self):
        baselines: list[float] = []
        real_text = nba_card.Canvas.text

        def spy(canvas, x, y, text, font, size, fill, **kwargs):
            if size == nba_card.HEADLINE_PX:
                baselines.append(y)
            return real_text(canvas, x, y, text, font, size, fill, **kwargs)

        for name, build in STATES.items():
            digest, context = with_context(build())
            baselines.clear()
            with mock.patch.object(nba_card.Canvas, "text", spy):
                nba_card.render_nba_card(digest, context)
            block = baselines[-1] - baselines[0] + nba_card.HEADLINE_LEADING
            self.assertTrue(baselines, name)
            self.assertLessEqual(block, 3 * nba_card.HEADLINE_LEADING, f"{name}: {context.headline}")

    def test_summary_card_renders_every_state_and_a_crowded_day(self):
        for digest in [build() for build in STATES.values()] + [digest_with(many_games(60))]:
            image = Image.open(io.BytesIO(nba_card.render_nba_card(digest, build_decision_context(SNAPSHOT, digest))))
            self.assertEqual(image.width, 1080)
            self.assertLessEqual(image.height, 4000)

    def test_without_a_context_every_preview_is_the_plain_one(self):
        digest = STATES["edge"]()
        self.assertEqual(nba_telegram.build_nba_telegram_messages(digest, None), nba_telegram.build_nba_telegram_messages(digest))
        self.assertEqual(nba_report.render_nba_report_html(digest, None), nba_report.render_nba_report_html(digest))
        self.assertEqual(nba_card.nba_card_caption(digest, None), nba_card.nba_card_caption(digest))


if __name__ == "__main__":
    unittest.main()
