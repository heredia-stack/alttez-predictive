import io
import re
import unittest
from datetime import UTC, datetime
from html.parser import HTMLParser

from PIL import Image

from alttez.nba import predict
from alttez.nba.store import ServedModel
from alttez.reports import nba_card, nba_preview_states, nba_report, nba_telegram
from alttez.reports.nba_preview_states import STATES
from alttez.reports.telegram_delivery import TELEGRAM_MESSAGE_LIMIT
from tests.test_nba_store import make_row

TELEGRAM_TAGS = {"b", "i", "u", "s", "code", "pre", "a", "blockquote"}
VOID_TAGS = {"meta", "link", "br", "hr", "img", "input"}
CREATED = datetime(2026, 12, 14, 18, 0, tzinfo=UTC)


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


if __name__ == "__main__":
    unittest.main()
