import contextlib
import html
import io
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from alttez.reports import nba_digest_delivery, telegram_delivery
from alttez.reports.nba_digest import build_nba_digest
from alttez.reports.nba_digest_delivery import deliver_nba_digest
from alttez.reports.nba_preview_states import STATES
from alttez.reports.telegram_delivery import chunk_messages
from tests.fake_telegram import FakeTelegram, point_delivery_at

SNAPSHOT_DIR = Path(__file__).resolve().parents[1] / "data" / "snapshot"
ENV = {
    "ALTTEZ_DAILY_BRIEF_TELEGRAM_BOT_TOKEN": "test-token",
    "ALTTEZ_DAILY_BRIEF_TELEGRAM_CHAT_ID": "42",
    "ALTTEZ_DAILY_BRIEF_DELIVERY_MAX_ATTEMPTS": "1",
}
PNG_MAGIC = b"\x89PNG\r\n\x1a\n"


class DeliveryCase(unittest.TestCase):
    digest = STATES["today"]()
    text = build_nba_digest(digest)

    def setUp(self):
        env = mock.patch.dict(os.environ, ENV)
        env.start()
        self.addCleanup(env.stop)

    def deliver(self, fmt, *, refuse=None, snapshot_dir=SNAPSHOT_DIR):
        """Run one delivery against a fake server; returns (result, the server, stderr)."""
        err = io.StringIO()
        with FakeTelegram(refuse) as fake, point_delivery_at(fake), contextlib.redirect_stderr(err):
            result = deliver_nba_digest(self.digest, self.text, snapshot_dir=snapshot_dir, fmt=fmt)
        return result, fake, err.getvalue()

    def assert_text_digest_delivered(self, fake):
        expected = chunk_messages(html.escape(self.text))
        sent = fake.of("sendMessage")
        self.assertEqual([r.fields["text"] for r in sent], expected)
        for request in sent:
            self.assertEqual((request.fields["chat_id"], request.fields["parse_mode"]), ("42", "HTML"))


class TextFormatTests(DeliveryCase):
    def test_text_sends_exactly_the_messages_the_digest_always_sent(self):
        result, fake, _ = self.deliver("text")
        self.assertEqual(result, (True, None))
        self.assertEqual(set(fake.methods()), {"sendMessage"})
        self.assert_text_digest_delivered(fake)

    def test_text_goes_through_the_unchanged_sender(self):
        with mock.patch.object(nba_digest_delivery, "deliver_digest", return_value=(False, "boom")) as sender:
            result = deliver_nba_digest(self.digest, self.text, snapshot_dir=SNAPSHOT_DIR, fmt="text")
        sender.assert_called_once_with(self.text)
        self.assertEqual(result, (False, "boom"))

    def test_an_unknown_format_falls_back_to_text_and_says_so(self):
        result, fake, err = self.deliver("pdf")
        self.assertEqual(result, (True, None))
        self.assertEqual(set(fake.methods()), {"sendMessage"})
        self.assert_text_digest_delivered(fake)
        self.assertIn("unknown NBA digest format 'pdf'", err)


class CardFormatTests(DeliveryCase):
    def test_card_sends_one_photo_and_one_document_and_no_text(self):
        result, fake, err = self.deliver("card")
        self.assertEqual(result, (True, None))
        self.assertEqual(fake.methods(), ["sendPhoto", "sendDocument"])
        self.assertEqual(err, "")

        photo = fake.of("sendPhoto")[0]
        name, mime, data = photo.file
        self.assertEqual((name, mime), ("card.png", "image/png"))
        self.assertTrue(data.startswith(PNG_MAGIC))
        caption = photo.fields["caption"]
        self.assertLessEqual(len(caption), 1024)
        self.assertIn("ALTTEZ NBA", caption)
        self.assertEqual((photo.fields["chat_id"], photo.fields["parse_mode"]), ("42", "HTML"))

        document = fake.of("sendDocument")[0]
        name, mime, data = document.file
        self.assertEqual((name, mime), (f"alttez-nba-{self.digest.today.isoformat()}.html", "text/html"))
        self.assertIn(b"<!doctype html>", data[:40].lower())
        self.assertIn(name, document.fields["caption"])
        self.assertLessEqual(len(document.fields["caption"]), 600)

    def test_captions_fit_telegram_for_every_state(self):
        for name, build in STATES.items():
            digest = build()
            with FakeTelegram() as fake, point_delivery_at(fake):
                result = deliver_nba_digest(digest, build_nba_digest(digest), snapshot_dir=SNAPSHOT_DIR, fmt="card")
            self.assertEqual(result, (True, None), name)
            self.assertLessEqual(len(fake.of("sendPhoto")[0].fields["caption"]), 1024, name)

    def test_a_missing_snapshot_falls_back_to_the_text_digest(self):
        with tempfile.TemporaryDirectory() as folder:
            result, fake, err = self.deliver("card", snapshot_dir=Path(folder) / "missing")
        self.assertEqual(result, (True, None))
        self.assertEqual(set(fake.methods()), {"sendMessage"})
        self.assert_text_digest_delivered(fake)
        self.assertIn("NBA card could not be built", err)

    def test_a_renderer_that_raises_falls_back_to_the_text_digest(self):
        with mock.patch.object(nba_digest_delivery, "render_nba_card", side_effect=ValueError("no font")):
            result, fake, err = self.deliver("card")
        self.assertEqual(result, (True, None))
        self.assertEqual(set(fake.methods()), {"sendMessage"})
        self.assert_text_digest_delivered(fake)
        self.assertIn("no font", err)

    def test_a_refused_photo_falls_back_to_the_text_digest(self):
        result, fake, err = self.deliver("card", refuse={"sendPhoto": 400})
        self.assertEqual(result, (True, None))
        self.assertEqual(fake.methods()[0], "sendPhoto")
        self.assertNotIn("sendDocument", fake.methods())
        self.assert_text_digest_delivered(fake)
        self.assertIn("photo was not delivered", err)

    def test_a_failing_document_after_the_photo_still_counts_as_delivered(self):
        result, fake, err = self.deliver("card", refuse={"sendDocument": 400})
        self.assertEqual(result, (True, None))
        self.assertEqual(fake.methods(), ["sendPhoto", "sendDocument"])
        self.assertIn("document was not delivered", err)

    def test_the_text_digest_failing_too_reports_the_failure(self):
        result, fake, _ = self.deliver("card", refuse={"sendPhoto": 400, "sendMessage": 400})
        self.assertFalse(result[0])
        self.assertEqual(fake.methods(), ["sendPhoto", "sendMessage"])

    def test_without_telegram_config_the_card_path_sends_nothing_and_reports_it(self):
        with mock.patch.dict(os.environ, {"ALTTEZ_DAILY_BRIEF_TELEGRAM_BOT_TOKEN": ""}):
            result, fake, _ = self.deliver("card")
        self.assertEqual(result, (False, "Telegram bot token or chat id is not configured"))
        self.assertEqual(fake.requests, [])


class SendPhotoTests(unittest.TestCase):
    def test_the_multipart_body_carries_the_png_and_the_caption(self):
        png = PNG_MAGIC + bytes(range(256)) * 4
        with mock.patch.dict(os.environ, ENV), FakeTelegram() as fake, point_delivery_at(fake):
            result = telegram_delivery.send_photo("test-token", "42", png, "<b>Caption</b> & more")
        self.assertEqual(result, (True, None))
        (request,) = fake.requests
        self.assertEqual(request.method, "sendPhoto")
        self.assertTrue(request.content_type.startswith("multipart/form-data; boundary="))
        self.assertEqual(request.file, ("card.png", "image/png", png))
        self.assertEqual(request.fields, {"chat_id": "42", "caption": "<b>Caption</b> & more", "parse_mode": "HTML"})

    def test_a_server_error_is_retried_like_the_other_senders(self):
        env = {**ENV, "ALTTEZ_DAILY_BRIEF_DELIVERY_MAX_ATTEMPTS": "2"}
        with mock.patch.dict(os.environ, env), mock.patch.object(telegram_delivery.time, "sleep"):
            with FakeTelegram({"sendPhoto": 500}) as fake, point_delivery_at(fake):
                ok, error = telegram_delivery.send_photo("test-token", "42", PNG_MAGIC, "c")
        self.assertFalse(ok)
        self.assertIn("500", error)
        self.assertEqual(fake.methods(), ["sendPhoto", "sendPhoto"])


if __name__ == "__main__":
    unittest.main()
