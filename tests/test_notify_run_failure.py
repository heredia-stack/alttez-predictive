import io
import os
import subprocess
import sys
import unittest
from contextlib import redirect_stderr, redirect_stdout
from datetime import UTC, datetime
from http.client import InvalidURL
from unittest import mock

from scripts import notify_run_failure

RUN_URL = "https://github.com/owner/repo/actions/runs/1?a=1&b=2"
NOW = datetime(2026, 12, 30, 21, 20, tzinfo=UTC)
ALERTS = {"ALTTEZ_ALERTS_TELEGRAM_BOT_TOKEN": "alerts-token", "ALTTEZ_ALERTS_TELEGRAM_CHAT_ID": "alerts-chat"}
BRIEF = {
    "ALTTEZ_DAILY_BRIEF_TELEGRAM_BOT_TOKEN": "brief-token",
    "ALTTEZ_DAILY_BRIEF_TELEGRAM_CHAT_ID": "brief-chat",
}


class NotifyRunFailureTests(unittest.TestCase):
    def notify(self, env, *extra, pipeline="nba", sent=(True, None), send_error=None):
        out, err = io.StringIO(), io.StringIO()
        with mock.patch.dict(os.environ, env, clear=True), mock.patch.object(
            notify_run_failure, "send_message", return_value=sent, side_effect=send_error
        ) as send, redirect_stdout(out), redirect_stderr(err):
            code = notify_run_failure.main(["--pipeline", pipeline, "--run-url", RUN_URL, *extra], now=NOW)
        return code, send, out.getvalue() + err.getvalue()

    def test_dry_run_prints_the_spanish_alert_in_bogota_time_without_sending(self):
        code, send, output = self.notify({}, "--dry-run")
        self.assertEqual(code, 0)
        send.assert_not_called()
        self.assertEqual(
            output.strip(),
            "ALTTEZ · falló la corrida automática\n"
            "miércoles 30 de diciembre, 4:20 p. m. (hora de Bogotá)\n"
            "\n"
            "Falló el pronóstico NBA; puede que el mensaje de hoy no haya salido bien.\n"
            f"Detalle: {RUN_URL}",
        )

    def test_the_workflow_job_needs_no_installed_dependencies(self):
        result = subprocess.run(
            [sys.executable, "-S", notify_run_failure.__file__, "--pipeline", "nba", "--run-url", RUN_URL, "--dry-run"],
            env={**os.environ, "PYTHONIOENCODING": "utf-8"},
            capture_output=True,
            text=True,
            encoding="utf-8",
            check=False,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn(RUN_URL, result.stdout)

    def test_each_pipeline_says_what_failed(self):
        for pipeline, what in (
            ("soccer", "Falló el proceso de fútbol."),
            ("nba-grade", "Falló la calificación NBA de la mañana."),
            ("all", "Falló el proceso diario (fútbol y NBA)."),
        ):
            with self.subTest(pipeline=pipeline):
                _, _, output = self.notify({}, "--dry-run", pipeline=pipeline)
                self.assertIn(f"\n{what}\n", output)

    def test_the_alerts_pair_wins_and_pairs_are_never_mixed(self):
        half_alerts = {"ALTTEZ_ALERTS_TELEGRAM_BOT_TOKEN": "alerts-token", **BRIEF}
        for env, destination in (
            ({**ALERTS, **BRIEF}, ("alerts-token", "alerts-chat")),
            (BRIEF, ("brief-token", "brief-chat")),
            (half_alerts, ("brief-token", "brief-chat")),
            ({**ALERTS, "ALTTEZ_ALERTS_TELEGRAM_ENABLED": "false"}, ("alerts-token", "alerts-chat")),
        ):
            with self.subTest(env=sorted(env)):
                code, send, _ = self.notify(env)
                self.assertEqual(code, 0)
                self.assertEqual(send.call_args.args[:2], destination)
                self.assertIn("a=1&amp;b=2", send.call_args.args[2])

    def test_without_a_complete_pair_it_exits_one_and_sends_nothing(self):
        env = {"ALTTEZ_ALERTS_TELEGRAM_BOT_TOKEN": "alerts-token", "ALTTEZ_DAILY_BRIEF_TELEGRAM_CHAT_ID": "brief-chat"}
        code, send, output = self.notify(env)
        self.assertEqual(code, 1)
        send.assert_not_called()
        self.assertNotIn("alerts-token", output)

    def test_a_failed_send_exits_one_without_printing_the_token(self):
        for kwargs in (
            {"sent": (False, "HTTP Error 401: Unauthorized")},
            {"send_error": InvalidURL("URL can't contain control characters. '/botalerts-token x/sendMessage'")},
        ):
            with self.subTest(kwargs=kwargs):
                code, _, output = self.notify(ALERTS, **kwargs)
                self.assertEqual(code, 1)
                self.assertNotIn("alerts-token", output)


if __name__ == "__main__":
    unittest.main()
