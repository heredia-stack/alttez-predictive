import os
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

SOCCER_SCRIPTS = (
    "smoke_live_pipeline.py",
    "backfill_match_results.py",
    "process_tournament_reviews.py",
    "fit_probability_calibration.py",
    "generate_daily_brief.py",
    "run_challenger_cycle.py",
)
SHARED_SCRIPTS = ("shadow_readiness_check.py", "apply_supabase_migrations.py")
IDLE_SOCCER_SCRIPTS = SOCCER_SCRIPTS[:3]


@unittest.skipUnless(os.name == "nt" and shutil.which("powershell"), "Windows PowerShell required")
class DailyProcessOrchestrationTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        (self.root / "scripts").mkdir()
        source = Path(__file__).resolve().parents[1] / "scripts" / "run_daily_process.ps1"
        self.script = Path(shutil.copy2(source, self.root / "scripts" / source.name))
        self.log = self.root / "calls.log"
        (self.root / "python.cmd").write_text(
            '@echo off\necho %*>>"%TEST_LOG%"\n'
            'echo %1 | findstr /i "%FAIL_SCRIPT%" >nul && exit /b 1\n'
            'echo %1 | findstr /i "smoke_live_pipeline.py" >nul && exit /b %SMOKE_EXIT%\n'
            "exit /b 0\n"
        )

    def run_process(self, *arguments, fail="never_a_script", smoke_exit="0"):
        self.log.unlink(missing_ok=True)
        env = {
            **os.environ, "PATH": str(self.root) + os.pathsep + os.environ["PATH"], "TEST_LOG": str(self.log),
            "ALTTEZ_DAILY_BRIEF_DELIVER": "1", "FAIL_SCRIPT": fail, "SMOKE_EXIT": smoke_exit,
        }
        result = subprocess.run(
            ["powershell", "-NoProfile", "-File", str(self.script), "-Date", "2026-11-18", "-ApplyMigrations", *arguments],
            env=env, capture_output=True, text=True, errors="replace", check=False,
        )
        calls = self.log.read_text(errors="replace").splitlines()
        self.assertTrue(all(str(self.root) in call for call in calls))
        return result, calls

    def stages(self, calls):
        names = [Path(call.split()[0].strip('"')).name for call in calls]
        return [name for name in names if name != "send_pipeline_alert.py"]

    def nba_call(self, calls):
        (call,) = [call for call in calls if "nba_daily.py" in call]
        return call

    def test_an_nba_failure_fails_the_run_after_every_soccer_stage(self):
        for smoke_exit, soccer in (("0", SOCCER_SCRIPTS), ("3", IDLE_SOCCER_SCRIPTS)):
            with self.subTest(smoke_exit=smoke_exit):
                result, calls = self.run_process(fail="nba_daily.py", smoke_exit=smoke_exit)
                self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
                self.assertEqual(self.stages(calls), [*SHARED_SCRIPTS, *soccer, "nba_daily.py"])
                self.assertIn("send_pipeline_alert.py", calls[-1])

    def test_a_clean_run_exits_zero_even_after_a_non_fatal_soccer_failure(self):
        for fail, smoke_exit in (("never_a_script", "0"), ("never_a_script", "3"), ("backfill_match_results.py", "0")):
            with self.subTest(fail=fail, smoke_exit=smoke_exit):
                result, _ = self.run_process(fail=fail, smoke_exit=smoke_exit)
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def test_each_pipeline_runs_its_own_stages_and_flags(self):
        for pipeline, soccer, nba in (
            ("all", SOCCER_SCRIPTS, True),
            ("soccer", SOCCER_SCRIPTS, False),
            ("nba", (), True),
            ("nba-grade", (), True),
        ):
            with self.subTest(pipeline=pipeline):
                result, calls = self.run_process("-Pipeline", pipeline)
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                self.assertEqual(
                    self.stages(calls), [*SHARED_SCRIPTS, *soccer, *(["nba_daily.py"] if nba else [])]
                )
                if nba:
                    call = self.nba_call(calls)
                    self.assertEqual("--grade-only" in call, pipeline == "nba-grade", call)
                    self.assertEqual("--deliver" in call, pipeline != "nba-grade", call)

    def test_nba_only_pipelines_fail_the_run_when_nba_fails(self):
        for pipeline in ("nba", "nba-grade"):
            with self.subTest(pipeline=pipeline):
                result, _ = self.run_process("-Pipeline", pipeline, fail="nba_daily.py")
                self.assertEqual(result.returncode, 1, result.stdout + result.stderr)

    def test_a_soccer_failure_fails_the_run_and_nba_still_runs_once_except_on_the_soccer_pipeline(self):
        for stage_script, stage in (
            ("generate_daily_brief.py", "committee daily decision brief"),
            ("run_challenger_cycle.py", "challenger cycle"),
        ):
            for pipeline in ("all", "soccer"):
                with self.subTest(stage=stage, pipeline=pipeline):
                    result, calls = self.run_process("-Pipeline", pipeline, fail=stage_script)
                    self.assertNotEqual(result.returncode, 0, result.stdout + result.stderr)
                    alert = next(index for index, call in enumerate(calls)
                                 if "send_pipeline_alert.py" in call and stage in call and "critical" in call)
                    nba = [index for index, call in enumerate(calls) if "nba_daily.py" in call]
                    self.assertEqual(len(nba), 1 if pipeline == "all" else 0)
                    self.assertTrue(all(index > alert for index in nba))


if __name__ == "__main__":
    unittest.main()
