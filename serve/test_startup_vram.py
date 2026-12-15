"""Startup VRAM lifecycle regression tests: real subprocess pipes, no GPU or model."""
import os
import subprocess
import sys
import threading
import unittest
from types import SimpleNamespace
from unittest import mock

from serve import server

FAKE_ENGINE = r'''
import sys, os
mode = sys.argv[1]
cap = sys.argv[2]
if mode == 'pre_replan':
    print('INFO startup_vram_replan_slots=' + cap, flush=True)
    sys.exit(2)
print('INFO startup_vram_active=1', flush=True)
print('READY 262144 stop hold', flush=True)
for line in sys.stdin:
    if line.startswith('GEN '):
        print('T 42', flush=True)
        print('DONE 1 1536 1.0 1.0 stop', flush=True)
    elif line.strip() == 'STARTUP_VRAM_CHECK':
        if mode == 'pass':
            print('STARTUP_VRAM PASS', flush=True)
        elif mode == 'post_replan':
            print('STARTUP_VRAM REPLAN ' + cap, flush=True)
        elif mode == 'sample_fail':
            print('ERR startup VRAM measurement unavailable', flush=True)
        elif mode == 'exit':
            sys.exit(2)
    elif line.strip() == 'QUIT':
        sys.exit(0)
'''

class StartupVram(unittest.TestCase):
    def setUp(self):
        self.calls = []
        self.plan = []
        self.processes = []
        self.env = dict(os.environ, STRATA_STARTUP_VRAM_BUDGET="1")
        self.env.pop("STRATA_STARTUP_EXPERT_CAP", None)
        self.args = ["--max-context", "262144", "--expert-cache", "auto",
                     "--vram-reserve-mib", "1024", "--conversation-cache-min-tokens", "2048"]
        self.engine = server.StrataEngine("fake-vram-engine.exe", self.args, env=self.env, lazy=True)
        self.engine.RESTART_RETRY_S = 0
        patches = [
            mock.patch.object(server, "popen", side_effect=self.spawn),
            mock.patch.object(server, "end_leftover_engines"),
            mock.patch.object(server, "engine_nice", return_value=0),
            mock.patch.object(server, "START_RETRIES", 2),
            mock.patch.object(server, "transient_start_failure", return_value=False),
            mock.patch.object(server.time, "sleep", return_value=None),
        ]
        for p in patches:
            p.start()
            self.addCleanup(p.stop)
        self.addCleanup(self.cleanup_engines)

    def cleanup_engines(self):
        try:
            self.engine.close()
        finally:
            for p in self.processes:
                if p.poll() is None:
                    p.kill()
                    p.wait(timeout=5)

    def spawn(self, label, argv, **kwargs):
        self.assertTrue(self.plan, "unexpected extra process")
        self.assertTrue(all(p.poll() is not None for p in self.processes),
                        "old process still alive when replan begins")
        mode, cap = self.plan.pop(0)
        self.calls.append((kwargs["env"] or {}).get("STRATA_STARTUP_EXPERT_CAP"))
        p = subprocess.Popen([sys.executable, "-u", "-c", FAKE_ENGINE, mode, str(cap)], **kwargs)
        self.processes.append(p)
        return p

    def load(self, *plan):
        self.plan.extend(plan)
        self.engine.restart(tries=1)

    def assert_original_spawn(self):
        self.assertEqual(self.engine.spawn[4], self.env)
        self.assertNotIn("STRATA_STARTUP_EXPERT_CAP", self.engine.spawn[4])

    def test_first_pass(self):
        self.load(("pass", 0))
        self.assertTrue(self.engine.alive())
        self.assertEqual(self.engine.info["startup_vram_validated"], 1)
        self.assertEqual(self.calls, [None])
        self.assert_original_spawn()

    def test_post_warmup_replan(self):
        self.load(("post_replan", 8840), ("pass", 0))
        self.assertEqual(self.calls, [None, "8840"])
        self.assertTrue(self.engine.alive())
        self.assert_original_spawn()

    def test_pre_ready_replan(self):
        self.load(("pre_replan", 8840), ("pass", 0))
        self.assertEqual(self.calls, [None, "8840"])
        self.assertTrue(self.engine.alive())
        self.assert_original_spawn()

    def test_retry_exhaustion_and_fresh_start(self):
        with self.assertRaisesRegex(server.EngineDied, "retry limit"):
            self.load(("post_replan", 8840), ("post_replan", 8780), ("post_replan", 8720))
        self.assertIsNone(self.engine.proc)
        self.assertFalse(self.engine.alive())
        self.assert_original_spawn()
        self.load(("pass", 0))
        self.assertEqual(self.calls, [None, "8840", "8780", None])

    def test_sample_failure_after_nested_replan(self):
        with self.assertRaisesRegex(server.EngineDied, "measurement unavailable"):
            self.load(("pre_replan", 8840), ("sample_fail", 0))
        self.assertIsNone(self.engine.proc)
        self.assert_original_spawn()
        self.load(("pass", 0))
        self.assertEqual(self.calls, [None, "8840", None])

    def test_sample_failure_outer_restart(self):
        self.plan.extend([("sample_fail", 0), ("pass", 0)])
        self.engine.restart(tries=2)
        self.assertTrue(self.engine.alive())
        self.assertEqual(self.calls, [None, None])
        self.assert_original_spawn()

    def test_non_decreasing_replan_cap_fails(self):
        with self.assertRaisesRegex(server.EngineDied, "retry limit"):
            self.load(("post_replan", 8840), ("post_replan", 8840))
        self.assert_original_spawn()
        self.assertFalse(self.engine.alive())

    def test_native_exit_during_check(self):
        with self.assertRaisesRegex(server.EngineDied, "exited"):
            self.load(("exit", 0))
        self.assertIsNone(self.engine.proc)
        self.assert_original_spawn()

    def test_not_publicly_loaded_during_warmup(self):
        entered, release = threading.Event(), threading.Event()
        original = server.StrataEngine.generate
        errors = []
        def gate(engine, *args, **kwargs):
            if kwargs.get("_startup_warmup"):
                entered.set()
                if not release.wait(10):
                    raise RuntimeError("test barrier timed out")
            yield from original(engine, *args, **kwargs)
        def run():
            try:
                self.load(("pass", 0))
            except BaseException as e:
                errors.append(e)
        with mock.patch.object(server.StrataEngine, "generate", gate):
            t = threading.Thread(target=run)
            t.start()
            try:
                self.assertTrue(entered.wait(10))
                self.assertTrue(self.engine._process_alive())
                self.assertTrue(self.engine.starting)
                self.assertFalse(self.engine.alive())
                self.assertFalse(server.Service.loaded(SimpleNamespace(engine=self.engine)))
                self.assertNotIn("startup_vram_validated", self.engine.info)
                with self.assertRaises(server.EngineDied):
                    list(self.engine.generate([42], 1, {}, threading.Event()))
            finally:
                release.set()
                t.join(15)
            self.assertFalse(t.is_alive())
        self.assertEqual(errors, [])
        self.assertTrue(server.Service.loaded(SimpleNamespace(engine=self.engine)))
        self.assertEqual(self.engine.info["startup_vram_validated"], 1)

if __name__ == "__main__":
    unittest.main()
