import hashlib
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

SCRIPT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "check_npm_readme.py")
MODEL = b"model-bytes"
SHA8 = hashlib.sha256(MODEL).hexdigest()[:8]
VIDEO = b"video-model-bytes"
VIDEO8 = hashlib.sha256(VIDEO).hexdigest()[:8]
LINK = "https://github.com/tgfjt-boxbox/kirinuki/tree/main/bench/results/"


class CheckNpmReadmeTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.repo = Path(self.tmp.name)
        (self.repo / "npm").mkdir()
        (self.repo / "npm/kirinuki.tflite").write_bytes(MODEL)
        (self.repo / "npm/kirinuki-video.tflite").write_bytes(VIDEO)

    def tearDown(self):
        self.tmp.cleanup()

    def results(self, name, text):
        d = self.repo / "bench/results" / name
        d.mkdir(parents=True)
        (d / "README.md").write_text(text)

    def run_check(self, readme):
        (self.repo / "npm/README.md").write_text(readme)
        return subprocess.run([sys.executable, "-I", SCRIPT, str(self.repo)], capture_output=True, text=True)

    def test_passes_when_every_linked_result_names_the_shipped_model(self):
        self.results("new", f"今の重みの SHA-256 は `{SHA8}…`\n")
        self.results("video", f"既定 `{SHA8}`、動画用 `{VIDEO8}`\n")
        r = self.run_check(f"数字: {LINK}new\n表（{LINK}new）。\n動画: {LINK}video\n")
        self.assertEqual(r.returncode, 0, r.stderr)

    def test_fails_after_the_video_model_is_swapped_without_new_numbers(self):
        self.results("new", f"`{SHA8}`、前の動画用 `0d1e2f3a`\n")
        r = self.run_check(f"数字: {LINK}new\n")
        self.assertEqual(r.returncode, 1)
        self.assertIn(VIDEO8, r.stderr)

    def test_skips_links_that_are_not_kirinuki_numbers(self):
        self.results("new", f"`{SHA8}` `{VIDEO8}`\n")
        r = self.run_check(f"数字: {LINK}new\n速さ: {LINK}2026-12-09-npm-model\n")
        self.assertEqual(r.returncode, 0, r.stderr)

    def test_fails_when_one_of_two_links_is_stale(self):
        self.results("new", f"`{SHA8}`\n")
        self.results("old", "前の重みの数字\n")
        r = self.run_check(f"数字: {LINK}new\nCPU の表: {LINK}old\n")
        self.assertEqual(r.returncode, 1)
        self.assertIn("bench/results/old/README.md", r.stderr)

    def test_fails_after_the_model_is_swapped_without_new_numbers(self):
        self.results("old", "前の重みの SHA-256 は `dc451cb7…`\n")
        r = self.run_check(f"数字: {LINK}old\n")
        self.assertEqual(r.returncode, 1)
        self.assertIn(SHA8, r.stderr)

    def test_fails_without_any_results_link(self):
        r = self.run_check("リンクなし\n")
        self.assertEqual(r.returncode, 1)

    def test_fails_when_the_linked_folder_is_missing(self):
        r = self.run_check(f"数字: {LINK}gone\n")
        self.assertEqual(r.returncode, 1)


if __name__ == "__main__":
    unittest.main()
