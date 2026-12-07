import os
import subprocess
import sys
import tempfile
import unittest

SCRIPT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "leak_check.py")

# 本物の形のトークンをこのファイルに書くと、自分自身の --all 検査で止まるので実行時に組み立てる。
GH_TOKEN = "gh" + "p_" + "A1b2C3d4" * 5
GH_PAT = "github" + "_pat_" + "Z9y8X7w6_" * 7
DISCORD = "https://" + "discord.com/api/" + "webhooks/123456789/abc-DEF_ghi"
DISCORD_V10 = "https://" + "discord.com/api/v10/" + "webhooks/123456789/abc-DEF_ghi"
SLACK = "xo" + "xb-" + "1234567890-abcdef"
PRIVATE_KEY = "-----BEGIN " + "RSA PRIVATE KEY-----\nMIIE\n"
ENV_SECRET = "s3cret-" + "value-for-test"
PNG = b"\x89PNG\r\n\x1a\n" + b"\0" * 16


class LeakCheckTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.repo = os.path.join(self.tmp.name, "repo")
        os.mkdir(self.repo)
        self.git("init", "-q", "-b", "main")
        self.commit({"README.md": b"hello\n"})

    def tearDown(self):
        self.tmp.cleanup()

    def git(self, *args):
        subprocess.run(
            ["git", "-c", "user.name=t", "-c", "user.email=t@example.com", "-c", "commit.gpgsign=false",
             "-C", self.repo, *args],
            check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )

    def commit(self, files):
        for path, data in files.items():
            full = os.path.join(self.repo, path)
            os.makedirs(os.path.dirname(full), exist_ok=True)
            with open(full, "wb") as f:
                f.write(data)
        self.git("add", "-A", "-f")
        self.git("commit", "-q", "-m", "c")

    def run_check(self, *args):
        p = subprocess.run(
            [sys.executable, "-I", SCRIPT, "--repo", self.repo, *args],
            stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True,
        )
        return p.returncode, p.stdout

    def assert_blocked(self, files, rule, *args):
        self.commit(files)
        code, out = self.run_check("--all", *args)
        self.assertEqual(code, 1, out)
        path = next(iter(files))
        self.assertIn(f"{path}: {rule}", out.splitlines())
        return out

    def test_plain_commit_passes(self):
        self.commit({"src/a.py": b"print('ok')\n"})
        self.assertEqual(self.run_check("--all"), (0, "leak_check: 2 files, ok\n"))

    def test_forbidden_paths(self):
        for path in [".envrc", ".gh-config/hosts.yml", "runs/x/report.md", "inbox/a.txt",
                     "sub/.cache/x", ".env", ".env.local", ".envrc.bak", "k/server.pem", "id_rsa.pub"]:
            with self.subTest(path=path):
                self.assert_blocked({path: b"x\n"}, "forbidden-path")

    def test_media_ext_is_case_insensitive(self):
        self.assert_blocked({"masks/person.PNG": b"not really\n"}, "media-ext")

    def test_media_magic_catches_renamed_image(self):
        self.assert_blocked({"data/mask.bin": PNG}, "media-magic")

    def test_large_file(self):
        self.assert_blocked({"big.json": b"0" * (2 * 1024 * 1024 + 1)}, "large-file")

    def test_secret_tokens(self):
        for i, token in enumerate([GH_TOKEN, GH_PAT, DISCORD, DISCORD_V10, SLACK, PRIVATE_KEY]):
            with self.subTest(i=i):
                out = self.assert_blocked({f"conf{i}.txt": f"key = {token}\n".encode()}, "secret-token")
                self.assertNotIn(token.strip(), out)

    def test_secret_value_from_envrc_is_not_printed(self):
        envrc = os.path.join(self.tmp.name, "envrc")
        with open(envrc, "w") as f:
            f.write(f'export API_KEY="{ENV_SECRET}"\nSHORT=abc\n')
        out = self.assert_blocked({"notes.md": f"oops {ENV_SECRET}\n".encode()}, "secret-value",
                                  "--envrc", envrc)
        self.assertNotIn(ENV_SECRET, out)
        self.commit({"notes.md": b"abc only\n"})
        self.assertEqual(self.run_check("--all", "--envrc", envrc)[0], 0)

    def test_inbox_copy(self):
        inbox = os.path.join(self.tmp.name, "inbox-src", "deep")
        os.makedirs(inbox)
        with open(os.path.join(inbox, "material.dat"), "wb") as f:
            f.write(b"private material\n")
        self.assert_blocked({"bench/renamed.txt": b"private material\n"}, "inbox-copy",
                            "--inbox", os.path.dirname(inbox))
        self.commit({".leak-allow": b"bench/renamed.txt  # published with permission\n"})
        self.assertEqual(self.run_check("--all", "--inbox", os.path.dirname(inbox))[0], 0)

    def test_allow_list_only_lifts_allowable_rules(self):
        self.commit({
            ".leak-allow": b"# comment\n\ndocs/img/fig.png  # public figure\n*\n.envrc\nkeys.txt\n",
            "docs/img/fig.png": PNG,
            ".envrc": b"x\n",
            "keys.txt": f"{GH_TOKEN}\n".encode(),
            "docs/img/other.png": PNG,
        })
        code, out = self.run_check("--all")
        self.assertEqual(code, 1)
        self.assertEqual(out.splitlines(), [".envrc: forbidden-path", "docs/img/other.png: media-ext",
                                             "docs/img/other.png: media-magic", "keys.txt: secret-token"])

    def test_base_only_checks_changed_files(self):
        self.commit({"old.png": PNG})
        self.git("checkout", "-q", "-b", "feature")
        self.commit({"src/new.py": b"x = 1\n"})
        self.assertEqual(self.run_check("--base", "main"), (0, "leak_check: 1 files, ok\n"))
        self.commit({"src/leak.jpg": b"\xff\xd8\xff\xe0"})
        code, out = self.run_check("--base", "main")
        self.assertEqual(code, 1)
        self.assertEqual(out.splitlines(), ["src/leak.jpg: media-ext", "src/leak.jpg: media-magic"])

    def test_base_sees_symlink_replaced_by_image(self):
        os.symlink("target", os.path.join(self.repo, "pic"))
        self.git("add", "pic")
        self.git("commit", "-qm", "link")
        self.git("checkout", "-q", "-b", "feature")
        os.remove(os.path.join(self.repo, "pic"))
        self.commit({"pic": PNG})
        code, out = self.run_check("--base", "main")
        self.assertEqual((code, out.splitlines()), (1, ["pic: media-magic"]))

    def test_reads_committed_content_not_worktree(self):
        with open(os.path.join(self.repo, "README.md"), "w") as f:
            f.write(GH_TOKEN)
        self.assertEqual(self.run_check("--all")[0], 0)


if __name__ == "__main__":
    unittest.main()
