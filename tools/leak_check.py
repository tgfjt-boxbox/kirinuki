"""公開してはいけないものがコミットに入っていないかを、決定的な規則で調べる。

python3 -I tools/leak_check.py [--repo DIR] [--base REF] [--head REF] [--all]
                               [--envrc FILE] [--inbox DIR]
"""

import argparse
import fnmatch
import hashlib
import os
import re
import subprocess
import sys
from typing import Callable, NamedTuple

ALLOW_FILE = ".leak-allow"
LARGE_BYTES = 2 * 1024 * 1024
MIN_SECRET_LEN = 8

FORBIDDEN_PARTS = (".envrc", ".gh-config", "runs", "inbox", ".cache", ".env", "*.pem", "id_rsa*")
MEDIA_EXTS = frozenset(
    "png jpg jpeg webp gif bmp tif tiff heic avif mp4 webm avi mov mkv npy npz".split()
)
MEDIA_MAGIC = (
    (0, b"\x89PNG\r\n\x1a\n"),
    (0, b"\xff\xd8\xff"),
    (0, b"GIF87a"),
    (0, b"GIF89a"),
    (0, b"RIFF"),
    (0, b"II*\x00"),
    (0, b"MM\x00*"),
    (4, b"ftyp"),
    (0, b"\x1a\x45\xdf\xa3"),
    (0, b"\x93NUMPY"),
)
TOKEN_RE = re.compile(
    rb"gh[pousr]_[A-Za-z0-9]{36,}"
    rb"|github_pat_[A-Za-z0-9_]{50,}"
    rb"|https://(?:canary\.|ptb\.)?discord(?:app)?\.com/api/webhooks/\d+/[\w-]+"
    rb"|xox[baprs]-[A-Za-z0-9-]{10,}"
    rb"|-----BEGIN [A-Z ]*PRIVATE KEY-----"
)
ENV_LINE_RE = re.compile(r"^\s*(?:export\s+)?[A-Za-z_][A-Za-z0-9_]*=(.*)$")


class Rule(NamedTuple):
    name: str
    allowable: bool
    hit: Callable[[str, bytes], bool]


class Finding(NamedTuple):
    path: str
    rule: str


def forbidden_path(path: str, data: bytes) -> bool:
    return any(fnmatch.fnmatchcase(part, pat) for part in path.split("/") for pat in FORBIDDEN_PARTS)


def media_ext(path: str, data: bytes) -> bool:
    return os.path.splitext(path)[1][1:].lower() in MEDIA_EXTS


def media_magic(path: str, data: bytes) -> bool:
    return any(data[off:off + len(magic)] == magic for off, magic in MEDIA_MAGIC)


def large_file(path: str, data: bytes) -> bool:
    return len(data) > LARGE_BYTES


def secret_token(path: str, data: bytes) -> bool:
    return TOKEN_RE.search(data) is not None


def envrc_values(envrc: str) -> list[bytes]:
    values = []
    with open(envrc, encoding="utf-8", errors="ignore") as f:
        for line in f:
            m = ENV_LINE_RE.match(line)
            if not m:
                continue
            value = m.group(1).strip()
            if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
                value = value[1:-1]
            if len(value) >= MIN_SECRET_LEN:
                values.append(value.encode())
    return values


def inbox_hashes(inbox: str) -> set[str]:
    hashes = set()
    for root, _, files in os.walk(inbox):
        for name in files:
            full = os.path.join(root, name)
            if os.path.isfile(full):
                with open(full, "rb") as f:
                    hashes.add(hashlib.file_digest(f, "sha256").hexdigest())
    return hashes


def build_rules(secrets: list[bytes], inbox: set[str]) -> list[Rule]:
    return [
        Rule("forbidden-path", False, forbidden_path),
        Rule("media-ext", True, media_ext),
        Rule("media-magic", True, media_magic),
        Rule("large-file", True, large_file),
        Rule("secret-token", False, secret_token),
        Rule("secret-value", False, lambda path, data: any(s in data for s in secrets)),
        Rule("inbox-copy", True, lambda path, data: hashlib.sha256(data).hexdigest() in inbox),
    ]


def parse_allow(text: str) -> list[str]:
    return [p for p in (line.split("#", 1)[0].strip() for line in text.splitlines()) if p]


def check(files: dict[str, bytes], rules: list[Rule], allow: list[str]) -> list[Finding]:
    findings = []
    for path, data in sorted(files.items()):
        allowed = any(fnmatch.fnmatchcase(path, pat) for pat in allow)
        for rule in rules:
            if not (rule.allowable and allowed) and rule.hit(path, data):
                findings.append(Finding(path, rule.name))
    return findings


def git(repo: str, *args: str, stdin: bytes | None = None) -> bytes:
    return subprocess.run(
        ["git", "-C", repo, *args], input=stdin, stdout=subprocess.PIPE, check=True
    ).stdout


def head_blobs(repo: str, head: str) -> dict[str, str]:
    blobs = {}
    for entry in git(repo, "ls-tree", "-r", "-z", head).split(b"\0"):
        if not entry:
            continue
        meta, path = entry.split(b"\t", 1)
        _, kind, sha = meta.split()
        if kind == b"blob":
            blobs[path.decode("utf-8", "surrogateescape")] = sha.decode()
    return blobs


def read_blobs(repo: str, shas: list[str]) -> list[bytes]:
    if not shas:
        return []
    out = git(repo, "cat-file", "--batch", stdin="".join(s + "\n" for s in shas).encode())
    datas, pos = [], 0
    for _ in shas:
        header_end = out.index(b"\n", pos)
        size = int(out[pos:header_end].split()[2])
        datas.append(out[header_end + 1:header_end + 1 + size])
        pos = header_end + 1 + size + 1
    return datas


def target_files(repo: str, head: str, base: str | None) -> dict[str, bytes]:
    blobs = head_blobs(repo, head)
    if base is not None:
        changed = git(repo, "diff", "--name-only", "--diff-filter=ACMR", "-z", f"{base}...{head}")
        names = {p.decode("utf-8", "surrogateescape") for p in changed.split(b"\0") if p}
        blobs = {p: s for p, s in blobs.items() if p in names}
    paths = sorted(blobs)
    return dict(zip(paths, read_blobs(repo, [blobs[p] for p in paths])))


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--repo", default=".")
    ap.add_argument("--base")
    ap.add_argument("--head", default="HEAD")
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--envrc")
    ap.add_argument("--inbox")
    args = ap.parse_args(argv)
    if args.all == (args.base is not None):
        ap.error("--base か --all のどちらか一方を渡す")

    files = target_files(args.repo, args.head, None if args.all else args.base)
    allow_blob = head_blobs(args.repo, args.head).get(ALLOW_FILE)
    allow = parse_allow(read_blobs(args.repo, [allow_blob])[0].decode()) if allow_blob else []
    rules = build_rules(
        envrc_values(args.envrc) if args.envrc else [],
        inbox_hashes(args.inbox) if args.inbox else set(),
    )

    findings = check(files, rules, allow)
    for f in findings:
        print(f"{f.path}: {f.rule}")
    if findings:
        return 1
    print(f"leak_check: {len(files)} files, ok")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
