"""usage: python3 tools/check_npm_readme.py [REPO]

npm/README.md の数字の出典が、同梱の npm/kirinuki.tflite で測ったものかを確かめる。
README から bench/results/ へのリンクをたどり、どれかの README.md に、同梱の重みの
SHA-256 の先頭 8 文字が書かれていれば通る。重みを差し替えて出典を測り直さないと止まる（#277、#280）。
"""
import hashlib
import re
import sys
from pathlib import Path

LINK = re.compile(r"tree/main/(bench/results/[^\s)/]+)")


def check(repo: Path) -> list[str]:
    sha8 = hashlib.sha256((repo / "npm/kirinuki.tflite").read_bytes()).hexdigest()[:8]
    dirs = sorted(set(LINK.findall((repo / "npm/README.md").read_text())))
    if not dirs:
        return ["npm/README.md に bench/results/ へのリンクがない"]
    for d in dirs:
        readme = repo / d / "README.md"
        if readme.is_file() and sha8 in readme.read_text():
            return []
    return [f"npm/README.md のリンク先（{', '.join(dirs)}）のどの README.md にも、同梱の npm/kirinuki.tflite の SHA-256 の先頭 {sha8} がない。差し替えた重みで数字を測り直し、結果の README.md に SHA-256 を書く"]


if __name__ == "__main__":
    errors = check(Path(sys.argv[1] if len(sys.argv) > 1 else "."))
    for e in errors:
        print(f"check_npm_readme: {e}", file=sys.stderr)
    if not errors:
        print("check_npm_readme: ok")
    sys.exit(1 if errors else 0)
