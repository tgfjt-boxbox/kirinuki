"""Write the ids whose mask in DIR_B differs from DIR_A, one per line (the images where the hand zoom changed anything).

usage: python changed.py IDS DIR_A DIR_B OUT_IDS
"""
import sys
from pathlib import Path

ids, a, b, out = sys.argv[1:]
keep = [i for i in Path(ids).read_text().split() if Path(a, f"{i}.png").read_bytes() != Path(b, f"{i}.png").read_bytes()]
Path(out).write_text("".join(f"{i}\n" for i in keep))
print(f"{len(keep)} ids changed")
