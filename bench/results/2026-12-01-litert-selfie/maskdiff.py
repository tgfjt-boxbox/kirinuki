import sys
from pathlib import Path
import numpy as np
from PIL import Image
a, b = Path(sys.argv[1]), Path(sys.argv[2])
names = sorted(p.name for p in a.glob("*.png"))
worst, same, flips, total = 0, 0, 0, 0
for n in names:
    x = np.asarray(Image.open(a / n).convert("L"), dtype=int); y = np.asarray(Image.open(b / n).convert("L").resize(x.shape[::-1], Image.BILINEAR), dtype=int)
    d = np.abs(x - y).max(); worst = max(worst, d); same += d == 0
    flips += ((x >= 128) != (y >= 128)).sum(); total += x.size
print(f"{len(names)} masks, identical {same}, max abs diff {worst}/255, threshold flips {flips/total*100:.4f}%")
