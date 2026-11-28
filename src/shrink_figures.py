from pathlib import Path
from PIL import Image

SRC = Path("results")
DST = Path("report/figures")
DST.mkdir(parents=True, exist_ok=True)
MAX_W = 1600  # 3.5-inch column x about 457 dpi, inside the required 400-600 dpi

for p in sorted(SRC.glob("*.png")):
    im = Image.open(p)
    if im.width > MAX_W:
        h = round(im.height * MAX_W / im.width)
        im = im.resize((MAX_W, h), Image.LANCZOS)
    im.save(DST / p.name, optimize=True, dpi=(457, 457))
    print(p.name, "->", im.size, round((DST / p.name).stat().st_size / 1024), "KB")