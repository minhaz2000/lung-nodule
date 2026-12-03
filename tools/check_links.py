#!/usr/bin/env python
"""Check that every relative link and image in README.md and docs/*.md points to an existing file."""
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LINK = re.compile(r"!?\[[^\]]*\]\(([^)\s]+)\)")
files = [ROOT / "README.md", *sorted((ROOT / "docs").glob("*.md")), *sorted((ROOT / "results").rglob("README.md"))]
bad = n = 0
for md in files:
    for target in LINK.findall(md.read_text()):
        if re.match(r"[a-z]+://|mailto:|#", target):
            continue
        n += 1
        path = target.split("#")[0]
        if "*" in path:            # glob link such as results/lidc/summary_*.json -> its folder must exist
            ok = any((md.parent / path).parent.glob(Path(path).name))
        else:
            ok = (md.parent / path).exists()
        print(f"{'ok  ' if ok else 'MISSING'} {md.relative_to(ROOT)} -> {target}")
        bad += not ok
print(f"\n{n} relative links checked, {bad} missing")
sys.exit(1 if bad else 0)
