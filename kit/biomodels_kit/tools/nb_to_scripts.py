#!/usr/bin/env python3
"""
Turn a Colab notebook into a plain Python script + a requirements hint.

Usage:
    python nb_to_scripts.py M009_macrel.ipynb --out src/predict.py

What it does:
  - keeps code cells only
  - comments out Colab-only lines: !pip, %magics, drive.mount, google.colab imports
  - collects every `pip install X` it finds into requirements.hint.txt
  - flags hard-coded /content/ and /drive/ paths so you can replace them
No dependencies: .ipynb is just JSON.
"""
import argparse, json, re, sys
from pathlib import Path

COLAB_PATTERNS = [
    r"^\s*!",                       # shell commands
    r"^\s*%",                       # magics
    r"from google\.colab",
    r"import google\.colab",
    r"drive\.mount\(",
    r"files\.upload\(",
    r"files\.download\(",
]
PIP_RE = re.compile(r"pip3?\s+install\s+(.+)")
PATH_RE = re.compile(r"['\"](/content/[^'\"]*|/gdrive/[^'\"]*|/drive/[^'\"]*)['\"]")


def convert(nb_path: Path, out_path: Path):
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    out_lines, pips, paths = [], [], []
    for i, cell in enumerate(nb.get("cells", [])):
        if cell.get("cell_type") != "code":
            continue
        src = cell.get("source", "")
        src = "".join(src) if isinstance(src, list) else src
        out_lines.append(f"\n# ---- cell {i} ----")
        for line in src.splitlines():
            m = PIP_RE.search(line)
            if m:
                pips += [p for p in m.group(1).split() if not p.startswith("-")]
            for p in PATH_RE.findall(line):
                paths.append((i, p))
            if any(re.search(pat, line) for pat in COLAB_PATTERNS):
                out_lines.append(f"# [COLAB-ONLY] {line}")
            else:
                out_lines.append(line)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(out_lines) + "\n", encoding="utf-8")

    hint = out_path.parent / "requirements.hint.txt"
    hint.write_text("\n".join(dict.fromkeys(pips)) + "\n", encoding="utf-8")

    print(f"script        -> {out_path}")
    print(f"pip installs  -> {hint}  ({len(set(pips))} packages; pin versions before using)")
    if paths:
        print("\nHard-coded Colab paths to replace (use relative paths like data/, weights/):")
        for i, p in paths:
            print(f"  cell {i}: {p}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("notebook", type=Path)
    ap.add_argument("--out", type=Path, default=Path("src/main.py"))
    a = ap.parse_args()
    if not a.notebook.exists():
        sys.exit(f"not found: {a.notebook}")
    convert(a.notebook, a.out)
