"""Plot saved Validation scores with PGFPlots; no training or re-scoring.

Run from any directory. Requires XeLaTeX (PGFPlots) and Poppler pdftoppm.
Example: python tools/plot_caption_curves.py --tex-bin /path/to/tex/bin
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tex-bin", type=Path, default=None)
    args = parser.parse_args()
    report = Path(__file__).resolve().parents[1]
    root = report.parents[2]
    source = root / "docs/experiments/midterm-20261202/evidence/03_Task1_Image_Captioning/artifacts/required-20261125-accelerated"
    build = report / "build/plots"
    figures = report / "figures"
    build.mkdir(parents=True, exist_ok=True)
    figures.mkdir(parents=True, exist_ok=True)
    coordinates = {}
    best = {}
    for family in ("a", "b"):
        path = source / f"caption-{family}/epochs.jsonl"
        rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
        coordinates[family] = " ".join(f"({r['epoch']},{r['selection']:.12f})" for r in rows)
        best[family] = max(rows, key=lambda r: r["selection"])
        print(f"caption-{family}: sha256={hashlib.sha256(path.read_bytes()).hexdigest()} best_epoch={best[family]['epoch']} score={best[family]['selection']:.9f}")
    template = r"""\documentclass[tikz,border=5pt]{standalone}
\usepackage{pgfplots}
\pgfplotsset{compat=1.18}
\begin{document}
\begin{tikzpicture}
\begin{axis}[
 width=14.8cm,height=6.6cm,
 xlabel={Epoch},ylabel={Validation CIDEr-D (raw scorer scale)},
 xmin=1,xmax=30,ymin=0.05,ymax=0.36,
 xtick={1,5,10,15,20,25,30},ytick={0.05,0.10,0.15,0.20,0.25,0.30,0.35},
 grid=major,grid style={gray!16},
 tick label style={font=\small},label style={font=\small},
 legend style={at={(0.98,0.03)},anchor=south east,draw=gray!35,font=\small},
 clip=false]
\addplot[blue!65!black,thick,mark=*,mark size=1.4pt] coordinates {@@A@@};
\addlegendentry{Caption A}
\addplot[orange!90!black,thick,mark=square*,mark size=1.4pt] coordinates {@@B@@};
\addlegendentry{Caption B}
\draw[gray!70,dashed] (axis cs:12.5,0.05) -- (axis cs:12.5,0.348);
\node[font=\scriptsize,anchor=north,align=center,fill=white,inner sep=2pt] at (axis cs:12.5,0.355) {A loader change\\0 to 4 workers};
\node[font=\scriptsize,anchor=south,blue!65!black] at (axis cs:@@AE@@,@@AS@@) {Best A: epoch @@AE@@};
\node[font=\scriptsize,anchor=south,orange!90!black] at (axis cs:@@BE@@,@@BS@@) {Best B: epoch @@BE@@};
\end{axis}
\end{tikzpicture}
\end{document}
"""
    for key, value in {
        "@@A@@": coordinates["a"], "@@B@@": coordinates["b"],
        "@@AE@@": str(best["a"]["epoch"]), "@@AS@@": str(best["a"]["selection"]),
        "@@BE@@": str(best["b"]["epoch"]), "@@BS@@": str(best["b"]["selection"]),
    }.items():
        template = template.replace(key, value)
    tex = build / "caption_validation.tex"
    tex.write_text(template, encoding="utf-8")
    tex_bin = args.tex_bin or (Path(os.environ["TEX_BIN"]) if os.environ.get("TEX_BIN") else None)
    executable = str(tex_bin / ("xelatex.exe" if os.name == "nt" else "xelatex")) if tex_bin else shutil.which("xelatex")
    if not executable:
        raise SystemExit("XeLaTeX not found; pass --tex-bin or set TEX_BIN.")
    result = subprocess.run([executable, "-interaction=nonstopmode", "-halt-on-error", tex.name], cwd=build, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    (build / "build.log").write_bytes(result.stdout)
    result.check_returncode()
    shutil.copyfile(build / "caption_validation.pdf", figures / "caption_validation.pdf")
    renderer = shutil.which("pdftoppm")
    if not renderer:
        raise SystemExit("PDF written; pdftoppm is required to generate its PNG preview.")
    subprocess.run([renderer, "-png", "-singlefile", "-r", "160", str(figures / "caption_validation.pdf"), str(figures / "caption_validation")], check=True)
    print("Created figures/caption_validation.pdf and .png")


if __name__ == "__main__":
    main()
