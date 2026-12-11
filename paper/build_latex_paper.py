"""Build the paper from paper/main.tex.

Usage (from the repository root):
    python paper/build_latex_paper.py

Steps:
  1. regenerate the LaTeX tables from the result files (scripts/make_paper_tables.py);
  2. compile main.tex into paper/final_paper.pdf (needs pdflatex and bibtex);
  3. convert main.tex into paper/final_paper.docx and paper/manuscript.md (needs pandoc).

Steps 2 and 3 are skipped with a message when the tools are not installed.
"""
import re
import shutil
import subprocess
import sys
from pathlib import Path

PAPER = Path(__file__).resolve().parent
ROOT = PAPER.parent
TITLE = "Is RGB Confidence Enough? Deciding When Sentinel-2 Multispectral Bands Are Worth Requesting"
AUTHORS = ["Maria Dalia Mociar", "Alexia-Ioana Herlea"]
TEMP_SUFFIXES = (".aux", ".bbl", ".blg", ".log", ".out", ".fls", ".fdb_latexmk")


def run(cmd, cwd=PAPER):
    print("$", " ".join(cmd))
    result = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True)
    if result.returncode != 0:
        print(result.stdout[-3000:], result.stderr[-3000:], sep="\n")
        sys.exit(f"command failed: {' '.join(cmd)}")


def make_tables():
    sys.path.insert(0, str(ROOT / "scripts"))
    import make_paper_tables
    for name in dir(make_paper_tables):
        if name.startswith("table_"):
            getattr(make_paper_tables, name)()


def compile_pdf():
    if not (shutil.which("pdflatex") and shutil.which("bibtex")):
        print("pdflatex/bibtex not found: skipping the PDF (compile main.tex on Overleaf instead).")
        return False
    run(["pdflatex", "-interaction=nonstopmode", "-halt-on-error", "main.tex"])
    run(["bibtex", "main"])
    for _ in range(2):
        run(["pdflatex", "-interaction=nonstopmode", "-halt-on-error", "main.tex"])
    shutil.copyfile(PAPER / "main.pdf", PAPER / "final_paper.pdf")
    print("wrote paper/final_paper.pdf")
    return True


def pipeline_png():
    """Render the TikZ pipeline figure of main.tex to figures/fig1_pipeline.png for the Word/Markdown copies."""
    target = PAPER / "figures" / "fig1_pipeline.png"
    if not (shutil.which("pdflatex") and shutil.which("pdftoppm")):
        return target
    text = (PAPER / "main.tex").read_text(encoding="utf-8")
    preamble = "\n".join(line for line in text.splitlines()
                         if line.startswith(("\\usepackage{tikz}", "\\usetikzlibrary", "\\usepackage{amsmath")))
    tikz = re.search(r"\\begin\{tikzpicture\}.*?\\end\{tikzpicture\}", text, re.S).group(0)
    src = f"\\documentclass[border=4pt]{{standalone}}\n{preamble}\n\\usepackage{{mathptmx}}\n\\begin{{document}}\n{tikz}\n\\end{{document}}\n"
    (PAPER / "_fig1.tex").write_text(src, encoding="utf-8")
    run(["pdflatex", "-interaction=nonstopmode", "_fig1.tex"])
    run(["pdftoppm", "-png", "-r", "300", "-singlefile", "_fig1.pdf", str(target.with_suffix(""))])
    for f in PAPER.glob("_fig1.*"):
        f.unlink()
    return target


def pandoc_source():
    """main.tex with numbered references, numeric citations and an inline reference list, for pandoc."""
    text = (PAPER / "main.tex").read_text(encoding="utf-8")
    aux = (PAPER / "main.aux").read_text(encoding="utf-8")
    labels = dict(re.findall(r"\\newlabel\{([^}]+)\}\{\{([^}]*)\}", aux))
    numbers = dict(re.findall(r"\\bibcite\{([^}]+)\}\{(\d+)\}", aux))

    text = re.sub(r"\\begin\{tikzpicture\}.*?\\end\{tikzpicture\}",
                  lambda m: "\\includegraphics[width=\\columnwidth]{figures/fig1_pipeline.png}", text, flags=re.S)
    text = re.sub(r"\\eqref\{([^}]+)\}", lambda m: f"({labels[m.group(1)]})", text)
    text = re.sub(r"\\ref\{([^}]+)\}", lambda m: labels[m.group(1)], text)
    text = re.sub(r"~?\\cite\{([^}]+)\}",
                  lambda m: " [" + ", ".join(numbers[k.strip()] for k in m.group(1).split(",")) + "]", text)

    bbl = (PAPER / "main.bbl").read_text(encoding="utf-8")
    items = re.split(r"\\bibitem\{([^}]+)\}", bbl.split("\\end{thebibliography}")[0])[1:]
    refs = "\n\n".join(f"[{numbers[key]}] {body.strip()}" for key, body in zip(items[0::2], items[1::2]))
    refs = refs.replace("\\newblock", "")
    text = re.sub(r"\\bibliographystyle\{[^}]*\}\s*\\bibliography\{[^}]*\}",
                  lambda m: "\\section*{References}\n" + refs, text)
    # drop the custom title block: title and authors are passed to pandoc as metadata
    text = re.sub(r"\\twocolumn\[\{.*?\}\]", "", text, count=1, flags=re.S)
    return text


def convert():
    if not shutil.which("pandoc"):
        print("pandoc not found: skipping the Word and Markdown versions.")
        return
    (PAPER / "_pandoc.tex").write_text(pandoc_source(), encoding="utf-8")
    meta = ["-M", f"title={TITLE}"] + [a for name in AUTHORS for a in ("-M", f"author={name}")]
    try:
        run(["pandoc", "_pandoc.tex", "-s", "-t", "gfm", *meta, "-o", "manuscript.md"])
        run(["pandoc", "_pandoc.tex", "-s", *meta, "-o", "final_paper.docx"])
    finally:
        (PAPER / "_pandoc.tex").unlink()
    print("wrote paper/manuscript.md and paper/final_paper.docx")


def clean():
    for suffix in TEMP_SUFFIXES:
        f = PAPER / f"main{suffix}"
        if f.exists():
            f.unlink()
    if (PAPER / "main.pdf").exists():
        (PAPER / "main.pdf").unlink()


if __name__ == "__main__":
    make_tables()
    if compile_pdf():
        pipeline_png()
        convert()
    else:
        print("The Word and Markdown versions need the compiled main.aux/main.bbl, so they were skipped too.")
    clean()
