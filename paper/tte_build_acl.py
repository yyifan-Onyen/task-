"""Build the ACL manuscript from an isolated copy of the exact Overleaf payload."""

import argparse
import os
import re
import shutil
import subprocess
import tempfile
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

HERE = Path(__file__).resolve().parent
SOURCES = HERE / "tte_acl"
FIGURES = ("allocation", "agent-gaps", "win-counts", "edit-types")
ROW_FILES = ("agents", "budgets", "pairs", "prediction", "selection", "strategies")


def files():
    names = (
        "README.md",
        "main.tex",
        "references.bib",
        "acl.sty",
        "acl_natbib.bst",
        *(f"{stem}.pdf" for stem in FIGURES),
        *(f"rows-{stem}.tex" for stem in ROW_FILES),
    )
    for name in names:
        path = SOURCES / name
        if not path.is_file() or path.is_symlink():
            raise FileNotFoundError(path)
        yield path


def pack(out):
    with ZipFile(out, "w") as archive:
        for path in files():
            item = ZipInfo(path.name, date_time=(2026, 12, 31, 0, 0, 0))
            item.create_system = 3
            item.external_attr = 0o100644 << 16
            archive.writestr(item, path.read_bytes(), compress_type=ZIP_DEFLATED, compresslevel=8)


def compile_acl(where):
    env = dict(os.environ, SOURCE_DATE_EPOCH="1798675200", FORCE_SOURCE_DATE="1")

    def run(*cmd):
        status = subprocess.run(cmd, cwd=where, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        output = status.stdout.decode("utf-8", errors="replace")
        if status.returncode or (cmd[0] == "bibtex" and "Warning--" in output):
            raise RuntimeError(output[-2400:])

    latex = ("pdflatex", "-halt-on-error", "-interaction=nonstopmode", "-no-shell-escape", "main.tex")
    run(*latex)
    run("bibtex", "main")
    old = None
    for _ in range(6):
        run(*latex)
        aux = (where / "main.aux").read_bytes()
        log = (where / "main.log").read_text(errors="replace")
        # A stale lineno auxiliary file can place a number on top of a column.
        if old == aux and "Warning:" not in log and "Overfull" not in log:
            return where / "main.pdf"
        old = aux
    raise RuntimeError(
        "Unstable LaTeX output\n"
        + "\n".join(line for line in log.splitlines() if re.search(r"Warning|undefined|Overfull", line))
    )


def verify(pdf):
    import pymupdf

    with pymupdf.open(pdf) as doc:
        pages = [p.get_text() for p in doc]
        assert "Limitations" in "".join(pages[:8])
        assert "References" in "".join(pages) and all("??" not in p for p in pages)
        # Unmapped CMEX glyphs can look correct but copy as control characters or P/X.
        assert all(not re.search(r"[\x00-\x08\x0b\x0c\x0e-\x1f\ufffd]", p) for p in pages)
        assert "".join(pages).count("∑") >= 3
        assert not doc.metadata.get("author")
        assert all(not p.get_images() for p in doc), "Use vector figures"
        assert not any(t[2] == "Type3" for p in doc for t in p.get_fonts())
        numbers = []
        for p in doc:
            for block in p.get_text("dict")["blocks"]:
                for line in block.get("lines", []):
                    for span in line["spans"]:
                        s = span["text"].strip()
                        if span["font"] == "CMEX10":
                            assert not set(s) - set("∑ ()"), s
                        if re.fullmatch(r"[0-9]{3,4}", s) and re.search(
                            "Helvetica|NimbusSan", span["font"]
                        ):
                            x0, _, x1, _ = span["bbox"]
                            assert x1 < 60 or x0 > 535, (p.number + 1, s)
                            numbers.append(int(s))
        if numbers:
            assert sorted(numbers) == list(range(1, max(numbers) + 1))
        print(len(pages), "pages,", len(numbers), "numbered lines,", len(doc.get_toc()), "outline entries")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--overleaf", type=Path, help="Also write the verified source ZIP")
    args = parser.parse_args()
    if args.overleaf and args.overleaf.suffix.lower() != ".zip":
        parser.error("--overleaf must have the .zip extension")
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        bundle = tmp / "source.zip"
        pack(bundle)
        where = tmp / "overleaf"
        with ZipFile(bundle) as archive:
            assert archive.testzip() is None
            assert set(archive.namelist()) == {p.name for p in files()}
            archive.extractall(where)
        pdf = compile_acl(where)
        verify(pdf)
        shutil.copyfile(pdf, HERE / "TTE-ACL.pdf")
        if args.overleaf:
            args.overleaf.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(bundle, args.overleaf)
            print("Verified", args.overleaf, "with", len(list(files())), "source files")


if __name__ == "__main__":
    main()
