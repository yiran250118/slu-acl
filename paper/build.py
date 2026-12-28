"""Build the Overleaf upload ZIP and release its PDF only if main content fits in 8 ACL pages."""
import argparse
import os
from pathlib import Path
import re
import shutil
import subprocess
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile

HERE = Path(__file__).resolve().parent
MAX_MAIN_PAGES = 8


def collect_sources():
    files = []
    for name in ("main.tex", "method.tex", "experiments.tex", "appendix.tex", "references.bib", "acl.sty", "acl_natbib.bst"):
        if (HERE / name).exists():
            files.append(name)
    fig_dir = HERE / "figures"
    if fig_dir.exists():
        for pdf in sorted(fig_dir.glob("*.pdf")):
            files.append(f"figures/{pdf.name}")
    return files


def resolve_binary(name: str, fallback_subdir: str) -> str:
    found = shutil.which(name)
    if found:
        return found
    home = Path.home()
    candidates = list(
        (home / ".cache/codex-runtimes/codex-primary-runtime/dependencies/native" / fallback_subdir).rglob(
            f"{name}.exe" if os.name == "nt" else name
        )
    )
    if candidates:
        return str(candidates[0])
    raise FileNotFoundError(f"Could not find executable '{name}' on PATH or local runtime cache")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--offline", action="store_true", help="Use the existing Tectonic cache")
    args = parser.parse_args()

    tectonic_bin = resolve_binary("tectonic", "tectonic")
    pdfinfo_bin = resolve_binary("pdfinfo", "poppler")
    sources = collect_sources()

    with TemporaryDirectory(dir=HERE) as tmp:
        work = Path(tmp)
        package = work / "acl-draft-overleaf.zip"
        with ZipFile(package, "w", ZIP_DEFLATED) as archive:
            for name in sources:
                archive.write(HERE / name, name)
        source = work / "src"
        with ZipFile(package) as archive:
            archive.extractall(source)

        command = [tectonic_bin, "--keep-logs"]
        if args.offline:
            command.append("--only-cached")
        subprocess.run([*command, "main.tex"], cwd=source, check=True)

        pdf = source / "main.pdf"
        log_text = (source / "main.log").read_text(encoding="utf-8", errors="replace")
        overfull = re.findall(r"Overfull \\hbox.*", log_text)
        undef = re.findall(r"Warning:.*undefined", log_text)
        matches = re.findall(r"ACL-LIMIT-PAGE=(\d+)", log_text)
        if matches:
            main_pages = int(matches[-1]) - 1
        else:
            matches = re.findall(r"ACL-MAIN-PAGES=(\d+)", log_text)
            if not matches:
                raise RuntimeError("main.log did not report numeric ACL-MAIN-PAGES marker at end of Conclusion")
            main_pages = int(matches[-1])
        if not (1 <= main_pages <= MAX_MAIN_PAGES):
            raise RuntimeError(
                f"Main content through Conclusion ends on page {main_pages} (ACL Long Paper limit: {MAX_MAIN_PAGES})."
            )

        info = subprocess.check_output([pdfinfo_bin, str(pdf)], text=True, encoding="utf-8", errors="replace")
        pages = re.search(r"^Pages:\s+(\d+)\s*$", info, re.MULTILINE)
        if pages is None:
            raise RuntimeError("pdfinfo did not report a total page count")
        total_pages = int(pages.group(1))

        pdf.replace(HERE / "acl-draft.pdf")
        package.replace(HERE / package.name)
        print(
            f"Built Overleaf ZIP and PDF: {main_pages}/{MAX_MAIN_PAGES} main content pages, "
            f"{total_pages} total pages | Overfull hboxes: {len(overfull)} | Undefined warnings: {len(undef)}"
        )
        for line in overfull[:10]:
            print("  OVERFULL:", line)


if __name__ == "__main__":
    main()
