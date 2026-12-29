"""Write MANIFEST.csv: SHA-256, size and origin of every file that the article depends on.

Origin is derived from the folder: results_paper/authors_windows11 and results_paper/logs were produced on the authors'
Windows machine, results_paper/sandbox_linux on a Linux container (see results_paper/PROVENANCE.md).  Re-run after replacing any
frozen file, before tagging a release.

Usage: python scripts/make_manifest.py
"""
import csv
import hashlib
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ORIGIN = {
    "results_paper/authors_windows11": "authors_windows11",
    "results_paper/logs": "authors_windows11",
    "results_paper/sandbox_linux": "linux_container",
    "results_supplementary/authors_windows11": "authors_windows11",
    "config": "generated_by_scripts/export_predicate_from_corpus.py",
    "corpus": "authors",
}


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


rows = []
for folder, origin in ORIGIN.items():
    base = os.path.join(ROOT, folder)
    for dirpath, _, files in os.walk(base):
        for name in sorted(files):
            if name.endswith(".pyc") or name == "__pycache__":
                continue
            p = os.path.join(dirpath, name)
            rel = os.path.relpath(p, ROOT).replace(os.sep, "/")
            rows.append((rel, sha256(p), os.path.getsize(p), origin))
rows.sort()
with open(os.path.join(ROOT, "MANIFEST.csv"), "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f, lineterminator="\n")
    w.writerow(["path", "sha256", "bytes", "origin"])
    w.writerows(rows)
print(f"MANIFEST.csv written ({len(rows)} files)")
