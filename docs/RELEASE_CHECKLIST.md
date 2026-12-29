# Release checklist: GitHub and Zenodo

Zenodo archives a GitHub release automatically, gives it a DOI, and also keeps a *concept DOI* that always points to the latest
version. Do the steps in this order.

## 1. Before you push

- [ ] Replace every placeholder in `LICENSE` (copyright holder), `CITATION.cff` (authors, repository URL, release date),
      `.zenodo.json` (creators, affiliation), `README.md` (badge URLs) and `CHANGELOG.md` (date). Search for `[` and `YYYY`.
- [ ] Confirm the licence is the one you want (MIT is a default, not a decision made for you).
- [ ] **Replace `results_paper/sandbox_linux/` with your own run of scripts 07 and 08** (`bash run_all.sh` or `run_all.bat`, then copy
      `results/07_*.csv`, `results/08_*.csv` and `logs/08_kirke.log`), update `results_paper/PROVENANCE.md`, and run
      `python scripts/make_manifest.py`. If numbers changed, rebuild the manuscript with the updated files.
- [ ] `pytest -q` passes; one full `run_all` completes on a clean clone.
- [ ] Decide whether to publish the manuscript source. This repository deliberately contains no manuscript text.
- [ ] No private data or credentials in the tree (`git status`, `git ls-files`).

## 2. Create the GitHub repository and push

```bash
git init
git add -A
git commit -m "Initial commit: code, corpus, frozen results"
git branch -M main
git remote add origin https://github.com/[GITHUB-USER]/tihai-grover-benchmark.git
git push -u origin main
```

Check that the *tests* workflow turns green on GitHub (Actions tab).

## 3. Connect Zenodo (once, before the release)

1. Log in to <https://zenodo.org> with your GitHub account.
2. Account menu -> **GitHub** -> sync, then switch **ON** the toggle for `tihai-grover-benchmark`.
   (Releases made before the toggle is on are not archived.)

## 4. Tag and release

```bash
git tag -a v1.0.0 -m "v1.0.0: code and frozen results for the associated article"
git push origin v1.0.0
```

On GitHub: **Releases -> Draft a new release**, choose `v1.0.0`, add notes from `CHANGELOG.md`, **Publish release**.
Zenodo picks it up within minutes and reads metadata from `.zenodo.json` (which takes precedence over `CITATION.cff`).

## 5. After the release

- [ ] Open the Zenodo record, check title, authors, licence and files, and copy the DOI.
- [ ] Put the DOI badge in `README.md`, and the **concept DOI** (or the version DOI) in the article's Data and Code availability
      statements. Commit the README change (it is not part of the archived tag; that is normal).
- [ ] Add the article DOI to the Zenodo record as a related identifier (*is supplement to*) when it is available.

## 6. Later versions

Bump `version` in `CITATION.cff` and `.zenodo.json`, add a `CHANGELOG.md` entry, tag `v1.0.1` (or `v1.1.0`), push the tag, and
publish a release. Zenodo creates a new version DOI under the same concept DOI. Never move or delete a published tag: Zenodo
metadata is read at release time, so changes to `.zenodo.json` take effect only in the next release.
