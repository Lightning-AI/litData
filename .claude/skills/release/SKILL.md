---
name: release
description: Cut and verify a new PyPI release of LitData (version bump, changelog, sdist/wheel validation, PR, GitHub Release OIDC publish).
disable-model-invocation: true
---

# Release LitData to PyPI

Invoke explicitly as `/release <X.Y.Z>`. Do not run automatically.

## 1. Pre-flight

1. Fetch and inspect changes since the last release tag:
   ```bash
   git fetch origin main --tags
   git log $(git describe --tags --abbrev=0 origin/main)..origin/main --oneline
   ```
2. Check current version in `src/litdata/__about__.py` and top entry of `src/litdata/CHANGELOG.md`.
3. Create a clean release branch off `origin/main`:
   ```bash
   git checkout -b chore/bump-<X.Y.Z> origin/main
   ```

## 2. Bump version & changelog

1. Update `__version__ = "<X.Y.Z>"` in `src/litdata/__about__.py` AND `version = "<X.Y.Z>"` in `rust/litdata-rs/Cargo.toml` (refresh `rust/litdata-rs/Cargo.lock` via `cargo update --manifest-path rust/litdata-rs/Cargo.toml -p litdata-rs`).
2. Add a dated `## [<X.Y.Z>] - YYYY-MM-DD` section at the top of `src/litdata/CHANGELOG.md` summarizing user-visible `Added`, `Changed`, `Fixed`, and `Security` entries from `git log` (with PR links), plus update the bottom comparison links.
3. Verify `python3 .github/scripts/torch_support.py check` passes.

## 3. Validate build artifacts locally

Build both sdist and wheel with `maturin` and validate PyPI metadata before pushing:

```bash
rm -rf dist build
maturin sdist -o dist
maturin build --release -o dist
twine check dist/* --strict
python -c "import glob, pkginfo; [print(p, pkginfo.Wheel(p).version if p.endswith('.whl') else pkginfo.SDist(p).version) for p in sorted(glob.glob('dist/*'))]"
```

Confirm both sdist and wheel parse cleanly with the exact new version and `twine check` exits 0 with no warnings.

## 4. PR, CI, and GitHub Release

1. Run `pre-commit run --files src/litdata/__about__.py src/litdata/CHANGELOG.md` (or `ruff check .`).
2. Commit, push the branch, and open a PR against `main`. Wait for **all** required CI checks (`testing-guardian`, `check-package`, `check-typing`, `check-docs`, `check-md-links`, `pre-commit.ci`) to pass and merge the PR.
3. Pull merged `origin/main` and publish a GitHub Release tagged `v<X.Y.Z>` targeting the merged commit (this triggers `.github/workflows/release-pypi.yml` via PyPI OIDC Trusted Publishing):
   ```bash
   gh release create v<X.Y.Z> --target main --title "Release v<X.Y.Z>" --notes "<release notes>"
   ```
4. Watch the publish workflow until green and verify the new version is live on PyPI:
   ```bash
   gh run list --workflow=release-pypi.yml --limit 3
   pip index versions litdata
   ```
