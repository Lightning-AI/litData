---
paths:
  - "README.md"
  - "pyproject.toml"
  - "requirements.txt"
  - "src/litdata/__about__.py"
  - "src/litdata/CHANGELOG.md"
  - ".github/torch-support.json"
  - ".claude/**"
---

# Docs, Markdown, and Packaging rules

- **`README.md` `<!-- torch-support -->` guard:** The paragraph immediately following `<!-- torch-support -->` must contain **exact** two bold `**MAJOR.MINOR**` versions matching `.github/torch-support.json` (`latest` and `previous`). Always verify with `python3 .github/scripts/torch_support.py check`.
- **`README.md` anchors & Sphinx:** Preserve all `<a id="...">` anchors referenced by docs, `docs/source/index.rst`, and `.claude/skills/litdata/`. Sphinx converts `README.md` to RST via `pypandoc` (`docs/source/conf.py`), so keep HTML clean and code blocks balanced.
- **Formatting & link checks:** `README.md` and `src/litdata/CHANGELOG.md` are excluded from `mdformat` (and `README.md` from `trailing-whitespace`), but **all other `.md` files** (including `CLAUDE.md` and `.claude/**/*.md`) must pass `mdformat --number` with `mdformat-gfm` and `mdformat_frontmatter`. Every `.md` file must pass `codespell` and `.github/workflows/ci-checks.yml`'s `check-md-links`.
- **Code snippets in docs & skills:** Verify every symbol and keyword argument against `src/litdata/` before writing examples — never invent method names or kwargs.
- **Packaging sanity:** Before cutting a release, verify `python -m build`, `twine check dist/* --strict`, and `pkginfo` metadata parsing (`Metadata-Version` / `License-Expression` compatibility with PyPI & twine).
