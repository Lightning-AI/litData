# LitData contributor instructions

`src/`-layout Python package (`package_dir={"": "src"}`, Python >= 3.10). Install editable with `make setup` (or `uv pip install -e ".[extras]" -r requirements/test.txt`).

## Verification commands

```bash
# Fast inner loop (single test)
pytest tests/streaming/test_dataset.py::test_name -v --capture=no

# Full CI test command (do NOT use `make test` — its `--flake8` flags are stale)
pytest tests -n 4 --cov=litdata --durations=0 --timeout=120 --capture=no --verbose

# Lint, format, types, policy
ruff check .
ruff format --check .
mypy
python3 .github/scripts/torch_support.py check
pre-commit run --all-files
```

## Non-obvious repo invariants

- **No `RunIf` helper:** `CONTRIBUTING.md` mentions `@RunIf`, which does not exist here. Gate optional-dep/OS tests with `pytest.mark.skipif` and `_*_AVAILABLE` constants from `litdata.constants` (or `is_iceoryx2_available()` from `litdata.streaming.ipc_iceoryx2`).
- **Pytest strictness (`pyproject.toml`):** `addopts` runs `--doctest-modules` (broken docstring examples fail CI), `FutureWarning` is a hard error, and `xfail_strict = true`.
- **Thread & cache hygiene (`tests/conftest.py`):** Autouse `_thread_police` fails tests that leak non-daemon threads; autouse `isolated_cache_dirs` redirects `LITDATA_CACHE_DIR` / `DATA_OPTIMIZER_*` per test (delete those env vars with `monkeypatch.delenv` to test defaults).
- **Security defaults:** `StreamingDataset(..., allow_pickle=False)` is the default — never enable pickle implicitly. Cache/chunk paths must stay confined inside the dataset/cache root (`os.path.realpath` prefix checks).
- **README & Markdown checks:** `README.md` contains a `<!-- torch-support -->` paragraph validated by `.github/scripts/torch_support.py check` (must hold exactly two bold `**MAJOR.MINOR**` values matching `.github/torch-support.json`). Sphinx also converts `README.md` via `pypandoc` (`docs/source/conf.py`). All other `.md` files (except `src/litdata/CHANGELOG.md`) are formatted by `mdformat --number` (`mdformat-gfm`, `mdformat_frontmatter`), and all `.md` files are checked by `codespell` and `markdown-link-check`.
- **Logging & style:** Use f-strings in general code, lazy `%`-style in `logging.*` calls, Google docstrings, and full type annotations on new public code (`disallow_untyped_defs = true`).

## Where deeper guidance lives

- Path-scoped invariants load automatically from `.claude/rules/` (`streaming.md`, `tests.md`, `packaging.md`).
- User-facing & architecture reference skill: `.claude/skills/litdata/SKILL.md` (also distributed externally via `npx skills add Lightning-AI/litData`).
- Release workflow (manual invocation only): `/release` (`.claude/skills/release/SKILL.md`).
- Read-only PR/diff review subagent: `.claude/agents/reviewer.md`.
