# Contributing to LitData

Full reference: `CONTRIBUTING.md`. Repo contributor summary: root `CLAUDE.md` and `.claude/rules/`.

## Environment setup

Requires Python ≥ 3.10, `make`, and the Rust stable toolchain (`rustup`, with `rustfmt` and `clippy` components) to compile `rust/litdata-rs/`. LitData uses `uv` for installs and `maturin` for building the mixed Python/Rust package.

Optional — install the LitData agent skill in another checkout/tooling:

```bash
npx skills add Lightning-AI/litData
```

On **Lightning Studio**, the checkout often lives under `/teamspace/studios/this_studio/…`, with datasets attached as `/teamspace/s3_connections/…`. See [lightning-studio.md](lightning-studio.md) before assuming paths are plain local disks.

```bash
make setup            # install-dependencies + install-pre-commit (recommended one-shot)
maturin develop --release  # build and install litdata._litdata_rs into the active venv
```

Or manually:

```bash
uv pip install -e ".[extras]" -r requirements/test.txt "maturin>=1.7,<2.0"
maturin develop --release
pre-commit install
```

The package uses `src/` layout with a Maturin mixed Python/Rust build (`pyproject.toml`, bundling `litdata._litdata_rs` from `rust/litdata-rs/`). CLI entry point: `litdata.__main__:app`.

## Design principles (honor when writing code)

LitData is used by researchers, not just engineers:

- **"One less thing to remember."** Simplify the API; minimize what the user must track.
- **No abstractions on top of pure PyTorch.**
- **Simple, readable internal code** over clever tricks.
- **Backward-compatible APIs** with clear deprecation warnings.
- **Thorough tests** — valued even more than features. Reproduce a bug as a failing test, then fix.

## Branch & PR conventions

- Branch off `main` (never work on `main` directly). Name: `<type>/<issue-id>_<short-name>`, type ∈ `bugfix|feature|docs|tests`.
- Features: open a GitHub issue first. Ask "is this NECESSARY?" — LitData rejects PRs that only add engineering complexity.
- Link the issue in the PR; update/add tests and docs. Use `[wip]` / `[blocked by #N]` title tags when relevant.
- Output uses f-strings, except logging which stays lazy `%`-style: `logging.info("Hello %s!", name)`.
- Changelog: `src/litdata/CHANGELOG.md` (exempt from the large-file pre-commit hook).

## Before you push — run these locally

```bash
pre-commit run --all-files                              # lint + format + all hooks
ruff check .                                            # add --fix to auto-fix
ruff format --check .
mypy                                                    # files=["src"], disallow_untyped_defs=true
python3 .github/scripts/torch_support.py check          # validates .github/torch-support.json & README
pytest tests/path/test_x.py::test_name -v --capture=no  # see testing.md
```

## Style rules enforced (`pyproject.toml [tool.ruff]`)

- `line-length = 120`, `target-version = "py310"`.
- Rule sets: `E, F, W`, `S` (bandit), `UP` (pyupgrade), `I` (isort), `C4`, `D` (pydocstyle, **Google convention**), `PT`, `RET`, `SIM`, `NPY201`, `RUF100`. Max mccabe complexity 10.
- `assert` allowed (`S101` ignored). Docstring rules `D1xx` relaxed in `src/**`, `tests/**`, `examples/**`.
- `src/litdata/debugger.py` and `utilities/_pytree.py` fully excluded from ruff; several files excluded from mypy (`[tool.mypy] exclude`).
- New public code needs type annotations (`disallow_untyped_defs`).

## CI a PR must pass (`.github/workflows/`)

**`ci-testing.yml`** — job `pytester` (matrix, `fail-fast: false`):

- OS: `ubuntu-24.04`, `macos-26`, `windows-2025`. Python: `3.10–3.14` (see `.github/workflows/ci-testing.yml` for OS/torch combinations driven by `.github/torch-support.json`).
- Installs Rust + `maturin develop --release`, then runs one xdist pass: `pytest tests -n 4 --cov=litdata --durations=25 --timeout=120 --timeout-method=thread --capture=no --verbose` (`-n 2` on macOS).
- FFmpeg installed for video tests; `UV_TORCH_BACKEND=cpu`.
- `testing-guardian` job is the required gate — fails the PR if any leg fails.

**`ci-rust.yml`** — Rust engine & cross-platform wheel suite (path-triggered on `rust/litdata-rs/**`, LDV2/streaming/CLI modules, `pyproject.toml`, and requirements):

- `rust-checks`: `cargo fmt --check`, `cargo clippy --all-targets -- -D warnings` (pure Rust and `--features python`), and `cargo test`.
- `build-linux-wheels` / `test-linux-wheels` / `test-linux-aarch64-wheels`: manylinux `2_28` wheels across `x86_64` and `aarch64` for CPython `3.10–3.14` and free-threaded `3.14t`, plus full Rust parity & v2 pytest suites (`LITDATA_USE_RUST=1` and `LITDATA_USE_RUST=0`).
- `build-and-test-native`: native macOS arm64 and Windows x64 wheels and tests.

**`ci-checks.yml`** — runs local `_check-package.yml` (`build-sdist`, `check-wheel` across `ubuntu-24.04`, `macos-26`, `windows-2025` verifying CLI help, lazy no-torch `litdata repo --help`, `.pyi`/`.cpp` wheel assets, sdist rebuild, and required gate `check-package / pkg-guardian`) alongside reusable Lightning workflows (`check-typing` mypy, `check-schema`, `check-docs`, `check-md-links`).

**pre-commit.ci** runs hooks on the PR and auto-fixes: `ruff`, `ruff-format`, `codespell`, `mdformat` (`mdformat-gfm`, `mdformat_frontmatter`, `--number`), `prettier` (`json`/`yml`/`yaml`/`toml`), `pyproject-fmt`, `validate-pyproject`, large-file guard (`--maxkb=350`).

## Adding examples / docs

- Runnable examples → `examples/` (modality recipes in `examples/modality/`). Keep minimal; use public or synthetic data. Do not name a file `numpy.py` (it shadows the `numpy` package — use `numpy_array.py`).
- `README.md` is the primary narrative doc; feature sections are `<details>` blocks. `README.md` is exempt from `mdformat`/`trailing-whitespace` hooks, but must keep `<!-- torch-support -->` compliant (`torch_support.py check`) and preserve `<a id="...">` anchors.
- Sphinx docs build from `docs/source` (`make docs`), converting `README.md` via `pypandoc`.
