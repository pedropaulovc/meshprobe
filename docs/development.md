# Development guide

## Prerequisites

MeshProbe targets Python 3.12 or newer (3.12, 3.13, and 3.14 are tested in CI) and uses `uv` for environment and lockfile management.

The full Blender integration and golden test suites require Blender 5.2 or newer on `PATH` (Blender 5.2.0 LTS matches CI and the pinned evaluation manifests). Every Blender test module checks `shutil.which("blender")` and fixture builders invoke `blender` directly, so setting `MESHPROBE_BLENDER` without `blender` on `PATH` causes those tests to skip. Blender 4.2 LTS is only for the dedicated compatibility test below.

- Linux: install Blender 5.2.0 from the [official Blender release](https://download.blender.org/release/Blender5.2/) and put `blender` on `PATH`. On headless Linux machines without a GPU, install `libegl1` and run with `GALLIUM_DRIVER=llvmpipe LIBGL_ALWAYS_SOFTWARE=1`.
- Windows: install Blender 5.2.0 via the official MSI (adding its folder to `PATH`) or from an elevated PowerShell prompt with:

```powershell
choco install blender --version=5.2.0 --yes
```

On Linux, sandbox tests require Bubblewrap with unprivileged user namespaces enabled; Windows uses built-in AppContainer profiles and Job Objects. See [Sandbox setup](qualification.md#sandbox-setup) for platform instructions.

## Local setup

Install the locked environment with all development dependencies:

```bash
uv sync --locked --all-groups
uv run meshprobe schema
```

## Running tests and checks

Run the unit suite (fast, no Blender required):

```bash
uv run pytest tests/unit
```

Run the full test suite (parallelized with `pytest-xdist`; Blender integration and golden tests skip automatically if `blender` is not on `PATH`):

```bash
uv run pytest -n auto
```

Test suites live under `tests/`:

- `tests/unit/`: CLI, protocol, workspace, daemon, client, selector, camera math, and eval unit tests.
- `tests/property/`: Hypothesis property tests for camera math.
- `tests/integration/`: live Blender import, rendering, replay, and Windows Blender discovery tests.
- `tests/golden/`: deterministic color and component-mask render regression tests.
- `tests/safety/`: source-file immutability checks.

To run the Blender 4.2 software-compatibility test against a Blender 4.2 binary on `PATH`:

```bash
MESHPROBE_TEST_BLENDER_42=1 uv run pytest \
  tests/integration/test_blender_import.py -k blender_4_2_software_compatibility
```

Run the formatting, linting, and static typing checks enforced in CI:

```bash
uv run ruff format --check .
uv run ruff check .
uv run mypy src tests
```

For local whitespace verification before committing, also run `git diff --check`.

Coverage is configured in `pyproject.toml` with branch coverage and a 90% minimum (`fail_under = 90`):

```bash
uv run pytest -n auto --cov
```

To verify that the built wheel installs cleanly outside the checkout (matching the CI wheel check):

```bash
uv build --wheel --out-dir /tmp/meshprobe-wheel
uv venv --python 3.12 /tmp/meshprobe-clean
uv pip install --python /tmp/meshprobe-clean/bin/python /tmp/meshprobe-wheel/meshprobe-*.whl
/tmp/meshprobe-clean/bin/meshprobe --help
```

## CI test shards and timing profiles

CI splits the Linux and Windows Blender suites across two shards using `pytest-split` and the timing profiles in `ci/test-durations/linux.json` and `ci/test-durations/windows.json`.

Verify that a duration profile forms a disjoint, complete partition of the collected tests:

```bash
uv run python tools/validate_test_shards.py ci/test-durations/linux.json
```

Convert pytest JUnit XML output into a refreshed duration profile (pass XML from a full unsharded run such as `uv run pytest -n auto --junitxml=junit.xml`, or merged JUnit XML, because the script reads a single file and overwrites the target JSON):

```bash
uv run python tools/junit_to_pytest_durations.py path/to/junit.xml ci/test-durations/linux.json
```

## Runtime pins and tier manifests

Tier manifests under `evals/manifests/` (both `evals/manifests/public/*.json` and `evals/manifests/private/private.json`) are generated integrity records and must not be hand-edited.

- Documentation-only edits do not change the runtime hash (`meshprobe_sha256`).
- `tests/unit/test_eval_tiers.py` checks `runtime.meshprobe_version` (from `pyproject.toml`), `runtime.meshprobe_sha256`, and `runtime.importer_sha256` across all five committed manifests.
- Runtime source hashes canonicalize CRLF to LF so pins stay portable across Linux and Windows checkouts.

When runtime code, package version, or corpus generators change, rebuild affected corpora under new version labels, regenerate the four public manifests with `meshprobe eval pin`, and regenerate `evals/manifests/private/private.json` with `meshprobe eval pin --private` against the held-out private corpus. See [Qualification benchmarks](qualification.md) for the full build, pin, and clean-install smoke commands.

## Releases

Before opening a release PR, compare `CHANGELOG.md` against `git log <previous-tag>..HEAD` and the public diff so every user-visible feature, behavior change, and fix is listed (note any deliberate CI-only or internal exclusions in the release PR).

To prepare the release PR, bump `version` in `pyproject.toml`, refresh `uv.lock` (`uv lock`), repin all shipped public and private tier manifests under `evals/manifests/`, update `CHANGELOG.md`, and merge to `main`. Once CI succeeds on `main`:

1. `.github/workflows/auto-tag.yml` verifies that the `CHANGELOG.md` heading matches `pyproject.toml`, builds distributions, creates the `v<version>` tag, and dispatches `.github/workflows/publish.yml`.
2. `.github/workflows/publish.yml` runs Ruff, mypy, builds the package, publishes to PyPI via trusted publishing, and creates the GitHub Release from the matching `CHANGELOG.md` section.
