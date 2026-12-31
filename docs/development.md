# Development guide

## Prerequisites

MeshProbe targets Python 3.12 or newer (3.12, 3.13, and 3.14 are tested in CI) and uses `uv` for environment and lockfile management.

Blender 4.2 LTS or newer is required for Blender-backed tests, and Blender 5.2.0 LTS matches CI and the pinned evaluation manifests:

- Linux: install Blender 5.2.0 from the [official Blender release](https://download.blender.org/release/Blender5.2/) and place `blender` on `PATH` (or set `MESHPROBE_BLENDER`). On headless Linux machines without a GPU, install `libegl1` and run with `GALLIUM_DRIVER=llvmpipe LIBGL_ALWAYS_SOFTWARE=1`.
- Windows: install Blender 5.2.0 via the official MSI or from an elevated PowerShell prompt with:

```powershell
choco install blender --version=5.2.0 --yes
```

On Linux, sandbox tests also require Bubblewrap. On Ubuntu 24.04 or newer, install Bubblewrap and load the AppArmor profile so user-namespace hardening remains enabled:

```bash
sudo apt-get install apparmor-profiles bubblewrap
sudo cp \
  /usr/share/apparmor/extra-profiles/bwrap-userns-restrict \
  /etc/apparmor.d/bwrap-userns-restrict
sudo apparmor_parser -r /etc/apparmor.d/bwrap-userns-restrict
```

Windows uses built-in AppContainer profiles and Job Objects and requires no extra sandbox package.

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

Run the formatting, linting, static typing, and whitespace checks enforced in CI:

```bash
uv run ruff format --check .
uv run ruff check .
uv run mypy src tests
git diff --check
```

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

Convert pytest JUnit XML output into a refreshed duration profile:

```bash
uv run python tools/junit_to_pytest_durations.py path/to/junit.xml ci/test-durations/linux.json
```

## Runtime pins and tier manifests

Tier manifests under `evals/manifests/` are generated integrity records and must not be hand-edited.

- Documentation-only edits do not change the runtime hash (`meshprobe_sha256`).
- Any edit to Python files under `src/meshprobe/` changes `meshprobe_sha256`, which `tests/unit/test_eval_tiers.py` verifies against the committed manifests.
- Runtime source hashes canonicalize CRLF to LF so pins stay portable across Linux and Windows checkouts.

When runtime code or corpus generators change, rebuild affected corpora under new version labels and regenerate all manifests with `meshprobe eval pin`. See [Qualification benchmarks](qualification.md) for the full build, pin, and clean-install smoke commands.

## Releases

Before opening a release PR, compare `CHANGELOG.md` against `git log <previous-tag>..HEAD` and the public diff so every user-visible feature, behavior change, and fix is listed (note any deliberate CI-only or internal exclusions in the release PR).

Bump `version` in `pyproject.toml`, update `CHANGELOG.md`, and merge to `main`. Once CI succeeds on `main`:

1. `.github/workflows/auto-tag.yml` verifies that the `CHANGELOG.md` heading matches `pyproject.toml`, builds distributions, creates the `v<version>` tag, and dispatches `.github/workflows/publish.yml`.
2. `.github/workflows/publish.yml` runs Ruff, mypy, builds the package, publishes to PyPI via trusted publishing, and creates the GitHub Release from the matching `CHANGELOG.md` section.
