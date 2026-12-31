# Qualification benchmarks

MeshProbe's evaluation harness grades AI agents on 3D inspection tasks in an isolated sandbox. Each episode gives the agent a read-only model, a writable artifact directory, and a fixed call and render budget. Evaluator-owned traces and private render passes (component masks, highlight masks, and Depth/Normal EXRs) stay outside the agent sandbox.

## Sandbox setup

On Linux, the harness isolates each agent with Bubblewrap (`bwrap`). Install Bubblewrap and verify that unprivileged user namespaces work:

```bash
sudo apt-get install bubblewrap
bwrap --ro-bind / / --unshare-user -- true
```

Ubuntu 25.04 and 26.04 ship and load `/etc/apparmor.d/bwrap-userns-restrict` in the `apparmor` package by default, so that probe succeeds without extra steps. On Ubuntu 24.04 (where user-namespace hardening blocks `bwrap` until the extra profile is installed), load the profile and re-run the probe:

```bash
sudo apt-get install apparmor-profiles
sudo cp \
  /usr/share/apparmor/extra-profiles/bwrap-userns-restrict \
  /etc/apparmor.d/bwrap-userns-restrict
sudo apparmor_parser -r /etc/apparmor.d/bwrap-userns-restrict
bwrap --ro-bind / / --unshare-user -- true
```

Qualification agents run with network access blocked (`NetworkAccess.BLOCKED`). Inside the Linux sandbox, episode envelopes use `/workspace/input` and `/workspace/artifacts`.

On Windows, no extra sandbox package is needed. MeshProbe creates a per-episode AppContainer profile, assigns the agent to a constrained Job Object, and passes the assigned absolute Windows paths in the episode envelope.

## Corpora and pinned tiers

The public qualification corpus (`qualification-v13`) combines two tracks:

- 512 procedural models (16 families, 32 seeds each, 4 episodes per model: 2,048 episodes)
- 160 curated models (20 assemblies of 3 CC0-1.0 sources each, 8 controlled variants per assembly, 3 episodes per model: 480 episodes)

Together, the release corpus contains 672 models, 2,528 episodes, and 672 full-stack investigations. `evals/curated/catalog.json` pins the source commit, download hash, topology hash, license (`CC0-1.0`), and attribution for all 20 curated assets.

Build both tracks, merge them, and pin the tier manifests (requires network access for curated source downloads and `blender` on `PATH`, or pass `--blender`):

```bash
uv run meshprobe eval generate .corpora --version procedural-v12
uv run meshprobe eval curated-generate \
  evals/curated/catalog.json .cache/meshprobe-curated .corpora \
  --build-version curated-v2 --corpus-version curated-tasks-v11
uv run meshprobe eval merge .corpora \
  .corpora/procedural-v12 .corpora/curated-tasks-v11 \
  --version qualification-v13
uv run meshprobe eval pin \
  .corpora/qualification-v13 .corpora/manifests-v13
```

Useful generation options:

- `eval generate` accepts repeatable `--family`, `--seed-start` (default `0`), and `--seed-count` (default `32`).
- `eval curated-generate` accepts `--blender` (default `blender` on `PATH`; ignores `MESHPROBE_BLENDER` and Windows auto-discovery) and `--workers` (default `8`, range `1` to `64`).
- `eval pin` calls `blender --version` (default `--blender blender` on `PATH`) to record the runtime pin. Pass `--private` to pin a held-out private corpus instead of the four public tiers.

The committed tier manifests under `evals/manifests/` pin every episode, model, corpus, and runtime identity:

| Tier | Manifest | Corpus | Models | Episodes |
| --- | --- | --- | --- | --- |
| `smoke` | `evals/manifests/public/smoke.json` | `qualification-v13` | 38 | 40 |
| `pull_request` | `evals/manifests/public/pull_request.json` | `qualification-v13` | 174 | 200 |
| `nightly` | `evals/manifests/public/nightly.json` | `qualification-v13` | 514 | 800 |
| `release` | `evals/manifests/public/release.json` | `qualification-v13` | 672 | 2,528 |
| `private` | `evals/manifests/private/private.json` | `private-v22` | 640 | 2,560 |

Pass thresholds across every tier are:

- Overall pass rate: at least `0.80`
- Full-stack investigation pass rate: at least `0.70`
- Per-operation pass rate: at least `0.75`

`release` requires at least 2,000 episodes. `private` requires private-source models only, all 16 released public generator families plus at least one opaque held-out family, at least 500 full-stack episodes, and seeds of `32` or higher.

Each manifest records the pinned runtime: the MeshProbe package version (matching `pyproject.toml`), `meshprobe_sha256`, protocol version `2`, Blender `5.2.0 LTS`, the importer hash, and the `eevee` and `cycles` engines. `eval run-tier` checks these pins before starting any episode and aborts on a mismatch, including local source edits that change `meshprobe_sha256`. When a corpus generator changes, rebuild under a new corpus version before repinning manifests rather than reusing an existing version name.

## Running a pinned tier

Run any pinned tier with `--adapter cli` (default), `--adapter mcp`, or the in-tree `--adapter reference`:

```bash
uv run meshprobe eval run-tier \
  .corpora/qualification-v13 evals/manifests/public/smoke.json .runs \
  --adapter cli \
  --blender /path/to/blender \
  --workers 1 \
  --agent-command-json '["/path/to/agent"]'
```

All adapters share the same prompt, command schema, budgets, broker, and answer contract:

- `cli` reads one JSONL episode envelope on stdin, writes `tool_call` lines, and finishes with a structured `submission`.
- `mcp` speaks MCP as a client over stdio and calls the `meshprobe` and `submit` tools.
- `reference` runs the in-tree reference agent to verify the harness and packaging without calling an external model.

Runs checkpoint after each episode and write their outputs under `<output>/<tier>/`:

```text
<output>/<tier>/
  checkpoint.json
  qualification-report.json
  qualification-report.md
  episodes/<episode>/evaluator/
    report.json
    agent-run/
      prompt.txt
      stream.jsonl
      stderr.log
```

`qualification-report.json` breaks results down by operation, task family, difficulty, projection, focal-length band, illumination, and model source, alongside `failure_classes` gate counts and `threshold_failures`. `qualification-report.md` renders a summary with provenance metadata, `overall`, `full_stack`, the `by_operation` table, and `threshold_failures`.

## Clean-install smoke test

To test a built wheel instead of the working tree, run the pinned smoke tier through a fresh Python 3.12 `uv` environment using the in-tree `reference` adapter:

```bash
uv run python tools/clean_install_smoke.py \
  .corpora/qualification-v13 evals/manifests/public/smoke.json \
  .runs/clean-install-smoke
```

Defaults are `--blender blender` and `--workers 4`. The output directory must not exist before the run. The script verifies that `threshold_failures` is empty and writes `clean-install-report.json` with the wheel SHA-256, Python/uv/Blender versions, tier and corpus manifest hashes, and qualification report hash.

## Migrating older corpora

To upgrade legacy schema-1 or schema-2 corpora to schema 3 without regenerating geometry or task identities:

```bash
uv run meshprobe eval migrate .corpora/procedural-v5 .corpora --version procedural-v6
uv run meshprobe eval migrate .corpora/curated-tasks-v5 .corpora \
  --version curated-tasks-v6
uv run meshprobe eval migrate .corpora/qualification-v6 .corpora \
  --version qualification-v7
uv run meshprobe eval migrate .corpora/private-v7 .corpora \
  --version private-v8 --opaque-family opaque_family_v8
```

`eval migrate` only accepts schema-1 or schema-2 sources, and corpus validation rejects any corpus whose `schema_version` is not `3`. Because `qualification-v7` and later corpora are already schema 3, use the build-and-pin commands above to advance to `procedural-v12`, `curated-tasks-v11`, and `qualification-v13`. The `private-v7` to `private-v8` migration preserves a historical private identity and does not correspond to the committed `private-v22` manifest.

Verify that model hashes, episode IDs, evaluator truth, and the full-investigation operation contract survived a migration:

```bash
uv run meshprobe eval audit-migration \
  .corpora/qualification-v6 .corpora/qualification-v7
```

## CLI ergonomics pilot

The CLI ergonomics pilot pairs Claude (`opus` alias) and Codex Luna (`gpt-5.6-luna`) on 12 basic and 12 intermediate episodes (24 episodes, 48 attempts before retries). It records exposed command trajectories and token counts; it does not inspect hidden chain of thought and does not replace release qualification.

```bash
uv run meshprobe eval ergonomics \
  .corpora/qualification-v13 .runs/ergonomics-v1
```

Runtime behavior and options:

- Token limit: `--token-limit` defaults to `768000` (minimum `1000`), counted across input (including cache reads and creation), output, and reasoning output tokens. Exceeding it stops the attempt and records `token limit N reached (M reported tokens)`.
- Sampling and canary checks: `--per-difficulty` defaults to `12` (range `1` to `50`), `--max-pairs` caps the pair count (`1` to `100`), and `--canary-pairs` defaults to `4` (`1` to `24`). The run aborts early if fewer than half of the canary attempts produce structured output. Retryable provider failures get one retry.
- Sandbox: currently Linux-only and does not fall back to an unsandboxed run on Windows (requires `blender` on `PATH`). Agents run inside Bubblewrap with `NetworkAccess.SHARED` for provider API calls, while mounting only the assigned public model, a clean MeshProbe install, provider credentials, read-only Blender, and a writable attempt directory. Codex runs with `--sandbox danger-full-access` inside that Bubblewrap container. The repository and private evaluator data stay outside the sandbox.

Outputs are written under `.runs/ergonomics-v1/`: `preflight.json`, `ergonomics-report.json`, `ergonomics-report.md`, and per-attempt traces (`prompt.txt`, live provider stream, and stderr) under `attempts/<episode>/<agent>/attempt-<n>/`.

## Related documents

- [Architecture and qualification plan](plan.md)
- [Implementation status](implementation-status.md)
- [Development guide](development.md)
