# MeshProbe

MeshProbe gives AI agents a read-only CLI and MCP interface for inspecting 3D assemblies without modifying the source model. Agents can find components, place or orbit cameras, switch between perspective and orthographic projection, adjust lighting, isolate or hide occluders, mark parts, measure occlusion, and render single images or 3x3 contact sheets.

MeshProbe manages a persistent, factory-clean Blender worker per session. It imports GLB, glTF, OBJ, and STL files, builds a validated scene manifest, and keeps source files untouched. Renders use EEVEE by default or CUDA-backed Cycles when a CUDA GPU is available.

## Install

MeshProbe requires Python 3.12 or newer and Blender 4.2 or newer (Blender 5.2 or newer is needed for the default `screen_edges` render style and GPU telemetry; Blender 4.2 through 5.1 run in software compatibility mode and downgrade `screen_edges` renders to `shaded` with a warning).

Install from PyPI:

```bash
uv tool install meshprobe
# or
pip install meshprobe
```

On Windows, install Blender from the official installer or with Chocolatey in an elevated PowerShell prompt:

```powershell
choco install blender --version=5.2.0 --yes
```

For `open` and `meshprobe-mcp`, MeshProbe resolves the Blender binary in this order:

1. An explicit `--blender` flag on `open`
2. The `MESHPROBE_BLENDER` environment variable
3. `blender` on `PATH`
4. Automatic Windows discovery (Program Files, LocalAppData, and the Uninstall registry, picking the newest version at or above 4.2)

Blender-backed `eval` commands (`curated-generate`, `pin`, and `run-tier`) default `--blender` to `blender` on `PATH` rather than reading `MESHPROBE_BLENDER` or Windows auto-discovery, and `eval ergonomics` requires `blender` on `PATH`.

For local checkouts, test suites, and Linux sandbox setup, see [docs/development.md](https://github.com/pedropaulovc/meshprobe/blob/main/docs/development.md).

## Quick start

MeshProbe follows the same session model as Playwright CLI: open a named session once, apply small visual or query commands over multiple turns, and read compact durable files under `.meshprobe/` instead of reloading the scene on every turn.

```bash
meshprobe --session gearbox open models/gearbox.glb
meshprobe --session gearbox find '**/idler*'
yq '.components[] | select(.name | test("idler"; "i"))' \
  .meshprobe/sessions/gearbox/components.yml
meshprobe --session gearbox display c7 --mode isolated
meshprobe --session gearbox illumination-set raking_left
meshprobe --session gearbox render-sheet c7
meshprobe --session gearbox view-frame c7
meshprobe --session gearbox render-image --output idler.png
```

The model is imported once and reused across commands. If the daemon restarts, MeshProbe reopens the source, verifies its content hash, and replays the last acknowledged checkpoint.

## Sessions and durable files

By default, MeshProbe stores session state under `.meshprobe/` in the current directory. Pass `--workspace DIR` to target another directory and `-s` / `--session NAME` to pick a session.

When `--session` is omitted on non-`open` commands, MeshProbe picks `default` if it exists; otherwise it picks the sole existing session, or errors with the list of available names when multiple sessions exist. `open` always targets `default` unless `-s` is passed, and explicit session names are never rewritten.

Each session writes its state under `.meshprobe/sessions/<name>/`:

```text
.meshprobe/sessions/<name>/
  metadata.json       # source, status, worker PID
  scene.json          # complete scene manifest
  components.yml      # deterministic c1, c2, ... reference index
  state.yml           # camera, lighting, sparse display/mark overrides
  checkpoint.json     # acknowledged replay log
  events.jsonl        # accepted and rejected operations
  results/ snapshots/ artifacts/
```

Agents usually query `components.yml` and `state.yml` with `rg` or `yq`, and `scene.json` with `jq`. Normalized geometry caches are stored separately in the user cache directory (`MESHPROBE_CACHE`, `%LOCALAPPDATA%\MeshProbe\cache`, `$XDG_CACHE_HOME/meshprobe`, or `~/.cache/meshprobe`).

### Source formats

MeshProbe imports `.glb`, `.gltf`, `.obj`, and `.stl`. For `.gltf` and `.obj`, referenced local sidecars (buffers, images, `.mtl` files, and material textures) are fingerprinted as part of the source bundle and must stay within the source directory. OBJ and STL imports emit a units-assumed-to-be-meters warning, and STL imports emit a flattened-hierarchy warning. When `scene.json` reports `hierarchy: flattened`, component paths still preserve intermediate non-mesh source nodes even though those nodes are not separately addressable.

## Inspecting, framing, and rendering

### Finding and targeting components

`find` auto-detects its query kind: patterns containing `*`, `?`, or `[` run as globs (slash-free globs match component names at any depth), inputs containing `/` match exact hierarchy paths, and plain text matches exact display names. Use `--name NAME` for an exact display name even when it contains wildcard characters, and `--kind regex` for regular expressions. If a wildcard-looking `--name` finds no matches, the message points back to the positional glob form.

The component arguments on `display`, `mark`, `view-frame`, `render-sheet`, and `occlusion` use the same glob expansion, so `occlusion '**/*'` measures visibility across the whole scene.

### Camera and lighting

- `view-frame` computes a camera that tightly fits the selected components' world bounds (or `--all` for the complete scene) and saves it to session state. Its result reports `width_fraction` and `height_fraction` so callers can adjust `--margin` without measuring a render.
- `view-set`, `view-orbit`, `view-move`, and `view-rotate` position or adjust the camera directly. Their `--focus` option is a read-only projection diagnostic that reports where components project in the frame without moving the camera.
- `illumination-set` accepts named presets (`neutral_studio`, `high_key`, `raking_left`, `raking_right`, `backlit`, `flat_diagnostic`) or `custom` with `--illumination-json FILE`. Presets are world-fixed by default; pass `--frame camera` on a named preset so lighting follows later camera orbits.

### Rendering and comparisons

`render-image` renders with EEVEE by default (`--engine cycles` requires CUDA) and derives omitted width and height from the camera's framing aspect within a 2,576-pixel long edge. Pass `--exposure STOPS` to adjust brightness in photographic stops and record the shift in the render manifest.

For side-by-side comparisons against an earlier render, pass `--reference-image`, `--comparison side-by-side`, and `--comparison-output` together:

```bash
meshprobe --session gearbox render-image \
  --reference-image before.png \
  --comparison side-by-side \
  --comparison-output before-after.png \
  --comparison-captions \
  --comparison-reference-first
```

By default, comparisons are uncaptioned with the current render on the left. `--comparison-captions` adds `BEFORE` and `AFTER` labels, and `--comparison-reference-first` places the reference on the left; each flag works independently.

`render-sheet` generates a 3x3 contact sheet of 1200x1200 panels: a perspective overview of the full assembly, a perspective focus view in context, a focus view with line-of-sight blockers peeled away, and six isolated orthographic views along +X, -X, +Y, -Y, +Z, and -Z.

Visual mutation commands (`open`, `view-set`, `view-orbit`, `view-frame`, `view-move`, `view-rotate`, `illumination-set`, `display`, `mark`, and `reset`) accept `--render` to run a render immediately after the mutation in one CLI call. Both steps stay recorded as separate journaled operations.

### Receipts, undo, and session lifecycle

Commands print a short receipt with the result and state paths. Pass `--json`, `--yaml`, or `--raw` (before or after the subcommand) for machine-readable output. Run `meshprobe schema --kind state` for a compact map of durable files, add `--full` for JSON Schemas, or pass a command name (for example `meshprobe schema view-orbit --kind commands`) to inspect a single command.

Run `meshprobe undo [COUNT]` to reverse recent visual mutations, including across daemon restarts. Queries and renders do not consume undo history, and `reset` starts a new undo boundary.

Lifecycle commands have separate shutdown and persistence behavior:

| Command | Renderer shutdown | Checkpoint retained | Daemon |
| --- | --- | --- | --- |
| `close` | Graceful, selected session | Yes | Keeps running |
| `close --all` | Graceful, every session | Yes | Stops gracefully |
| `kill` | Immediate, selected session | Last acknowledged state | Keeps running |
| `kill --all` | Immediate process-tree stop | Last acknowledged state | Force-stops |
| `delete-data` | Requires a stopped daemon | Deletes all `.meshprobe` data | Stays stopped |

Use `close` at the end of normal work and `kill` to recover a wedged worker or test replay. Neither removes session state; `delete-data` deletes `.meshprobe/` explicitly once the daemon is stopped.

## Agent integration

### Machine-readable CLI help (cmdhelp v0.1)

Default `--help` and `meshprobe help` print compact, unpadded lines for line-oriented parsing. For structured command trees and schemas:

```bash
meshprobe help --format markdown --depth 99
meshprobe help --format json --depth 99
meshprobe help view-orbit --format markdown
meshprobe help --capabilities
```

`md` and `llm` are aliases for `markdown`. `--depth 0` emits a summary tree, and each higher depth expands one more level. `--capabilities` prints `cmdhelp/0.1: text, md, json, llm`.

### MCP server

Start the stdio MCP server with:

```bash
meshprobe-mcp
```

The server exposes one `meshprobe` tool backed by the same Pydantic command and result contracts as the CLI. Configure its target directory and session via `MESHPROBE_WORKSPACE` (default `.`) and `MESHPROBE_SESSION` (default `default`). Unlike the CLI, the MCP adapter passes the configured session name verbatim and does not auto-select a sole existing session.

## Documentation

- [Qualification benchmarks and evaluation harness](https://github.com/pedropaulovc/meshprobe/blob/main/docs/qualification.md)
- [Development guide](https://github.com/pedropaulovc/meshprobe/blob/main/docs/development.md)
- [Changelog](https://github.com/pedropaulovc/meshprobe/blob/main/CHANGELOG.md)
- [Session CLI design](https://github.com/pedropaulovc/meshprobe/blob/main/docs/session-cli-plan.md)
- [Architecture and qualification plan](https://github.com/pedropaulovc/meshprobe/blob/main/docs/plan.md)
- [Implementation status](https://github.com/pedropaulovc/meshprobe/blob/main/docs/implementation-status.md)

## License

Apache-2.0.
