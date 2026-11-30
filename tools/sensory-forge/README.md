# llama-sensory-forge

> **AI Disclaimer:** This tool and its documentation were largely written and iterated on with AI assistance. Review the source ([sensory-forge.cpp](sensory-forge.cpp)) and audit outputs before relying on them.

`llama-sensory-forge` is a native C++ control vector harvester, auditor, orthogonalizer, and closed-loop causal optimizer for `llama.cpp`. It extracts per-layer residual-stream steering vectors (`direction.<layer>` GGUF files) directly from a loaded GGUF model, scrubs nuisance directions (`<|channel>thought` and purple-prose/metaphor style), audits layer quality via leave-one-out cross-validation (LOO-CV), and exports ready-to-load GGUFs with recommended layer bands (`sensory.recommended_il_start` / `sensory.recommended_il_end`) for `llama.cpp` or live steering bridges.

## Building

`llama-sensory-forge` is built automatically as part of `llama.cpp` tools (`LLAMA_BUILD_TOOLS=ON`):

```sh
cmake -B build -DBUILD_SHARED_LIBS=ON
cmake --build build --config Release --target llama-sensory-forge -j
```

Verify the math, orthogonalization, sanitizers, vector algebra, and GGUF round-trip without loading a model:

```sh
./build/bin/llama-sensory-forge --self-test
```

## Key Features

- **Drop-in sense libraries & 1-line bootstrapping**:
  - Load curated defaults, drop-in `.json` sense folders (`--senses-dir`), or bootstrap brand-new senses directly from the model with `--new-sense "name: description"`.
  - Built-in **no-negation ("pink elephant") sanitizer** on negative pairs and **purple-prose / simile / euphemism filter** with multi-pass top-up regeneration on positive pairs.
  - **`--review-pairs`**: pauses after bootstrapping, prints the generated `probe_words`, positives, and negatives, and reloads the saved `.json` file from disk after you edit it (while keeping the model warm in VRAM/RAM), or lets you regenerate with a fresh seed (`r`), skip (`s`), or quit (`q`).
- **Direct reactive harvesting (`--framing pair`, default) & RepE state framing (`--framing state`)**:
  - Default `--framing pair` (`--pool-mode content`, `--method lda`) harvests direct reactive impulses for abrupt, overt runtime reactions; opt-in `--framing state` evaluates identical neutral assistant continuations for subtle background mood bias.
- **Nuisance scrubbing with disk cache**:
  - Extracts and caches `<|channel>thought` (`thought_axis_*.gguf`, enabled by default for Gemma 4 templates) and an optional purple-prose/metaphor style axis (`prose_axis_*.gguf`, opt-in via `--prose-scrub`) in `<out-dir>/.forge_cache/`, projecting the orthonormal nuisance subspace out of every sense vector.
- **Layer-by-layer LOO-CV audit & band recommendation**:
  - Computes LOO cosine mean/min, LOO accuracy, pooled SNR, delta-origin SNR, residual norm `||h_l||`, and nuisance overlap per layer, automatically recommending a contiguous `il_start..=il_end` steering band.
- **Incremental & full cross-sense orthogonalization**:
  - `--decorrelate-senses` supports full Symmetric Lowdin (`lowdin`) across all senses or incremental Gram-Schmidt (`append`) so new senses are orthogonalized against `--existing-dir` without altering previously forged vectors.
- **Model-free vector algebra (`--combine`)**:
  - Synthesize composite senses offline from existing GGUFs without loading an LLM (e.g. `--combine "cozy_chill = 0.7*warm_touch + 0.5*chilled_breeze"`).
- **Closed-loop causal KL optimization (`--causal-opt`)**:
  - Coordinate-ascent per-layer scaling that maximizes target `probe_words` logit shift while penalizing KL divergence and `<|channel>thought` drift under the chosen steering mode (`add`, `norm_preserving`, or `clamped`).
- **Live hot-loading (`--push`)**:
  - Automatically `POST /load`s forged or combined GGUFs (with their recommended `il_start..=il_end`) into a running Sensory Bridge HTTP server.

## Quick Start

### 1. Bootstrap a new sense with interactive review

```sh
./build/bin/llama-sensory-forge \
  -m /path/to/model.gguf \
  --new-sense "warm_touch: a warm hand resting steadily against my forearm" \
  --review-pairs \
  --out-dir ./sensory_vectors
```

For large MoE models that exceed VRAM, offload MoE weights to CPU with `-cmoe` (all MoE layers) or `-ncmoe N` (first `N` layers):

```sh
./build/bin/llama-sensory-forge -m model.gguf -cmoe --new-sense "sharp_jolt: sudden static shock on fingertips" --review-pairs
```

### 2. Dump and customize editable JSON sense definitions

```sh
# Export built-in default senses as JSON files (no model needed)
./build/bin/llama-sensory-forge --dump-defaults ./my_senses

# Harvest all *.json files in ./my_senses with cross-sense Lowdin decorrelation
./build/bin/llama-sensory-forge \
  -m /path/to/model.gguf \
  --no-defaults \
  --senses-dir ./my_senses \
  --decorrelate-senses \
  --out-dir ./sensory_vectors
```

### 3. Add a new sense incrementally without touching existing GGUFs

```sh
./build/bin/llama-sensory-forge \
  -m /path/to/model.gguf \
  --existing-dir ./sensory_vectors \
  --new-sense "calm_focus: steady, quiet mental clarity while reading" \
  --review-pairs \
  --decorrelate-senses --decorrelate-mode append \
  --push http://127.0.0.1:7777 \
  --out-dir ./sensory_vectors
```

### 4. Offline vector algebra (no model required)

```sh
./build/bin/llama-sensory-forge \
  --existing-dir ./sensory_vectors \
  --combine "sharp_cold = 0.8*chilled_breeze + 0.6*sharp_jolt" \
  --out-dir ./sensory_vectors
```

## Sense JSON Format

Each file in `--senses-dir` (or passed via `--custom-json`) can define either a single sense object or a map of `{ "sense_name": { ... } }`:

```json
{
  "name": "warm_touch",
  "description": "a warm hand resting steadily against the forearm",
  "system_hint": "A warm palm presses flat against your forearm. React naturally in 1-2 short sentences.",
  "probe_words": ["warm", "warmth", "heat", "hand", "palm", "skin", "forearm", "touch"],
  "positive": [
    "A warm palm presses flat against my left forearm and heats the skin.",
    "Steady body heat radiates from a hand resting on my shoulder."
  ],
  "negative": [
    "I sit comfortably at a wooden desk while glancing over a plain sheet of notes.",
    "My hands rest easily on the armrests as I listen to footsteps down the hall."
  ],
  "il_start": 16,
  "il_end": 24,
  "scale_mode": "residual"
}
```

- `il_start`, `il_end`, and `scale_mode` are optional per-sense overrides.
- If `negative` is omitted under `--framing state`, built-in zero-negation neutral baselines are used automatically.
- Avoid negation words (`no`, `not`, `without`, `zero`, `nothing`, `absent`) in `negative` pairs ("pink elephant" effect) and avoid similes/purple prose in `positive` pairs so style does not contaminate the steering direction.

## CLI Options

### Model & Runtime

| Option | Description |
| --- | --- |
| `-m, --model <path>` | Path to GGUF model (not required for `--self-test`, `--dump-defaults`, offline `--combine`, or offline `--decorrelate-senses`) |
| `-ngl <int>` | GPU layers to offload (default: `999`) |
| `-ncmoe, --n-cpu-moe <int>` | Keep MoE FFN weights of the first `N` layers on CPU (default: `0`) |
| `-cmoe, --cpu-moe` | Keep all MoE FFN weights on CPU |
| `-c, --ctx-size <int>` | Context size (default: `2048`) |
| `-t, --threads <int>` | CPU threads (default: `8`) |
| `--out-dir <dir>` | Output directory for GGUFs, bootstrapped JSONs, and `audit_report.json` (default: `./sensory_vectors`) |

### Dynamic Sense Library & Bootstrapping

| Option | Description |
| --- | --- |
| `--senses-dir <dir>` | Load all `*.json` sense definitions from a folder |
| `--custom-json <path>` | Load a single-sense or multi-sense JSON file |
| `--dump-defaults <dir>` | Export built-in default senses as editable JSON files and exit |
| `--no-defaults` | Do not include built-in default senses |
| `--only <a,b,...>` | Harvest only the specified comma-separated sense names |
| `--new-sense "name: desc"` | Self-bootstrap a new sense from a 1-line description (repeatable) |
| `--auto-pairs <int>` | Number of contrastive pairs to bootstrap per `--new-sense` (default: `20`) |
| `--style <mode>` | Bootstrapped positive style: `reaction` (default, abrupt mid-thought reaction matching cognitive or physical domain) or `description` |
| `--review-pairs` | Pause after bootstrapping to inspect/edit the saved JSON before harvesting (`Enter` reloads, `r` regenerates, `s` skips, `q` quits) |

### Harvesting, Calibration & Optimization

| Option | Description |
| --- | --- |
| `--template <mode>` | Prompt template: `gemma4` (default), `gemma4_bare`, or `raw` |
| `--framing <mode>` | Contrast framing: `pair` (default, direct pos vs neg text for overt reactions) or `state` (RepE calm neutral continuation for subtle background bias) |
| `--pool-mode <mode>` | Token pooling for `--framing pair`: `content` (default) or `stem` |
| `--method <mode>` | Direction estimator: `lda` (default, shrinkage Fisher LDA), `diff_mean`, or `raw_mean` |
| `--scale-mode <mode>` | Vector magnitude scaling: `residual` (default, `residual_frac * ||h_l||`), `natural`, or `unit` |
| `--residual-frac <float>` | Residual norm fraction per `strength=1.0` when `--scale-mode residual` (default: `0.01`) |
| `--cache-dir <dir>` | Cache directory for `thought_axis` and `prose_axis` GGUFs (default: `<out-dir>/.forge_cache`) |
| `--no-cache` | Disable disk caching of `thought_axis` and `prose_axis` |
| `--no-thought-scrub` | Disable `<|channel>thought` orthogonal scrubbing |
| `--prose-scrub` | Enable purple-prose/metaphor orthogonal scrubbing (off by default to preserve reactive punch) |
| `--no-prose-filter` | Disable purple-prose/simile filtering during `--new-sense` bootstrapping and `--on-policy` rollouts |
| `--on-policy` | Generate on-policy model rollouts instead of static pairs |
| `--on-policy-tokens <int>` | Max tokens per on-policy rollout (default: `24`) |
| `--causal-opt` | Run closed-loop causal KL + target logit shift per-layer optimizer |
| `--causal-mode <mode>` | Steering mode used during `--causal-opt`: `add`, `norm_preserving` (default), or `clamped` |
| `--causal-kl-weight <float>` | KL divergence penalty weight in causal objective (default: `0.5`) |
| `--causal-passes <int>` | Coordinate ascent passes for `--causal-opt` (default: `2`) |

### Incremental Bank, Vector Algebra & Live Bridge

| Option | Description |
| --- | --- |
| `--existing-dir <dir>` | Load existing `sense_*.gguf` files for incremental decorrelation or `--combine` |
| `--decorrelate-senses` | Orthogonalize senses per layer |
| `--decorrelate-mode <mode>` | `lowdin` (symmetric re-balance across all senses) or `append` (Gram-Schmidt new senses against existing bank) |
| `--combine "out = w*a + w*b"` | Synthesize a composite GGUF from existing senses (repeatable, no LLM required) |
| `--push <url>` | Auto `POST /load` forged/combined GGUFs to a live Sensory Bridge (e.g. `http://127.0.0.1:7777`) |
| `--self-test` | Run pure-math, sanitizer, orthogonalization, `--combine`, and GGUF round-trip tests |

## Output Files

- `<out-dir>/sense_<name>.gguf` - Control vector with `direction.<layer>` F32 tensors and embedded metadata (`controlvector.model_hint`, `sensory.name`, `sensory.scale_mode`, `sensory.recommended_il_start`, `sensory.recommended_il_end`).
- `<out-dir>/audit_report.json` - Per-sense recommended layer bands and full per-layer metrics (`loo_cos_mean`, `loo_cos_min`, `loo_acc`, `snr`, `delta_origin_snr`, `residual_norm`, `applied_norm`, `causal_weight`, `thought_scrubbed`, `prose_scrubbed`, `status`).
- `<out-dir>/senses/<name>.json` - Saved pair JSONs for any `--new-sense` runs (or inside `--senses-dir` if specified).
- `<out-dir>/.forge_cache/thought_axis_*.gguf` and `prose_axis_*.gguf` - Cached nuisance axes (can also be reused directly as negative-strength control vectors if desired).
