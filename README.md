# qwen4dro — Qwen4 Hybrid Diffusion Runtime and Mobile Release Kit

`qwen4dro` is a Qwen4-only hybrid diffusion runtime, fine-tuning, export, and mobile packaging repository. Development follows the user priority order:

1. **Hexagon v79 / Snapdragon 8 Elite / Xiaomi 15 mobile path** — host-side packing with `qwen4_diffusion.export.mobile_pack`, simulation benchmarking with `scripts/benchmark_mobile_sim.py`, a **Q4_0 LoRA (~82 MB target)** payload, an **IQ4_XS/IQ2_S** manifest, the **C99 ABI** (`include/qwen4_diffusion_abi.h`) with a **VTCM 8 MB** working-set budget, and a **UFS 4.0** storage layout.
2. **macOS Apple Silicon / M3 Pro MLX/Metal** — local validation of the same inference graph and kernels on Metal.
3. **CUDA / Triton / Colab Pro / GitHub CI** — teacher distillation, LoRA training, automated dry-run matrix, and release automation supporting the higher-priority targets.

The repository intentionally ships one model family: **Qwen4**. There are no compatibility shims, weight loaders, or kernel paths for earlier Qwen generations. This keeps the architecture, quantization manifest, ABI, and benchmark numbers unambiguous across Xiaomi 15 mobile bundles, M3 Pro laptops, Colab Pro GPUs, and CI runners.

On-device testing on the Xiaomi 15 is deferred until the mobile build reaches a good stage. Wireless debugging (`adb pair` / `adb connect`) is a later step and is not required for host-side packing, simulation benchmarks, CI, or release publication.

---

## Priority order and mobile-first operating rules

| Priority | Target | Status and entry points |
| --- | --- | --- |
| 1 | Hexagon v79 / Snapdragon 8 Elite / Xiaomi 15 | Primary target. Pack with `python -m qwen4_diffusion.export.mobile_pack`; validate with `python -m qwen4_diffusion.inference.speculative_diffusion --dry-run` and, when it lands, `scripts/benchmark_mobile_sim.py`. Budgets: Q4_0 LoRA ~82 MB, IQ4_XS/IQ2_S manifest, C99 ABI, VTCM 8 MB, UFS 4.0. |
| 2 | macOS Apple Silicon / M3 Pro MLX/Metal | Second target. Validate MLX and Metal kernels with `qwen4_diffusion.kernels.gsq_metal` and MLX-backed model dry runs. |
| 3 | CUDA / Triton / Colab Pro / GitHub CI | Training, distillation, and automation. Runs after or alongside the higher-priority targets; never blocks host-side mobile packing. |

What "mobile-first" means in practice:

- Host-side packing and simulation must work without a phone attached and without wireless debugging.
- `qwen4_diffusion.export.mobile_pack` is the canonical mobile packer; it always emits a Q4_0 LoRA GGUF, the selective IQ4_XS/IQ2_S manifest, and the C99 ABI report.
- The mobile manifest fixes the target context: **Xiaomi 15**, **Snapdragon 8 Elite**, **Hexagon v79**, **VTCM 8 MB**, **UFS 4.0** (4 KiB alignment), and the ~82 MB Q4_0 LoRA target.
- On-device Xiaomi 15 testing and **wireless debugging** remain deferred until the build reaches a good stage.

---

## Shared context and ownership contract

Three files form the repository's CI/docs contract and are maintained together:

| File | Responsibility |
| --- | --- |
| `.github/workflows/ci.yml` | Runs the Linux Triton/PyTorch/C99 ABI job and the macOS 15 Apple Silicon MLX/Metal job on every push to `main`, pull request, and manual dispatch, executing the landed Qwen4 module dry-run matrix. |
| `.github/workflows/release_mobile.yml` | Triggered by `repository_dispatch` events `qwen4_adapter_ready` and `qwen4-training-complete`, or by `workflow_dispatch`; downloads a Hugging Face adapter, runs the landed `mobile_pack` and speculative-diffusion benchmark, writes logs to `$GITHUB_STEP_SUMMARY`, and publishes a versioned GitHub Release with assets. |
| `README.md` | Priority-ordered architecture, Qwen4-only anatomy, Hexagon/Xiaomi mobile path, operations, secrets, accelerator workflows, mobile release, ABI porting, quantization formats, and the CLI verification matrix. |

The contract with the runtime code reflects the landed module CLIs:

1. Every module CLI under `qwen4_diffusion/` accepts `--dry-run` and exits `0` with NumPy alone, without network access or model downloads.
2. `python -m qwen4_diffusion.export.mobile_pack` accepts `--dry-run`, `--adapter`, `--out-dir`, `--version`, `--manifest`, `--target-mb`, `--check-abi` / `--no-check-abi`, and `--seed`. It writes `qwen4_lora_q4_0_<version>.gguf`, `manifest.json`, and `abi_report.json`.
3. The manifest schema is `qwen4-mobile-manifest-v1` and records Q4_0 LoRA bytes, the 82 MB target and tolerance, IQ4_XS/IQ2_S selective counts, and Xiaomi 15 / Snapdragon 8 Elite / Hexagon v79 / VTCM 8 MB / UFS 4.0 constraints.
4. `python -m qwen4_diffusion.inference.speculative_diffusion --dry-run` emits acceptance, commit-only, and throughput telemetry without a device.
5. Public C99 headers live under `include/` (`include/qwen4_diffusion_abi.h`) and compile cleanly with `-std=c99 -Wall -Wextra -Werror -pedantic`.
6. `scripts/` is currently empty. The planned host-simulation wrapper is `scripts/benchmark_mobile_sim.py`; it is documented as deferred and is not run by CI until the script lands.

---

## Architecture

```mermaid
flowchart TD
    subgraph Inputs["Qwen4 inputs"]
        ADP["HF adapter repo<br/>Q4_0 LoRA / safetensors or npz"]
        BASE["Qwen4 base model<br/>GGUF / PLE Q8_0 table"]
        CFG["Run config<br/>version, target MB, seed"]
    end

    subgraph Package["qwen4_diffusion"]
        IO["io<br/>GGUF v3 reader/writer, safetensors"]
        MODEL["model<br/>DeltaNet + SparseAttention"]
        KERN["kernels<br/>Hexagon v79 / C99 ABI / MLX Metal / Triton"]
        TRAIN["train<br/>distill_data + LoRA trainer"]
        INF["inference<br/>speculative_diffusion"]
        EXPORT["export<br/>mobile_pack Q4_0 + manifest + ABI"]
    end

    subgraph Mobile["Priority 1: Hexagon mobile path"]
        HEX["Hexagon v79 DSP<br/>VTCM 8 MB / UFS 4.0"]
        X15["Snapdragon 8 Elite<br/>Xiaomi 15 target"]
        SIM["speculative_diffusion --dry-run<br/>planned benchmark_mobile_sim.py"]
    end

    subgraph Trigger["Automation"]
        CI["ci.yml<br/>ubuntu-latest + macos-15"]
        REL["release_mobile.yml<br/>qwen4_adapter_ready / qwen4-training-complete"]
        RELSUM["GITHUB_STEP_SUMMARY<br/>mobile_pack + benchmark logs"]
        GHREL["GitHub Release<br/>GGUF + manifest + ABI report + benchmark"]
    end

    ADP --> IO
    BASE --> IO
    CFG --> EXPORT
    IO --> MODEL
    KERN --> MODEL
    MODEL --> TRAIN
    MODEL --> INF
    TRAIN --> IO
    INF --> EXPORT
    IO --> EXPORT
    EXPORT --> HEX
    KERN --> HEX
    HEX --> X15
    EXPORT --> SIM
    SIM --> X15
    TRAIN --> CI
    INF --> CI
    EXPORT --> CI
    ADP --> REL
    REL --> RELSUM
    EXPORT --> REL
    REL --> GHREL
```

### Component boundaries

| Package path | Role | Backends / outputs |
| --- | --- | --- |
| `qwen4_diffusion/__init__.py` | Shared Qwen4 constants, `Qwen4Config`, backend resolution (`torch`, `mlx`, `numpy`, `auto`). | Standard library only |
| `qwen4_diffusion/model/deltanet.py` | Gated DeltaNet block: causal token recurrence with fixed-size recurrent state and depthwise causal-convolution history; 16-token blocks commit into state without replaying history. | PyTorch, MLX, NumPy |
| `qwen4_diffusion/model/sparse_attn.py` | Sparse attention with causal history and active-block handling for the 10 sparse-attention layers. | PyTorch, MLX, NumPy |
| `qwen4_diffusion/kernels/gsq_triton.py` | GSQ-RCO IQ3_XXS and Q8_0 quantization reference plus optional Triton kernels. | NumPy reference, Triton CUDA |
| `qwen4_diffusion/kernels/gsq_metal.py` | IQ3_XXS and Q8_0 dequantization kernels with Metal JIT and CPU reference. | NumPy reference, MLX/Metal |
| `qwen4_diffusion/io/gguf_reader.py` | GGUF v3 reader/writer, aligned mmap tensor access, Qwen4 anatomy validation, bounded synthetic model builder. | Pure Python + NumPy |
| `qwen4_diffusion/inference/speculative_diffusion.py` | Two-pass MTP + PLE seeded 16-token block-diffusion denoiser with confidence annealing and commit-only state updates. | NumPy, PyTorch, MLX |
| `qwen4_diffusion/train/distill_data.py` | Shared Context shard schema, safetensors writer/reader, synthetic and teacher trajectory generation, HF shard streaming. | NumPy + optional HF Hub |
| `qwen4_diffusion/train/trainer.py` | LoRA distillation trainer: shifted masked cross-entropy + top-k teacher KL, LoRA freeze audit, Adam, checkpoint save/resume, HF upload, RAM watchdog, GitHub dispatch sender. | Auto: torch → MLX → NumPy |
| `qwen4_diffusion/export/mobile_pack.py` | Q4_0 quantization (18 bytes / 32 weights), LoRA GGUF adapter writer/verifier, selective IQ4_XS/IQ2_S manifest generator, C99 ABI probe. | Pure Python + NumPy + C99 compiler |
| `include/qwen4_diffusion_abi.h` | Stable C99 ABI header: tensor/layer/VTCM/UFS/block-plan/mobile-manifest descriptors and constants. | C99 compiler |
| `notebooks/colab_pro_pipeline.ipynb` | End-to-end Colab Pro teacher distillation and LoRA training pipeline using `HF_TOKEN` and `GITHUB_PAT`. | Colab Pro GPU |

### Adapter and release lifecycle

```mermaid
stateDiagram-v2
    [*] --> Training: Colab Pro (trainer.py torch/numpy) or M3 Pro (MLX)
    Training --> AdapterUploaded: checkpoint/adapter saved to HF
    AdapterUploaded --> DispatchSent: GITHUB_PAT sends repository_dispatch
    DispatchSent --> MetadataValidated: release_mobile.yml validates payload
    MetadataValidated --> AdapterDownloaded: snapshot_download with HF_TOKEN
    AdapterDownloaded --> MobilePacked: python -m qwen4_diffusion.export.mobile_pack --target-mb 82 --check-abi
    MobilePacked --> Benchmarked: speculative_diffusion --dry-run --blocks N
    Benchmarked --> SummaryWritten: mobile_pack + benchmark logs to GITHUB_STEP_SUMMARY
    SummaryWritten --> ReleasePublished: GitHub Release with GGUF, manifest, ABI report, benchmark JSON
    ReleasePublished --> [*]: Xiaomi 15 mobile runtime consumes bundle

    MetadataValidated --> Failed: invalid repo, version, quant, or benchmark blocks
    AdapterDownloaded --> Failed: download error or no .safetensors/.npz adapter
    MobilePacked --> Failed: ABI mismatch, manifest count error, or pack error
    Benchmarked --> Failed: inference dry-run error
    Failed --> [*]
```

The lifecycle has two dispatch triggers (`qwen4_adapter_ready` for adapter-first automation and `qwen4-training-complete` from the Colab notebook/trainer), one mobile packer (`mobile_pack`), and one publication target (a tag-scoped GitHub Release). Dry runs in CI exercise the module CLIs without entering the download, pack-with-adapter, or publish states.

---

## Mobile path: Hexagon v79 / Snapdragon 8 Elite / Xiaomi 15 (priority 1)

### Hardware and budget contract

| Constraint | Value |
| --- | --- |
| Target device | Xiaomi 15 |
| SoC | Snapdragon 8 Elite |
| NPU | Hexagon v79 |
| LoRA quantization | Q4_0 (18 bytes per 32 weights) |
| Q4_0 LoRA target | ~82 MB (`--target-mb 82`, 15% tolerance recorded in the manifest) |
| Base re-quantization manifest | Selective IQ4_XS and IQ2_S |
| On-chip working set | VTCM 8 MB (`QWEN4_ABI_VTCM_BYTES = 8 * 1024 * 1024`) |
| Storage | UFS 4.0, 4 KiB alignment (`QWEN4_ABI_UFS_ALIGNMENT = 4096`) |
| ABI | C99 header `include/qwen4_diffusion_abi.h`, ABI version `0x04000000`, magic `0x34574E51` |
| PLE table | Q8_0 external `ngram-Q8_0.gguf`, 4096-byte pages, 512 MB cache |

### Exact mobile commands (actual landed CLI)

Host-side pack dry run (no phone, no network, no adapter required):

```bash
python -m qwen4_diffusion.export.mobile_pack \
  --dry-run \
  --out-dir dist/mobile-hexagon-v79 \
  --manifest dist/mobile-hexagon-v79/manifest.json \
  --version v0.1.0 \
  --target-mb 82 \
  --check-abi
```

Live pack of a trained adapter (`.safetensors` or `.npz`):

```bash
python -m qwen4_diffusion.export.mobile_pack \
  --adapter artifacts/adapter/adapter.safetensors \
  --out-dir dist/mobile-hexagon-v79 \
  --version v0.1.0 \
  --target-mb 82 \
  --check-abi
```

`mobile_pack` writes:

- `dist/mobile-hexagon-v79/qwen4_lora_q4_0_v0.1.0.gguf` — Q4_0 LoRA GGUF adapter
- `dist/mobile-hexagon-v79/manifest.json` — schema `qwen4-mobile-manifest-v1`, including Q4_0 LoRA byte counts, 82 MB budget reporting, IQ4_XS/IQ2_S selective counts, Xiaomi 15 / Snapdragon 8 Elite / Hexagon v79 / VTCM 8 MB / UFS 4.0 fields, and SHA256
- `dist/mobile-hexagon-v79/abi_report.json` — compiled C99 ABI probe comparison against `include/qwen4_diffusion_abi.h`

Current host-side simulation benchmark using the landed inference CLI:

```bash
python -m qwen4_diffusion.inference.speculative_diffusion \
  --dry-run \
  --blocks 3 \
  --passes 2 \
  --backend numpy
```

The simulation uses the two-pass MTP + PLE seeded 16-token block denoiser and reports acceptance rate, committed tokens, forward calls, and throughput.

### Planned host-simulation wrapper

The user-facing simulation wrapper path is `scripts/benchmark_mobile_sim.py`. It is not present in this checkout (`scripts/` is currently empty), so it is not run by CI and must not be treated as available yet. The intended invocation once the script lands is:

```bash
# Deferred until scripts/benchmark_mobile_sim.py is added to the repository.
python scripts/benchmark_mobile_sim.py \
  --bundle dist/mobile-hexagon-v79 \
  --output reports/benchmark_mobile_sim.json
```

Until then, use `python -m qwen4_diffusion.inference.speculative_diffusion --dry-run` for host simulation and `python -m qwen4_diffusion.export.mobile_pack --dry-run --check-abi` for manifest and ABI validation.

### ABI, VTCM, and UFS constraints

- **C99 ABI**: `include/qwen4_diffusion_abi.h` defines `qwen4_tensor_desc_t` (64 bytes), `qwen4_layer_desc_t` (128 bytes), `qwen4_vtcm_tile_t`, `qwen4_ufs_extent_t` (64 bytes), `qwen4_block_plan_t` (64 bytes), and `qwen4_mobile_manifest_t` (128 bytes), with static assertions on sizes and offsets.
- **VTCM 8 MB**: `QWEN4_ABI_VTCM_BYTES` and `QWEN4_ABI_VTCM_MAX_TILE_BYTES` cap the tile working set at 8 MiB; the packer's ABI probe compares the Python mirror against the C header so a bundle cannot be published with a mismatched budget.
- **UFS 4.0**: extents are 64-byte descriptors aligned to 4 KiB (`QWEN4_ABI_UFS_ALIGNMENT`), with manifest metadata recording UFS alignment and device storage characteristics.
- **Hexagon v79 / Snapdragon 8 Elite / Xiaomi 15**: manifest `mobile` block hardcodes the target device, SoC, NPU, RAM, LPDDR5X bandwidth, VTCM bytes, and UFS alignment.

### Deferred on-device steps

On-device Xiaomi 15 testing is deferred until the mobile build reaches a good stage. When it is enabled, wireless debugging is the planned path (`adb pair <ip>:<port>` followed by `adb connect <ip>:<port>`). Wireless debugging is not required for packing, simulation, CI, or release publication.

---

## Qwen4-only anatomy

The repository targets exactly one architecture family. The shared constants in `qwen4_diffusion/__init__.py` and the ABI header define the anatomy:

- **40 total transformer layers** (`QWEN4_TOTAL_LAYERS = 40`): **30 Gated DeltaNet layers** and **10 sparse-attention layers**. `Qwen4Config.layer_kind(idx)` selects sparse attention for every fourth layer (`idx % 4 == 3`).
- **16-token diffusion blocks** (`QWEN4_BLOCK_SIZE = 16`): denoising operates on 16-token blocks that commit once through `model.forward(..., commit=True)` so recurrent state and KV caches advance only for committed tokens.
- **256 routed experts, top-k 8** (`QWEN4_ROUTED_EXPERTS = 256`, `QWEN4_TOP_K = 8`) plus one shared expert per layer.
- **MTP draft tokens = 3** (`QWEN4_MTP_DRAFT_TOKENS = 3`): the frozen MTP head seeds each block in `speculative_diffusion`.
- **PLE n-gram streamer**: 4096-byte pages with a 512 MB default cache, stored externally as `ngram-Q8_0.gguf` and referenced by the mobile manifest.
- **Latent/diffusion stack**: the model package implements the recurrent DeltaNet block and sparse-attention active-block path rather than a generic transformer; older Qwen layouts are rejected by manifest and GGUF anatomy validation.

The main stages are:

1. **Configuration and conditioning.** `Qwen4Config` carries vocab size, hidden size, layer counts, MoE shape, attention dimensions, LoRA rank/alpha, MTP draft count, PLE geometry, and the GSQ grid ID.
2. **DeltaNet recurrence.** `qwen4_diffusion/model/deltanet.py` keeps a fixed-size recurrent state `h` plus causal-convolution history. State size is independent of token count, so a committed 16-token block does not require replaying history.
3. **Sparse attention.** `qwen4_diffusion/model/sparse_attn.py` implements causal history plus active-block sparse attention for the sparse layers (10 of 40).
4. **Speculative block denoising.** `qwen4_diffusion/inference/speculative_diffusion.py` seeds 16 slots from the MTP head (3 draft tokens) plus optional PLE hints, runs 1–2 non-committing denoising passes while annealing the confidence threshold from 0.85 to 0.55, force-fills remaining mask slots on the final pass, and commits the block once.
5. **Quantization kernels.** `qwen4_diffusion/kernels/gsq_triton.py` and `gsq_metal.py` implement GSQ-RCO IQ3_XXS (98 bytes / 256 weights, 8-level deterministic Lloyd-Max grid) and Q8_0 (34 bytes / 32 weights) with NumPy references and optional Triton or MLX Metal kernels.
6. **GGUF I/O.** `qwen4_diffusion/io/gguf_reader.py` implements GGUF v3 reading/writing with metadata kinds, aligned mmap tensor access, Qwen4 anatomy validation, and a bounded synthetic model builder.
7. **Distillation and training.** `qwen4_diffusion/train/distill_data.py` produces shards with `input_ids`, `attention_mask`, `loss_mask`, `teacher_topk_ids`, and `teacher_topk_logprobs`; `trainer.py` trains LoRA adapters with shifted masked cross-entropy plus top-k teacher KL, freeze audits, checkpoint resume, HF upload, RAM watchdog, and GitHub dispatch payload support.
8. **Mobile packaging.** `qwen4_diffusion/export/mobile_pack.py` quantizes the LoRA adapter to Q4_0, writes and verifies a GGUF v3 LoRA adapter, generates the selective IQ4_XS/IQ2_S manifest for the 40-layer × 256-expert Qwen4 MoE anatomy with 82 MB target reporting, and compiles/runs the C99 ABI probe.

---

## Repository layout

```text
qwen4dro/
├── .github/
│   └── workflows/
│       ├── ci.yml                      # ubuntu-latest Triton/PyTorch/C99 + macos-15 MLX/Metal
│       └── release_mobile.yml          # dispatch -> HF adapter -> mobile_pack + benchmark -> release
├── README.md                           # this architecture and operations guide
├── include/
│   └── qwen4_diffusion_abi.h           # C99 ABI header (VTCM 8 MB, UFS 4.0, descriptors)
├── notebooks/
│   └── colab_pro_pipeline.ipynb        # Colab Pro teacher distillation + LoRA training pipeline
├── pyproject.toml                      # package metadata (qwen4-hybrid-diffusion)
├── qwen4_diffusion/
│   ├── __init__.py                     # Qwen4Config, constants, backend resolution
│   ├── export/
│   │   └── mobile_pack.py              # Q4_0 LoRA GGUF + IQ4_XS/IQ2_S manifest + ABI probe
│   ├── inference/
│   │   └── speculative_diffusion.py    # MTP + PLE 16-token block denoiser and host simulation
│   ├── io/
│   │   └── gguf_reader.py              # GGUF v3 reader/writer + anatomy validation
│   ├── kernels/
│   │   ├── gsq_triton.py               # GSQ IQ3_XXS/Q8_0 reference + Triton kernels
│   │   └── gsq_metal.py                # GSQ IQ3_XXS/Q8_0 reference + MLX/Metal kernels
│   ├── model/
│   │   ├── deltanet.py                 # gated DeltaNet recurrent block
│   │   └── sparse_attn.py              # sparse attention history + active blocks
│   └── train/
│       ├── distill_data.py             # Shared Context shards + teacher trajectory pipeline
│       └── trainer.py                  # LoRA distillation trainer + checkpoint/HF/dispatch
└── scripts/                            # currently empty; planned benchmark_mobile_sim.py
```

---

## Local setup

```bash
git clone https://github.com/lwar780/qwen4dro.git
cd qwen4dro

python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip

# Core (priority 1 mobile path works with NumPy alone)
python -m pip install numpy

# Priority 2: Apple Silicon MLX/Metal
python -m pip install "mlx>=0.18"

# Priority 3: CUDA / Triton / Colab training and release tooling
python -m pip install "torch>=2.4" "triton>=3.0" safetensors huggingface_hub pytest

# Install the package
python -m pip install -e ".[dev]"
```

Fast priority-1 mobile dry-run sequence (no device or network required):

```bash
python -m qwen4_diffusion.export.mobile_pack --dry-run --out-dir /tmp/qwen4_mobile_pack --version ci --target-mb 82 --check-abi
python -m qwen4_diffusion.inference.speculative_diffusion --dry-run --blocks 2 --passes 1 --backend numpy
```

Dry runs validate configuration, imports, manifest paths, ABI layout, and backend selection only. They never download base weights or adapters and never require an accelerator.

---

## CI operations

`ci.yml` runs on pushes to `main`, pull requests targeting `main`, and manual `workflow_dispatch`. It uses read-only repository permissions and a concurrency group that cancels superseded runs on the same ref.

### Job 1: Linux Triton/PyTorch/C99 ABI (`ubuntu-latest`)

The job installs Python 3.11, CPU PyTorch from the official CPU wheel index, Triton, and project dependencies. It then:

1. Prints PyTorch and Triton versions and confirms both import cleanly.
2. Imports `qwen4_diffusion`.
3. Runs the landed module dry-run matrix:

   ```bash
   python -m qwen4_diffusion.export.mobile_pack --dry-run --out-dir /tmp/qwen4_mobile_pack --version ci --target-mb 82 --check-abi
   python -m qwen4_diffusion.inference.speculative_diffusion --dry-run --blocks 2 --passes 1 --backend numpy
   python -m qwen4_diffusion.model.deltanet --dry-run --backend auto
   python -m qwen4_diffusion.model.sparse_attn --dry-run --backend auto
   python -m qwen4_diffusion.kernels.gsq_triton --dry-run
   python -m qwen4_diffusion.kernels.gsq_metal --dry-run
   python -m qwen4_diffusion.io.gguf_reader --dry-run --json
   python -m qwen4_diffusion.train.distill_data --dry-run --output-dir /tmp/qwen4_distill_dryrun --num-shards 1
   python -m qwen4_diffusion.train.trainer --dry-run --steps 1 --output-dir /tmp/qwen4_train_dryrun --no-dispatch
   ```

4. For each `include/*.h` header, generates a tiny C99 smoke translation unit that includes the header, then compiles, links, and runs it with the strict command:

   ```bash
   printf '#include <stddef.h>\n#include <stdint.h>\n#include "%s"\nint main(void) { return 0; }\n' 'qwen4_diffusion_abi.h' > /tmp/qwen4_abi_smoke.c
   cc -std=c99 -Wall -Wextra -Werror -pedantic -Iinclude /tmp/qwen4_abi_smoke.c -o /tmp/qwen4_abi_smoke
   /tmp/qwen4_abi_smoke
   ```

   Compiling a generated source file instead of the header directly avoids the `#pragma once in main file` warning that strict `-Werror` builds turn into an error.
5. Runs `python -m pytest -q` when a `tests/` directory exists.

The CPU runner is sufficient because dry runs verify Triton/PyTorch wiring, ABI layout, and argument handling without launching GPU kernels. A missing or empty `include/` directory fails the job deliberately so the C99 ABI cannot silently disappear.

### Job 2: macOS 15 Apple Silicon MLX/Metal (`macos-15`)

The job installs Python 3.11, PyTorch, MLX, and project dependencies. It then:

1. Confirms `platform.machine() == "arm64"`.
2. Confirms `mlx.core.metal.is_available()` is true.
3. Runs the same module dry-run matrix listed above.
4. Runs `python -m pytest -q` when a `tests/` directory exists.

Both jobs share identical dry-run commands so a CLI or manifest change is validated on both PyTorch/Triton and MLX/Metal environments immediately.

---

## GitHub secrets setup

Configure repository secrets under **Settings → Secrets and variables → Actions → Repository secrets**. The CLI equivalents below use the GitHub CLI.

| Secret | Required by | Purpose |
| --- | --- | --- |
| `HF_TOKEN` | `release_mobile.yml`, `notebooks/colab_pro_pipeline.ipynb`, `trainer.py` | Hugging Face read/write token used by `snapshot_download` to fetch adapters/base files and by training jobs to upload checkpoints and shards. |
| `GITHUB_PAT` | Colab/mobile dispatch tooling, `trainer.py` dispatch sender | Fine-grained personal access token scoped to `lwar780/qwen4dro` with contents write permission. Used to send `repository_dispatch` events (`qwen4_adapter_ready` or `qwen4-training-complete`) and other GitHub API calls from training, Colab, or mobile build environments. |
| `GITHUB_TOKEN` | `release_mobile.yml` | Provided automatically by GitHub Actions. The release job requests `contents: write` so `gh release create`, `gh release upload`, and `gh release edit` can publish assets without any additional PAT. |

### Creating and registering `HF_TOKEN`

1. Create a Hugging Face token at `https://huggingface.co/settings/tokens` with read access to the adapter repository and base model, plus write access if the training job uploads checkpoints or shards.
2. Register it in GitHub:

   ```bash
   gh secret set HF_TOKEN --repo lwar780/qwen4dro --body "<hf-token>"
   ```

3. Store the same value in Colab Secrets as `HF_TOKEN` for `notebooks/colab_pro_pipeline.ipynb`.

### Creating and registering `GITHUB_PAT`

1. Create a fine-grained personal access token scoped to `lwar780/qwen4dro` with `Contents: read and write` (the permission needed to post `repository_dispatch` and read repository metadata).
2. Register it as a repository secret:

   ```bash
   gh secret set GITHUB_PAT --repo lwar780/qwen4dro --body "<github-pat>"
   ```

3. Store the same value in Colab Secrets as `GITHUB_PAT`. The notebook reads `google.colab.userdata.get("GITHUB_PAT")` with an environment fallback and never prints the value.
4. Verify the secret name exists (values are never printed):

   ```bash
   gh secret list --repo lwar780/qwen4dro
   ```

### Triggering a release from a training or mobile job

Use `GITHUB_PAT` only for the dispatch call:

```bash
curl -fsS -X POST \
  -H "Accept: application/vnd.github+json" \
  -H "Authorization: Bearer ${GITHUB_PAT}" \
  -H "X-GitHub-Api-Version: 2022-11-28" \
  https://api.github.com/repos/lwar780/qwen4dro/dispatches \
  -d '{
    "event_type": "qwen4_adapter_ready",
    "client_payload": {
      "adapter_repo": "lwar780/qwen4dro-adapter",
      "adapter_revision": "main",
      "base_model": "Qwen/Qwen4-Image",
      "version": "v0.1.0",
      "quant": "q4_0",
      "benchmark_steps": "4"
    }
  }'
```

The Colab notebook and `trainer.py` also support the `qwen4-training-complete` event type for completion notifications. Both event types are accepted by `release_mobile.yml`.

### Secret hygiene

- Pull requests from forks do not receive repository secrets. Both CI jobs are designed to pass without any secrets.
- Keep `HF_TOKEN` and `GITHUB_PAT` scoped to the minimum required permissions; never commit either value.
- Never echo secrets in workflow or notebook logs. The release workflow passes `HF_TOKEN` only through `env:` to the download and pack steps; the notebook reports only boolean configuration status for `HF_TOKEN` and `GITHUB_PAT`.
- Repository `GITHUB_TOKEN` permissions are least-privilege: top-level `contents: read`, elevated to `contents: write` only on the release job. `GITHUB_TOKEN` is used for release publication; `GITHUB_PAT` is for external dispatch and automation.

---

## Speculative serving modes: baseline MTP vs DFlash2 block diffusion

The Mac baseline service (`~/bin/qwen4`, port 8092) runs autoregressive Qwen4 with the built-in MTP head. For block-diffusion drafting, use a DFlash2 drafter with stock `llama-server`; the target model verifies each drafted block and commits the accepted prefix.

`scripts/serve_qwen4_spec.sh` launches any of the three modes with the same memory-safe flags:

```bash
# Baseline built-in MTP (port 8092 by default)
scripts/serve_qwen4_spec.sh baseline 8092

# DFlash2 block-diffusion drafter (default n-max=3 on this target)
scripts/serve_qwen4_spec.sh dflash2 8093

# Vanilla decoding: no speculative flags, default alias qwen4-vanilla, no drafter needed
QWEN4_BATCH_INVARIANT=1 scripts/serve_qwen4_spec.sh vanilla 8092
```

Only one full Qwen4 server should run on a 36 GB M3 Pro at a time. Stop the baseline service before launching the alternate mode. Configure paths and behavior with `QWEN4_MODEL`, `QWEN4_PLE`, `QWEN4_DRAFTER`, `QWEN4_LORA`, `QWEN4_CTX`, `QWEN4_NMAX`, `QWEN4_ADAPTIVE`, `QWEN4_P_MIN`, `QWEN4_N_MIN`, `QWEN4_BATCH_INVARIANT`, `QWEN4_EXTRA_ARGS`, `QWEN4_ALIAS`, and `LLAMA_SERVER`; inspect `scripts/serve_qwen4_spec.sh --help` for details.

Adaptive drafting and confidence pruning use flags from llama.cpp PR 565 (`--spec-draft-adaptive`, an acceptance-rate-adaptive draft-length policy) and PR 25246 (`--spec-draft-p-min` and `--spec-draft-n-min`, per-token confidence pruning with a minimum draft length). Stock `llama-server` does not support `--spec-draft-adaptive`; the serve script probes `llama-server --help` and fails with a pointer to `scripts/build_llama_cpp_adaptive.sh` if the chosen binary lacks it. Build the patched binary with that script, then point `LLAMA_SERVER` at it:

```bash
# Build a patched llama-server with adaptive drafting support
scripts/build_llama_cpp_adaptive.sh

# Run DFlash2 with adaptive n-max (default n_max=7 when QWEN4_NMAX is unset)
QWEN4_ADAPTIVE=1 LLAMA_SERVER="$HOME/src/llama.cpp-adaptive/build/bin/llama-server" \
  scripts/serve_qwen4_spec.sh dflash2 8093

# Add confidence pruning and a minimum draft length
QWEN4_ADAPTIVE=1 QWEN4_P_MIN=0.30 QWEN4_N_MIN=2 \
  LLAMA_SERVER="$HOME/src/llama.cpp-adaptive/build/bin/llama-server" \
  scripts/serve_qwen4_spec.sh dflash2 8093
```

With `QWEN4_ADAPTIVE=1`, DFlash2 defaults to `n_max=7` (instead of 3) so the adaptive policy has room to grow or shrink; an explicit `QWEN4_NMAX` always overrides the default. `QWEN4_P_MIN` maps to `--spec-draft-p-min VALUE` and `QWEN4_N_MIN` maps to `--spec-draft-n-min VALUE` when non-empty; both are passed through unchanged. The serve script still works with the stock binary when `QWEN4_ADAPTIVE` is unset/0.

### Batch-invariant greedy verification and external vanilla reference

Speculative decoding is only quality-equivalent to vanilla decoding when greedy verification is bitwise repeatable across batch shapes. Set `QWEN4_BATCH_INVARIANT=1` to pass `--batch-invariant` to `llama-server`; the serve script probes the selected binary's `--help` (skipped for the basename `echo` test stub) and exits nonzero with a clear message if the binary does not advertise the flag. Use the same setting when generating a vanilla reference and when sweeping speculative configs so draft verification and vanilla target logits follow the same batch-invariant kernels.

Reliability-gated sweep flow with an external vanilla reference (same suite, thinking mode, context, and LoRA):

```bash
# 1. Start a vanilla batch-invariant reference server (no speculative flags).
QWEN4_BATCH_INVARIANT=1 scripts/serve_qwen4_spec.sh vanilla 8092

# 2. In another shell, capture the reference report with qwen4_spec_bench.py.
python scripts/qwen4_spec_bench.py --url http://127.0.0.1:8092 --model qwen4-vanilla \
  --suite full --thinking off --out /tmp/qwen4_vanilla_ref.json

# 3. Stop the vanilla server, then run the sweep against the external report.
QWEN4_BATCH_INVARIANT=1 python scripts/qwen4_spec_sweep.py --port 8093 \
  --suite full --thinking off --reference-json /tmp/qwen4_vanilla_ref.json \
  --out /tmp/qwen4_sweep_external.json
```

With `--reference-json PATH`, the sweep loads the prior `qwen4_spec_bench.py` JSON report's `results` list and labels the quality reference `external` instead of using in-run `fixed3`; exact-match, truncated counts, similarity, speedup, and per-class regression gate checks all compare against that external report. Without `--reference-json`, the default in-run `fixed3` reference behavior is unchanged. `--mode vanilla` or `--mode baseline` can also launch those serve modes from the sweep itself (default `--mode dflash2`), but the reliability reference is normally produced by `qwen4_spec_bench.py` against a manually launched batch-invariant vanilla server as above.

`scripts/qwen4_spec_bench.py` posts a generic prompt suite to any OpenAI-compatible endpoint, records tok/s, wall-clock tok/s, draft acceptance, and finish reason, and can compare outputs against a saved JSON report. By default it disables model thinking via `chat_template_kwargs {"enable_thinking": false}` so quality compares final answers/content rather than mid-reasoning traces; use `--thinking on` to enable thinking or `--thinking default` to omit the kwargs. Its default remains the original four-prompt flow for backwards compatibility; `--suite full` switches to `scripts/qwen4_eval_prompts.json`, a stratified PII-free suite with three prompts each for code, JSON, reasoning, and prose plus one programmatically generated ~2.5k-token long-context fact/question case:

```bash
# Original 4-prompt flow (default)
python scripts/qwen4_spec_bench.py --url http://127.0.0.1:8093 --model qwen4-dflash2 --out /tmp/dflash2.json
# Stratified suite with per-class metrics input
python scripts/qwen4_spec_bench.py --url http://127.0.0.1:8093 --model qwen4-dflash2 --suite full --out /tmp/dflash2_full.json
python scripts/qwen4_spec_bench.py --url http://127.0.0.1:8092 --model qwen4-davidau --reference /tmp/dflash2.json
```

`scripts/qwen4_spec_sweep.py` runs the fixed and adaptive configs sequentially on one port: it starts the selected server (`--mode dflash2|vanilla|baseline`, default `dflash2`), waits for `/health`, runs the full stratified prompt suite greedily (`temperature=0`), terminates the server, and repeats. The default sweep covers `fixed3`, `fixed7`, `fixed7_p30`, `fixed7_p50`, `adaptive7`, `adaptive7_p30`, and `adaptive7_p50` (p_min/n_min behavior first, then adaptive configs), and supports an optional fifth `nmin` field (`name:nmax:adaptive:pmin:nmin`), for example `fixed7_nmin2_p30:7:0:0.30:2`. It runs with thinking off by default (`--thinking on` overrides), compares every config against `fixed3` from the same run and suite (or against a prior JSON report via `--reference-json PATH`, reference name `external`), reports per-class exact-match count, truncated-answer count, mean/min difflib similarity, draft acceptance rate, and wall-clock tok/s plus speedup, and prints compact Markdown tables and PASS/FAIL per config. The quality gate defaults are mean similarity >= 0.97, min prompt similarity >= 0.90, overall speedup >= 1.0, and no per-class speedup regression worse than 10%; override with `--min-mean-similarity`, `--min-prompt-similarity`, `--min-speedup`, and `--max-class-regression`, or disable with `--no-gate`. It refuses to start if the baseline port 8092 is healthy (run `~/bin/qwen4 stop` first) or if the target port is already listening, and writes JSON to `--out`:

```bash
# Homebrew binary sweep (non-adaptive fixed/p_min/n_min configs)
LLAMA_SERVER=/opt/homebrew/bin/llama-server \
  python scripts/qwen4_spec_sweep.py --no-adaptive --port 8093 \
  --out /tmp/qwen4_sweep_homebrew.json

# Patched-binary sweep (adaptive path; build first with build_llama_cpp_adaptive.sh)
LLAMA_SERVER="$HOME/src/llama.cpp-adaptive/build/bin/llama-server" \
  python scripts/qwen4_spec_sweep.py --port 8093 \
  --out /tmp/qwen4_sweep_adaptive.json

# Custom configs/filters and a no-server dry validation
python scripts/qwen4_spec_sweep.py --configs "fixed3:3:0:0,adaptive7_p30:7:1:0.30" \
  --dry-run
python scripts/qwen4_spec_sweep.py --no-pmin --no-adaptive --dry-run
```

Run the homebrew and patched-binary sweeps as separate sequential invocations with the baseline service stopped, then restore the baseline afterward; never run two Qwen4 servers concurrently on this 36 GB machine.

Measured on an M3 Pro with matched 8k-context server flags and the `vc-omp` LoRA: baseline MTP `n_max=1` averaged 43.55 tok/s (115/135 drafts accepted); DFlash2 `n_max=3` averaged 51.95 tok/s (164/256 drafts accepted), a 19.3% average gain with code/JSON/reasoning responses 28–30% faster and semantically equivalent outputs. An `n_max` sweep gave 52.47 / 51.33 / 32.27 tok/s for 3 / 7 / 15; higher `n_max` over-drafts and hurts speed on this target. Adaptive and p-min/n-min behavior is target- and prompt-dependent; run `scripts/qwen4_spec_sweep.py` locally for measured adaptive numbers rather than assuming a speedup from the fixed-mode results above.

---

## M3 Pro MLX/Metal workflow (priority 2)

Apple Silicon Macs use the MLX backend and Metal device through `mlx.core`.

1. Install Xcode Command Line Tools and an arm64 Python 3.11+ interpreter.
2. Create a virtual environment and install dependencies:

   ```bash
   python3.11 -m venv .venv
   source .venv/bin/activate
   python -m pip install --upgrade pip
   python -m pip install numpy "mlx>=0.18" "torch>=2.4" safetensors huggingface_hub pytest
   python -m pip install -e ".[dev]"
   ```

3. Verify the Metal device:

   ```bash
   python - <<'PY'
   import platform
   import mlx.core as mx

   print("machine:", platform.machine())
   print("metal available:", mx.metal.is_available())
   assert platform.machine() == "arm64"
   assert mx.metal.is_available()
   PY
   ```

4. Run the priority-2 Metal and MLX checks:

   ```bash
   python -m qwen4_diffusion.model.deltanet --dry-run --backend mlx
   python -m qwen4_diffusion.model.sparse_attn --dry-run --backend mlx
   python -m qwen4_diffusion.kernels.gsq_metal --dry-run --prefer-metal
   python -m qwen4_diffusion.train.trainer --dry-run --backend mlx --steps 1 --output-dir /tmp/qwen4_train_mlx --no-dispatch
   python -m qwen4_diffusion.export.mobile_pack --dry-run --out-dir /tmp/qwen4_mobile_pack --version ci --target-mb 82 --check-abi
   python -m qwen4_diffusion.inference.speculative_diffusion --dry-run --blocks 2 --passes 1 --backend numpy
   ```

5. For real runs, keep batch size and sequence length within unified memory. The MLX backend allocates from shared CPU/GPU memory; monitor memory pressure and reduce block counts or precision if the process is paged.
6. Local mobile bundles produced on the M3 Pro use the same `python -m qwen4_diffusion.export.mobile_pack` and `python -m qwen4_diffusion.inference.speculative_diffusion` interfaces as the mobile-first workflow, so Hexagon bundles can be validated locally before dispatch or release.

The `macos-15` CI job reproduces the same MLX/Metal environment on GitHub-hosted Apple Silicon runners.

---

## Colab Pro workflow (priority 3)

`notebooks/colab_pro_pipeline.ipynb` provides the end-to-end Colab Pro GPU pipeline.

1. Open the notebook in Colab Pro with a GPU runtime (T4, L4, or A100 depending on plan and availability).
2. The notebook loads `HF_TOKEN` and `GITHUB_PAT` from Colab Secrets (`google.colab.userdata`) with an environment fallback and reports only whether each secret is configured. It never prints secret values.
3. It configures paths, clones `https://github.com/lwar780/qwen4dro.git`, and checks the GPU.
4. It builds `llama.cpp` with CUDA support for the teacher trajectory server.
5. It starts `llama-server` and runs the Shared Context distillation data pipeline (`qwen4_diffusion.train.distill_data`), producing shards with teacher top-k logprobs.
6. It trains or resumes the LoRA adapter with `qwen4_diffusion.train.trainer`; backend auto-selection follows `torch` (CUDA/Triton) → MLX (Metal) → NumPy.
7. It verifies checkpoint artifacts with `load_safetensors` without printing secrets.
8. It sends a GitHub `repository_dispatch` notification using `GITHUB_PAT` and the `qwen4-training-complete` event type (or `qwen4_adapter_ready` when publishing an adapter for mobile release).

Colab runtimes are ephemeral, so write checkpoints to mounted Google Drive or upload directly to Hugging Face. Useful local checks:

```bash
python -c "import torch, triton; print(torch.__version__, torch.cuda.is_available(), triton.__version__)"
python -m qwen4_diffusion.train.distill_data --dry-run --output-dir /tmp/qwen4_distill_dryrun --num-shards 1
python -m qwen4_diffusion.train.trainer --dry-run --backend torch --steps 1 --output-dir /tmp/qwen4_train_dryrun --no-dispatch
python -m qwen4_diffusion.export.mobile_pack --dry-run --out-dir /tmp/qwen4_mobile_pack --version ci --target-mb 82 --check-abi
```

---

## Mobile release

`release_mobile.yml` is the single release path for mobile artifacts.

### Triggers

| Trigger | Configuration | Use |
| --- | --- | --- |
| `repository_dispatch` | `types: [qwen4_adapter_ready, qwen4-training-complete]` | Sent by training/Colab/mobile automation using `GITHUB_PAT` after an adapter is uploaded or a training pipeline completes. |
| `workflow_dispatch` | Manual inputs for adapter repository, revision, base model, version, quant profile label, and benchmark blocks. | Rebuild or publish a release manually. |

### Payload contract

| Payload field | Required | Default | Notes |
| --- | --- | --- | --- |
| `adapter_repo` | No | `lwar780/qwen4dro-adapter` | Must match `owner/repo`. |
| `adapter_revision` | No | `main` | Branch, tag, or commit passed to `snapshot_download`. |
| `base_model` | No | `Qwen/Qwen4-Image` | Recorded in release metadata and notes; must match `owner/repo`. |
| `version` | No | `mobile-<run_number>` | A leading `v` is added when missing; used as the release tag. |
| `quant` | No | `q4_0` | Metadata label for the manifest profile. Accepted: `q4_0`, `iq4_xs`, `iq2_s`, `int4`, `int8`, `fp16`. The packer always emits Q4_0 LoRA with IQ4_XS/IQ2_S manifest. |
| `benchmark_steps` | No | `4` | Positive integer mapped to `--blocks` for the speculative-diffusion benchmark. |

All values are validated in the `Resolve and validate release metadata` step before any download or pack work starts. Invalid repository names, revisions, tags, quant labels, or block counts abort the workflow immediately.

### Manual dispatch example

```bash
gh workflow run release_mobile.yml \
  --repo lwar780/qwen4dro \
  --ref main \
  -f adapter_repo=lwar780/qwen4dro-adapter \
  -f adapter_revision=main \
  -f base_model=Qwen/Qwen4-Image \
  -f version=v0.2.0 \
  -f quant=q4_0 \
  -f benchmark_steps=4
```

### Workflow steps and artifacts

1. Runs on `macos-15` with Python 3.11, PyTorch, MLX, and the project package.
2. Downloads the adapter with `huggingface_hub.snapshot_download` into `artifacts/adapter` using `HF_TOKEN`, then resolves the first `.safetensors` or `.npz` file as `ADAPTER_FILE`. The workflow fails clearly if no adapter file is present.
3. Runs the actual landed CLIs:

   ```bash
   python -m qwen4_diffusion.export.mobile_pack \
     --adapter "${ADAPTER_FILE}" \
     --out-dir dist/mobile \
     --version "${TAG}" \
     --target-mb 82 \
     --check-abi \
     2>&1 | tee logs/mobile_pack.log

   python -m qwen4_diffusion.inference.speculative_diffusion \
     --dry-run \
     --blocks "${BENCHMARK_STEPS}" \
     --passes 2 \
     --backend numpy \
     > reports/benchmark.json 2> logs/benchmark.stderr.log
   cat reports/benchmark.json logs/benchmark.stderr.log > logs/benchmark.log
   ```

4. Appends a Markdown summary containing metadata, the full `mobile_pack` log, and the full benchmark log to `$GITHUB_STEP_SUMMARY`.
5. Packages `dist/mobile` as `dist/qwen4-mobile-${TAG}.tar.gz` and writes `dist/qwen4-mobile-${TAG}.tar.gz.sha256`.
6. Uploads the workflow artifact `qwen4-mobile-${TAG}` containing the tarball, checksum, bundle contents, benchmark JSON, and logs.
7. Publishes or updates the GitHub Release for the resolved tag with:
   - `qwen4-mobile-${TAG}.tar.gz`
   - `qwen4-mobile-${TAG}.tar.gz.sha256`
   - `dist/mobile/manifest.json` when present
   - `dist/mobile/abi_report.json` when present
   - `reports/benchmark.json` when present

Existing releases for the same tag are updated with `--clobber` and regenerated notes, so retries are idempotent. Newly created release tags use `--target "${GITHUB_SHA}"`, so the tag points to the exact commit that built and verified the bundle even when the workflow is dispatched against a non-default ref. Release publication requires `contents: write`, requested only by the `release-mobile` job.

---

## ABI porting

The C99 ABI under `include/qwen4_diffusion_abi.h` lets native and mobile runtimes integrate with Qwen4 kernels and model metadata without depending on Python or PyTorch.

### ABI rules

- Headers compile as strict C99: `-std=c99 -Wall -Wextra -Werror -pedantic`.
- Public constants include `QWEN4_ABI_VERSION` (`0x04000000`), `QWEN4_ABI_MAGIC` (`0x34574E51`), page/UFS alignment (`4096`), cacheline size (`64`), VTCM bytes (`8 MiB`), block tokens (`16`), MTP draft tokens (`3`), total layers (`40`), DeltaNet layers (`30`), sparse-attention layers (`10`), routed experts (`256`), top-k (`8`), and quantization block sizes.
- Public structs: `qwen4_tensor_desc_t` (64 bytes), `qwen4_layer_desc_t` (128 bytes), `qwen4_vtcm_tile_t`, `qwen4_ufs_extent_t` (64 bytes), `qwen4_block_plan_t` (64 bytes), and `qwen4_mobile_manifest_t` (128 bytes).
- Use fixed-width integer types from `<stdint.h>` (`uint8_t`, `int32_t`, `uint64_t`) for all wire-visible fields.
- Do not expose C `bool`, `long`, bitfields, or compiler-specific packing in public structs. Use `int32_t` flags and explicit reserved fields.
- Keep field order, alignment, and enum values stable once released. Append new fields at the end behind a reserved region and bump the ABI version macro.
- Prefer opaque handles (`typedef struct qwen4_context qwen4_context;`) for objects whose layout may evolve.
- Prefix all public symbols with `qwen4_` and guard declarations with `extern "C"` where C++ consumers are expected.
- Document ownership for every pointer: caller-owned, library-owned, or borrowed for the duration of a call.
- Keep tensor descriptor strides and dtypes in explicit fields; never infer layout from pointer arithmetic across the ABI boundary.

### Porting a new backend

1. Read `include/qwen4_diffusion_abi.h` and implement the declared descriptor conversion, capability query, kernel dispatch, and error reporting functions.
2. Map backend errors to the documented status enum and never leak backend-native handles across the ABI.
3. Add compile-time layout checks in a small C test using C99-compatible `typedef char qwen4_size_check[(condition) ? 1 : -1];` assertions, and run `python -m qwen4_diffusion.export.mobile_pack --dry-run --check-abi` so the Python mirror and C header are compared automatically.
4. Compile a generated smoke translation unit for every header with the same command CI uses (never compile the header directly as a main file under `-Werror`):

   ```bash
   printf '#include <stddef.h>\n#include <stdint.h>\n#include "%s"\nint main(void) { return 0; }\n' 'qwen4_diffusion_abi.h' > /tmp/qwen4_abi_smoke.c
   cc -std=c99 -Wall -Wextra -Werror -pedantic -Iinclude /tmp/qwen4_abi_smoke.c -o /tmp/qwen4_abi_smoke
   /tmp/qwen4_abi_smoke
   ```

5. Validate numeric parity against the reference backend and the mobile manifest's ABI report before publishing bundles. Record kernel name, backend version, and device class in benchmark output.
6. When changing the ABI, update the header, the Python mirror in `mobile_pack.py`, and the mobile manifest ABI version in the same change so `release_mobile.yml` cannot publish a mismatched bundle.

Porting checklist:

- [ ] Headers pass strict C99 smoke compilation and linking.
- [ ] `mobile_pack --dry-run --check-abi` reports `ok`.
- [ ] Public structs use fixed-width types and stable ordering.
- [ ] New symbols use the `qwen4_` prefix.
- [ ] Error codes map to documented status values.
- [ ] VTCM working set stays within 8 MB and UFS extents stay 4 KiB aligned.
- [ ] Smoke program links and runs on the target compiler.
- [ ] Parity check passes for Q4_0/Q8_0/IQ3_XXS/IQ4_XS/IQ2_S paths.
- [ ] Benchmark JSON includes backend and ABI version fields.

---

## Quantization formats

Quantization is selected inside `qwen4_diffusion.export.mobile_pack` and `qwen4_diffusion.io.gguf_reader`, and recorded in `manifest.json` and the release summary.

| Format | Block geometry | Runtime / role |
| --- | --- | --- |
| `Q4_0` | 18 bytes / 32 weights: fp16 scale + 16 nibbles, `(v - 8) * scale` | Mobile LoRA adapter format; target ~82 MB LoRA payload. |
| `Q8_0` | 34 bytes / 32 weights: fp16 scale + 32 signed int8 values | GSQ kernel reference; PLE external `ngram-Q8_0.gguf` table. |
| `IQ3_XXS` | 98 bytes / 256 weights: fp16 scale + 96 bytes of 3-bit indices; 8-level Lloyd-Max GSQ grid | GSQ-RCO kernel path (Triton / MLX Metal / NumPy reference) used in GGUF expert tensors. |
| `IQ4_XS` | 136 bytes / 256 weights | Selective base re-quantization manifest for shared/attention/router tensors (target `IQ4_XS`). |
| `IQ2_S` | 82 bytes / 256 weights | Selective base re-quantization manifest for routed expert tensors; enumerated per layer/expert for the 40-layer × 256-expert anatomy. |
| `fp16` / `bf16` / `fp32` | Per-tensor floating point | Reference training/inference precision; `fp32` is for numerical debugging. |

### Manifest requirements

Every mobile bundle must include `manifest.json` with schema `qwen4-mobile-manifest-v1` and at least:

- `schema`: `qwen4-mobile-manifest-v1`.
- `version`: release tag/version recorded by `mobile_pack`.
- `generated_by`: `qwen4_diffusion.export.mobile_pack`.
- `quant_block_sizes`: block bytes and weights for Q4_0, Q8_0, IQ3_XXS, IQ4_XS, and IQ2_S.
- `q4_0_lora_bytes`, `q4_0_lora_file_bytes`, `q4_0_lora_tensor_bytes`, `target_bytes`, `target_mb` (82), `actual_bytes`, `actual_mb`, `delta_bytes`, `target_tolerance`, `within_target_tolerance`, `within_budget`.
- `iq4_xs_tensor_count`, `iq2_s_tensor_count`, `total_quantized_tensor_count`, `adapted_lora_tensor_count`.
- `layers` and `routed_experts` (per-layer expert indices for the 40-layer × 256-expert Qwen4 MoE anatomy).
- `ple`: Q8_0 external `ngram-Q8_0.gguf`, table bytes, row/page bytes, cache bytes.
- `mobile`: device `Xiaomi 15`, SoC `Snapdragon 8 Elite`, NPU `Hexagon v79`, RAM, LPDDR5X bandwidth, `vtcm_bytes` 8 MiB, UFS 4.0 bandwidth and 4 KiB alignment, ABI version and magic.
- `lora`: Q4_0 GGUF name, rank, alpha, tensor count, file/tensor bytes.
- `sha256`: integrity hash over the canonical manifest payload.

Quantization choice rules:

1. Mobile LoRA adapters are always Q4_0 with `--target-mb 82`; `mobile_pack` reports actual size, delta, and tolerance status.
2. Base re-quantization in the manifest is selective: IQ4_XS for shared/attention/router tensors and IQ2_S for routed expert tensors; `mobile_pack` validates the expected tensor counts per layer and expert.
3. PLE n-gram tables remain external Q8_0 data (`ngram-Q8_0.gguf`) and are not folded into the LoRA GGUF.
4. Never mix incompatible quantization block layouts inside one GGUF; `gguf_reader` and `mobile_pack` validate block geometry and anatomy before packaging.
5. Record the quant profile label in the release dispatch payload so the published release tag and manifest stay traceable to the adapter revision.

---

## CLI verification matrix

Run these commands from the repository root. Dry runs must exit `0` with no network access and no model weight downloads.

| Area | Command | Expected result |
| --- | --- | --- |
| Package import | `python -c "import qwen4_diffusion"` | Exits `0` and imports the Qwen4-only package. |
| Mobile pack dry run (priority 1) | `python -m qwen4_diffusion.export.mobile_pack --dry-run --out-dir /tmp/qwen4_mobile_pack --version ci --target-mb 82 --check-abi` | Emits GGUF, manifest, and ABI report; `ok` is true. |
| Mobile pack live | `python -m qwen4_diffusion.export.mobile_pack --adapter artifacts/adapter/adapter.safetensors --out-dir dist/mobile-hexagon-v79 --version v0.1.0 --target-mb 82 --check-abi` | Writes `qwen4_lora_q4_0_v0.1.0.gguf`, `manifest.json`, `abi_report.json`; exits `0`. |
| Speculative diffusion dry run | `python -m qwen4_diffusion.inference.speculative_diffusion --dry-run --blocks 2 --passes 1 --backend numpy` | Emits acceptance and throughput telemetry; exits `0`. |
| Planned host simulator (deferred) | `python scripts/benchmark_mobile_sim.py --bundle dist/mobile-hexagon-v79 --output reports/benchmark_mobile_sim.json` | Deferred until `scripts/benchmark_mobile_sim.py` lands; not run by CI yet. |
| DeltaNet dry run | `python -m qwen4_diffusion.model.deltanet --dry-run --backend auto` | Validates recurrent state and backend; exits `0`. |
| Sparse attention dry run | `python -m qwen4_diffusion.model.sparse_attn --dry-run --backend auto` | Validates causal history and active blocks; exits `0`. |
| GSQ Triton dry run | `python -m qwen4_diffusion.kernels.gsq_triton --dry-run` | Runs NumPy reference and optional Triton parity; exits `0`. |
| GSQ Metal dry run | `python -m qwen4_diffusion.kernels.gsq_metal --dry-run` | Runs NumPy reference and optional Metal parity; exits `0`. |
| GGUF reader dry run | `python -m qwen4_diffusion.io.gguf_reader --dry-run --json` | Builds and audits synthetic GGUF anatomy; prints valid JSON; exits `0`. |
| Distillation data dry run | `python -m qwen4_diffusion.train.distill_data --dry-run --output-dir /tmp/qwen4_distill_dryrun --num-shards 1` | Emits offline synthetic shards and manifest; exits `0`. |
| Trainer dry run | `python -m qwen4_diffusion.train.trainer --dry-run --steps 1 --output-dir /tmp/qwen4_train_dryrun --no-dispatch` | Runs offline steps, checkpoint reload, and dispatch payload construction; exits `0`. |
| C99 header check | Generate a smoke TU including each header: `printf '#include <stddef.h>\n#include <stdint.h>\n#include "%s"\nint main(void) { return 0; }\n' '<header-name>' > /tmp/qwen4_abi_smoke.c && cc -std=c99 -Wall -Wextra -Werror -pedantic -Iinclude /tmp/qwen4_abi_smoke.c -o /tmp/qwen4_abi_smoke && /tmp/qwen4_abi_smoke` | No warnings or errors for every header under `include/`; avoids `#pragma once in main file`. |
| C99 smoke run | `cc -std=c99 -Wall -Wextra -Werror -pedantic -Iinclude /tmp/qwen4_abi_smoke.c -o /tmp/qwen4_abi_smoke && /tmp/qwen4_abi_smoke` | Compiles, links, and exits `0`. |
| Unit tests | `python -m pytest -q` | Passes when `tests/` is present; CI enforces this on both jobs. |
| Release dispatch | `gh workflow run release_mobile.yml --repo lwar780/qwen4dro -f version=v0.1.0 -f quant=q4_0` | Queues `release_mobile.yml`; release job publishes the versioned tag. |
| Release verification | `gh release view v0.1.0 --repo lwar780/qwen4dro` | Shows release notes and attached tarball, checksum, manifest, ABI report, benchmark JSON. |

### Fast local verification sequence

Priority-1 mobile commands first:

```bash
python -c "import qwen4_diffusion"
python -m qwen4_diffusion.export.mobile_pack --dry-run --out-dir /tmp/qwen4_mobile_pack --version ci --target-mb 82 --check-abi
python -m qwen4_diffusion.inference.speculative_diffusion --dry-run --blocks 2 --passes 1 --backend numpy
python -m qwen4_diffusion.model.deltanet --dry-run --backend auto
python -m qwen4_diffusion.model.sparse_attn --dry-run --backend auto
python -m qwen4_diffusion.kernels.gsq_triton --dry-run
python -m qwen4_diffusion.kernels.gsq_metal --dry-run
python -m qwen4_diffusion.io.gguf_reader --dry-run --json
python -m qwen4_diffusion.train.distill_data --dry-run --output-dir /tmp/qwen4_distill_dryrun --num-shards 1
python -m qwen4_diffusion.train.trainer --dry-run --steps 1 --output-dir /tmp/qwen4_train_dryrun --no-dispatch
python -m pytest -q
```

### Accelerator-specific verification

Hexagon / Xiaomi 15 (host-side simulation, no device required):

```bash
python -m qwen4_diffusion.export.mobile_pack --dry-run --out-dir dist/mobile-hexagon-v79 --version v0.1.0 --target-mb 82 --check-abi
python -m qwen4_diffusion.inference.speculative_diffusion --dry-run --blocks 3 --passes 2 --backend numpy
```

Apple Silicon / M3 Pro (priority 2):

```bash
python -c "import platform, mlx.core as mx; assert platform.machine() == 'arm64'; assert mx.metal.is_available(); print('MLX Metal OK')"
python -m qwen4_diffusion.kernels.gsq_metal --dry-run --prefer-metal
python -m qwen4_diffusion.model.deltanet --dry-run --backend mlx
python -m qwen4_diffusion.train.trainer --dry-run --backend mlx --steps 1 --output-dir /tmp/qwen4_train_mlx --no-dispatch
```

Linux / Colab Pro / CUDA (priority 3):

```bash
python -c "import torch, triton; print(torch.__version__, torch.cuda.is_available(), triton.__version__)"
python -m qwen4_diffusion.kernels.gsq_triton --dry-run
python -m qwen4_diffusion.train.distill_data --dry-run --output-dir /tmp/qwen4_distill_dryrun --num-shards 1
python -m qwen4_diffusion.train.trainer --dry-run --backend torch --steps 1 --output-dir /tmp/qwen4_train_dryrun --no-dispatch
```

---

## Operations troubleshooting

| Symptom | Likely cause | Resolution |
| --- | --- | --- |
| `release_mobile.yml` fails metadata validation | Dispatch payload has malformed `adapter_repo`, `version`, `quant`, or `benchmark_steps`. | Fix the payload or manual inputs; names must be `owner/repo`, version must be tag-safe, quant must be `q4_0`, `iq4_xs`, `iq2_s`, `int4`, `int8`, or `fp16`, and blocks must be positive integers. |
| Adapter download fails with 401/403 | Missing or expired `HF_TOKEN`, or token lacks access to a private/gated repo. | Recreate the Hugging Face read token and update the repository secret with `gh secret set HF_TOKEN`. |
| Release workflow finds no adapter file | Downloaded HF repo contains no `.safetensors` or `.npz` file. | Upload the trained adapter as `.safetensors` or `.npz` and rerun the dispatch. |
| `mobile_pack` rejects the adapter | Unsupported extension or non-Qwen4 tensor layout. | Provide a `.safetensors` or `.npz` Qwen4 adapter and rerun with `--adapter <file>`. |
| `mobile_pack` ABI probe fails | `include/qwen4_diffusion_abi.h` and the Python ABI mirror diverge or the compiler is unavailable. | Update the header/mirror together and verify with `python -m qwen4_diffusion.export.mobile_pack --dry-run --check-abi`. |
| Mobile manifest budget warning | Q4_0 LoRA bytes exceed the 82 MB target tolerance or IQ4_XS/IQ2_S tensor counts do not match the 40-layer × 256-expert anatomy. | Inspect `manifest.json` budget fields and check the adapter shape/layer configuration. |
| CI cannot find a C99 header | `include/` has no `*.h` files. | Restore `include/qwen4_diffusion_abi.h`; the CI job intentionally fails on an empty include directory. |
| macOS job reports Metal unavailable | Runner is not Apple Silicon or MLX cannot initialize Metal. | Confirm the job uses `macos-15` on an `arm64` runner and that `mlx` installed from a compatible wheel. |
| Triton import fails on Linux | Python version or platform wheel mismatch. | Use Python 3.11 on `ubuntu-latest` and install `triton>=3.0` without overriding the Linux wheel. |
| Dispatch request returns 401/403 | Missing, expired, or under-scoped `GITHUB_PAT`. | Recreate the fine-grained PAT with contents write access to `lwar780/qwen4dro` and update `gh secret set GITHUB_PAT` / Colab Secrets. |
| GitHub Release creation is rejected | Job token lacks `contents: write` or tag protection blocks the tag. | Keep the job-level `permissions: contents: write`; ensure the release tag is allowed by repository rules. `GITHUB_TOKEN` handles release publication. |
| Release assets missing after rerun | `mobile_pack` produced an empty `dist/mobile` or upload paths changed. | Check the `Package mobile bundle` step; `dist/mobile` must contain the GGUF, manifest, and ABI report, and the tarball name must match `${TAG}`. |
| Step summary is empty | `mobile_pack` or speculative-diffusion benchmark failed before the summary block, or pipefail stopped the step. | Inspect `logs/mobile_pack.log` and `logs/benchmark.log` in the failed step output and artifact. |
| `scripts/benchmark_mobile_sim.py` not found | The host-simulation wrapper is planned but not yet present in `scripts/`. | Use `python -m qwen4_diffusion.inference.speculative_diffusion --dry-run --blocks 3 --passes 2 --backend numpy` until the wrapper lands. |
| Xiaomi 15 on-device commands unavailable | On-device testing is deferred until the mobile build reaches a good stage; wireless debugging is a later step. | Continue host-side packing and simulation; enable `adb pair` / `adb connect` later when on-device testing starts. |

For a clean manual re-release of an existing tag, rerun `workflow_dispatch` with the same `version`; the workflow overwrites release assets with `--clobber` and refreshes the release notes from the supplied metadata.
