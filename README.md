# Apple Silicon Local Agent Inference Benchmark: `MLX + MTP` vs. `llama.cpp`

Controlled, reproducible benchmark and production-runtime toolkit comparing **MLX 4-bit + Multi-Token Prediction (MTP)** against **`llama.cpp` (GGUF Q4_K_M + MTP and DFlash2)** on a real long-context agent compression workload running on an **Apple M5 Pro (16-core GPU, 48 GiB unified memory, 307 GB/s)**.

![Apple Silicon MLX vs llama.cpp Benchmark Overview](assets/benchmark_overview.svg)

---

## Why This Benchmark Exists

Most local LLM benchmarks measure short coding or chat prompts (`<512` input tokens) and report peak decode `tok/s`. Autonomous agent runtimes behave very differently:

* Context-compression and handoff calls submit **10K–15K+ input tokens** and synthesize **5K–9K+ structured output tokens**.
* A speculative decoder that wins short 100-token decode benchmarks can **regress badly** on multi-thousand-token synthesis.
* Keeping a 27B multimodal model responsive on a 48 GiB machine requires disciplined **memory budgeting, prefix caching, single-slot admission control, and automated correctness verification** — not just fast tokens.

---

## Key Empirical Results

All long-context runs executed the **exact same SHA-256 verified 173-turn synthetic inventory compression prompt** (`12,545` input tokens, `sha256: c4ee0661079ed7e566224ec352cb4fcfaa06b43066ffa38247bf154d260b8555`, warm weights, empty prompt cache, thinking disabled, normal stop). Full structured telemetry is in [`results/benchmark_summary.json`](results/benchmark_summary.json).

### 1. Long Agent Context Compression (`12,545 in -> 7.9K–9.5K out`)

| Backend (27B 4-bit Qwen3.8 VLM) | Prefill (`tok/s`) | Prompt Eval / TTFT | Decode (`tok/s`) | Output Tokens | Total Wall Time | Factual Checks |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`MLX 4-bit + MTP`** (`mlx-vlm 0.8.1`, `block=4`) | **`429.93`** (**1.91×**) | **`29.2s`** | **`27.09`** (**86.6% acc.**) | `7,908` | **`321.4s`** (**-26.1%**) | Pass (`57` IDs) |
| `llama.cpp GGUF + MTP` (`b11671`, `depth=3`) | `224.64` | `55.8s` | `24.68` | `9,352` | `434.9s` | Pass |
| `llama.cpp GGUF + DFlash2` (`b11671`, `depth=7`) | `229.36` | `54.7s` | `14.43` | `9,528` | `716.0s` (`2.23×` slower) | Pass |

* **Length-normalized fairness check:** Because 4-bit MLX and Q4_K_M GGUF stop at slightly different output lengths (`7,908` vs. `9,352` tokens), normalizing MLX's measured prefill + decode rates to GGUF's exact `9,352`-token output length yields **`374.3s` vs. `434.9s` (`-13.9%` faster)** — confirming the win is real, not just a shorter summary.
* **Speculative efficiency:** MLX + native MTP accepted **`5,709 / 6,594`** drafted tokens (**`86.6%` acceptance** across `2,198` draft rounds) while peaking at **`20.71 GiB`** unified memory.

### 2. Paired Short Handoffs (`n = 5`, `984–1,688 in -> ~104–139 out`, greedy)

| Backend | Median Wall Time | Range | Median Decode (`tok/s`) | Paired Speedup vs. `GGUF + MTP` |
| :--- | :---: | :---: | :---: | :---: |
| **`MLX 4-bit + MTP`** | **`8.76s`** | `8.34s – 10.04s` | `18.95` | **`-22.1%`** (fastest end-to-end) |
| `llama.cpp GGUF + DFlash2` | `10.65s` | `7.35s – 11.74s` | **`25.67`** | `-13.1%` |
| `llama.cpp GGUF + MTP` | `11.78s` | `8.78s – 13.79s` | `20.70` | baseline |

### 3. Native MTP Baseline Ablation (`llama.cpp` Q4_K_M, greedy 96-token outputs)

| Mode | Decode (`tok/s`) | Draft Acceptance | Speedup |
| :--- | :---: | :---: | :---: |
| Plain GGUF (no speculative decoding) | `14.81` | — | baseline |
| GGUF + Native MTP (`draft-mtp`, `depth=3`) | **`23.16`** | `61.0%` (`122 / 200`) | **`+56.4%`** |

---

## Four Engineering Takeaways

1. **Short-prompt decode benchmarks can point you to the wrong production backend.**
   On short ~120-token handoffs, `llama.cpp + DFlash2` beat `llama.cpp + MTP` (`25.7` vs. `20.7 tok/s` decode; `10.65s` vs. `11.78s` wall time). On the full 12.5K-token agent compression run, DFlash2 regressed to **`14.43 tok/s` (`716.0s`)**, losing badly to both GGUF+MTP (`434.9s`) and MLX+MTP (`321.4s`).
2. **Prefill dominates real agent turn latency.**
   Even on the short handoffs where MLX decoded at `18.95 tok/s` versus DFlash2's `25.67 tok/s`, MLX's **1.91× prefill advantage** still delivered the fastest median end-to-end latency (`8.76s` vs. `10.65s`).
3. **Unified memory discipline matters more than theoretical context caps.**
   On a 48 GiB M5 Pro, a 27B 4-bit model peaks around **`20.7 GiB`**. Pairing it with a bounded **8 GiB RAM-only Automatic Prefix Cache** (`APC_ENABLED=1`, `APC_DISK_ENABLED=0`, `APC_MEMORY_MAX_GB=8`) keeps ~19 GiB free for macOS and avoids both disk-serialization overhead and swap thrashing. Similarly, 4-bit KV quantization is primarily a **memory-footprint lever** at 0–65K context rather than a free speedup.
4. **Treat local inference like a real service, not a terminal tab.**
   Decoupling the runtime into an authenticated macOS `launchd` daemon (`RunAtLoad`, `KeepAlive`, `--max-num-seqs 1`, offline pinned artifacts) prevented client gateway restarts from breaking sessions and eliminated multi-engine port drift (where accidentally hitting both `18435` and `18436` loads two ~20 GiB models simultaneously).

---

## Honest External Context & Limitations

* **Hardware tier nuance:** This machine is an **M5 Pro with a 16-core GPU** (`307 GB/s` memory bandwidth). Many published M5 Pro web benchmarks use the **20-core GPU** tier (+25% GPU compute for prefill and verification).
* **Runtime ceiling:** Python `mlx-vlm` with native MTP (`27.09 tok/s` on a 20K-token run) comfortably beats non-speculative M5 Pro runs, while specialized native Metal/Swift/C++ engines and external MLX DFlash2 drafters reach **`40–86 tok/s`** on short coding benchmarks.
* **Single-run long workload:** The 12.5K-token full-compression comparison is a controlled single-run measurement per backend (complemented by 5 paired greedy handoff runs and deterministic factual assertions).

---

## Repository Structure

```text
apple-silicon-mlx-mtp-benchmark/
├── assets/
│   ├── benchmark_overview.svg         # Reproducible README chart (generated from JSON)
│   └── linkedin_benchmark_card.png    # High-DPI 2x summary card
├── config/
│   ├── start-mlx-mtp.sh.example       # Sanitized MLX + MTP + RAM-only APC launcher
│   └── com.example.local-mlx-runtime.plist.example  # macOS launchd service template
├── fixtures/
│   ├── marigold-compression-fixture.json.gz  # Replayable 173-turn synthetic fixture
│   └── test-bands.webp                # RGB bands vision verification fixture
├── results/
│   └── benchmark_summary.json         # Consolidated verified benchmark dataset
├── scripts/
│   ├── benchmark_compression.py       # Stdlib replayable compression & handoff harness
│   ├── verify_runtime.py              # Auth, text, structured tool-call & vision verifier
│   ├── control_runtime.py             # Parameterized macOS launchd lifecycle controller
│   └── generate_charts.py             # Rebuilds SVG/PNG charts directly from JSON
├── LICENSE
└── README.md
```

---

## Quickstart & Reproducibility

All scripts use **Python 3 standard library only** (zero third-party dependencies).

### 1. Verify Endpoint Health, Auth, Tool Calling & Multimodal Vision

```bash
export LOCAL_LLM_API_KEY="your-local-key"

python3 scripts/verify_runtime.py \
  --base-url http://127.0.0.1:18436 \
  --model Qwen3.8-27B-MLX-4bit-MTP \
  --check-auth
```

### 2. Replay the 173-Turn Compression & Paired Short-Handoff Benchmark

```bash
python3 scripts/benchmark_compression.py \
  --base-url http://127.0.0.1:18436 \
  --model Qwen3.8-27B-MLX-4bit-MTP \
  --mode all \
  --output results/local_run.json
```

### 3. Regenerate Charts from Verified JSON

```bash
python3 scripts/generate_charts.py
```

---

## Hardware & Software Environment

* **Machine:** Mac mini — Apple M5 Pro (15-core CPU, 16-core GPU, 48 GiB unified memory, 307 GB/s)
* **MLX Stack:** `mlx-vlm 0.8.1`, `mlx 0.32.5`, `mlx-metal 0.32.5`, `transformers 5.24.1`
* **llama.cpp Reference:** Official build `b11671`
* **Verification Scope:** Exact text completion, native JSON tool calling, PNG & WebP RGB vision order, unauthenticated 401/403 rejection, `launchd` crash auto-recovery, and client gateway restart PID persistence.

## License

MIT — see [`LICENSE`](LICENSE).
