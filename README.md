# Apple Silicon Local Agent Inference Benchmark: `MLX (MTP & DFlash2)` vs. `llama.cpp`

Controlled, reproducible benchmark and production-runtime toolkit comparing **MLX 4-bit + Multi-Token Prediction (MTP)**, **MLX 4-bit + DFlash2 (`incoai/Qwen3.8-27B-DFlash2` BF16)**, and **`llama.cpp` (GGUF Q4_K_M + MTP and DFlash2)** on a real long-context agent compression workload running on an **Apple M5 Pro (16-core GPU, 48 GiB unified memory, 307 GB/s)**.

![Apple Silicon MLX vs llama.cpp Benchmark Overview](assets/benchmark_overview.svg)

---

## Why This Benchmark Exists

Most local LLM benchmarks measure short coding or chat prompts (`<512` input tokens) and report peak decode `tok/s`. Autonomous agent runtimes behave very differently:

* Context-compression and handoff calls submit **10K–15K+ input tokens** and synthesize **5K–9K+ structured output tokens**.
* A speculative decoder that wins short 100-token decode benchmarks — or achieves higher accepted tokens per round — can still **lose end-to-end** on multi-thousand-token synthesis once prefill and per-round drafter overhead are accounted for.
* Keeping a 27B multimodal model responsive on a 48 GiB machine requires disciplined **memory budgeting, prefix caching, single-slot admission control, and automated correctness verification** — not just fast tokens.

---

## Key Empirical Results

All long-context runs executed the **exact same SHA-256 verified 173-turn synthetic inventory compression prompt** (`12,545` input tokens, `sha256: c4ee0661079ed7e566224ec352cb4fcfaa06b43066ffa38247bf154d260b8555`, warm weights, empty prompt cache, thinking disabled, normal stop). Full structured telemetry is in [`results/benchmark_summary.json`](results/benchmark_summary.json).

### 1. Long Agent Context Compression (`12,545 in -> 5.4K–9.5K out`)

| Backend (27B 4-bit Qwen3.8 VLM) | Prefill (`tok/s`) | Prompt Eval | Decode (`tok/s`) | Output Tokens | Raw Wall Time | Normalized Wall Time (`7,908` / `9,352` out) | Peak RAM | Factual Checks |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`MLX 4-bit + MTP`** (`mlx-vlm 0.8.1`, `block=4`) | **`429.93`** (**1.91×**) | **`29.2s`** | **`27.09`** (`86.6%` acc · `3.60` tok/rd) | `7,908` | **`321.4s`** (**-26.1%**) | **`321.4s` / `374.3s`** (**-13.9%** vs GGUF+MTP) | **`20.71 GB`** | Pass (`57` IDs) |
| `MLX 4-bit + DFlash2` (`mlx-vlm 0.8.1`, BF16 `block=8`)* | `361.03` (`-16.0%`) | `34.7s` | `24.70` (`86.6%` acc · `5.65` tok/rd) | `5,364` | `251.9s`* | `354.9s` (`+10.4%`) / `413.4s` (`-4.9%`) | `24.49 GB` | Pass |
| `llama.cpp GGUF + MTP` (`b11671`, `depth=3`) | `224.64` | `55.8s` | `24.68` | `9,352` | `434.9s` | `376.3s` / `434.9s` (baseline) | — | Pass |
| `llama.cpp GGUF + DFlash2` (`b11671`, `depth=7`) | `229.36` | `54.7s` | `14.43` | `9,528` | `716.0s` (`2.23×`) | `602.7s` / `702.8s` | — | Pass |

*\*The `MLX 4-bit + DFlash2` run used sampled decoding (`T=0.7`, `top_p=0.80`, `top_k=20`) so `mlx-vlm 0.8.1` actually exercised DFlash2's `CandidateSelector` (greedy decoding bypasses it due to `Neywa-Labs/mlx-vlm#2472`). Because sampled decoding finished earlier at `5,364` tokens, raw wall time (`251.9s`) is **not** directly comparable to `7,908`–`9,528` tokens; normalizing to identical `7,908` or `9,352` output lengths shows **`MLX + DFlash2` is `+10.4%` slower than `MLX + MTP`**, while still `-4.9%` faster than `GGUF + MTP` and `+71.2%` faster in decode than `GGUF + DFlash2`.*

* **Length-normalized fairness check:** Normalizing `MLX + MTP`'s measured prefill + decode rates to `GGUF + MTP`'s exact `9,352`-token output length yields **`374.3s` vs. `434.9s` (`-13.9%` faster)** — confirming the win is real, not just a shorter summary.
* **Why `MLX + DFlash2` trailed `MLX + MTP` despite `5.65` vs. `3.60` tok/round:**
  * DFlash2 **did not suffer `llama.cpp`'s long-context collapse** in `mlx-vlm` (`86.6%` draft acceptance, `4,414 / 5,099` accepted across `949` rounds = **`5.65 tokens/round`**, vs. `3.60 tokens/round` for native MTP). That isolates the `14.43 tok/s` regression as a `llama.cpp` runtime issue rather than an inherent DFlash2 acceptance failure.
  * However, in Python `mlx-vlm 0.8.1`, running the `3.58 GiB` BF16 5-layer drafter (`target_layer_ids=[5, 19, 33, 47, 61]`, `sliding_window=2048`), capturing 5 intermediate target hidden states during prefill/verify, executing Python loops in `GroupedDynamicCausalConv` / `CandidateSelector`, and verifying single chains (without compiled draft-tree verification) pushed per-round cost from **`132.8 ms/round`** (native MTP) to **`228.8 ms/round`** (**`1.72×` slower per round**), slowed prefill by **`16.0%`**, and added **`+3.78 GB`** peak memory (`24.49 GB` vs. `20.71 GB`).
  * Net result: `+57%` more accepted tokens/round divided by `1.72×` slower round latency = **`-8.8%` slower decode (`24.70` vs. `27.09 tok/s`)** — closely matching independent `nace-ai/kapitsa` screening of `mlx-vlm + incoai/Qwen3.8-27B-DFlash2` (`24.6 tok/s` vs. `27.2 tok/s` for `mlx-vlm + MTP`).

### 2. Paired Short Handoffs (`n = 5`, `984–1,688 in -> ~104–139 out`, greedy)

| Backend | Median Wall Time | Range | Median Decode (`tok/s`) | Paired Speedup vs. `GGUF + MTP` |
| :--- | :---: | :---: | :---: | :---: |
| **`MLX 4-bit + MTP`** | **`8.76s`** | `8.34s – 10.04s` | `18.95` | **`-22.1%`** (fastest end-to-end) |
| `llama.cpp GGUF + DFlash2` | `10.65s` | `7.35s – 11.74s` | **`25.67`** | `-13.1%` |
| `llama.cpp GGUF + MTP` | `11.78s` | `8.78s – 13.79s` | `20.70` | baseline |

### 3. `mlx-vlm 0.8.1 + DFlash2` Short Coding (`CandidateSelector` Ablation) & Vision Checks

| Workload (`Qwen3.8-27B-MLX-4bit` + `incoai/Qwen3.8-27B-DFlash2` BF16) | Prefill (`tok/s`) | Decode (`tok/s`) | Acceptance | Tokens / Round | Latency / Round | Peak RAM | Notes |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| Short Python Coding (`66 in -> 512 out`, greedy `T=0.0`) | `228.16` | `23.48` | `69.4%` (`374/539`) | `3.74` | `159.2 ms` | `22.39 GB` | Skips `CandidateSelector` (`mlx-vlm#2472`) |
| Short Python Coding (`66 in -> 512 out`, sampled `T=0.6`) | `215.95` | `23.28` | `69.6%` (`394/566`) | `4.38` (`+17.1%`) | `188.0 ms` (`+18.1%`) | `22.53 GB` | `CandidateSelector` active; overhead cancels gain |
| WebP Vision (`fixtures/test-bands.webp`, `106 in -> 24 out`, `T=0.0`) | `284.80` | `28.13` | `83.3%` (`15/18`) | `3.00` | — | `22.53 GB` | Pass (`red, green, and blue`, `1.34s` wall) |

### 4. Native MTP Baseline Ablation (`llama.cpp` Q4_K_M, greedy 96-token outputs)

| Mode | Decode (`tok/s`) | Draft Acceptance | Speedup |
| :--- | :---: | :---: | :---: |
| Plain GGUF (no speculative decoding) | `14.81` | — | baseline |
| GGUF + Native MTP (`draft-mtp`, `depth=3`) | **`23.16`** | `61.0%` (`122 / 200`) | **`+56.4%`** |

---

## Five Engineering Takeaways

1. **Short-prompt decode benchmarks can point you to the wrong production backend.**
   On short ~120-token handoffs, `llama.cpp + DFlash2` beat `llama.cpp + MTP` (`25.7` vs. `20.7 tok/s` decode; `10.65s` vs. `11.78s` wall time). On the full 12.5K-token agent compression run, `llama.cpp + DFlash2` regressed to **`14.43 tok/s` (`716.0s`)**, losing badly to both `GGUF + MTP` (`434.9s`) and `MLX + MTP` (`321.4s`).
2. **Higher tokens-per-round is not a free speedup if per-round drafter overhead grows faster.**
   On MLX (`mlx-vlm 0.8.1`), swapping native MTP for `incoai/Qwen3.8-27B-DFlash2` raised accepted tokens per round by **`+57%`** (`3.60 -> 5.65`), yet per-round latency rose **`1.72×`** (`132.8 -> 228.8 ms`), prefill dropped **`16%`**, and RAM rose **`+3.78 GB`** — leaving native MTP faster, leaner, and simpler on Python `mlx-vlm`.
3. **Prefill dominates real agent turn latency.**
   Even on the short handoffs where MLX decoded at `18.95 tok/s` versus `llama.cpp + DFlash2`'s `25.67 tok/s`, MLX's **1.91× prefill advantage** still delivered the fastest median end-to-end latency (`8.76s` vs. `10.65s`).
4. **Unified memory discipline matters more than theoretical context caps.**
   On a 48 GiB M5 Pro, a 27B 4-bit model with native MTP peaks around **`20.7 GiB`** (vs. `24.5 GiB` with a BF16 DFlash2 drafter). Pairing native MTP with a bounded **8 GiB RAM-only Automatic Prefix Cache** (`APC_ENABLED=1`, `APC_DISK_ENABLED=0`, `APC_MEMORY_MAX_GB=8`) keeps ~19 GiB free for macOS and avoids both disk-serialization overhead and swap thrashing.
5. **Treat local inference like a real service, not a terminal tab.**
   Decoupling the runtime into an authenticated macOS `launchd` daemon (`RunAtLoad`, `KeepAlive`, `--max-num-seqs 1`, offline pinned artifacts) prevented client gateway restarts from breaking sessions and eliminated multi-engine port drift (where accidentally hitting both `18435` and `18436` loads two ~20 GiB models simultaneously).

---

## Honest External Context & Limitations

* **Hardware tier nuance:** This machine is an **M5 Pro with a 16-core GPU** (`307 GB/s` memory bandwidth). Many published M5 Pro web benchmarks use the **20-core GPU** tier (+25% GPU compute for prefill and verification).
* **Runtime ceiling (Python `mlx-vlm` vs. compiled draft-tree engines):** Python `mlx-vlm 0.8.1` with native MTP (`27.09 tok/s` on a 20K-token run) comfortably beats non-speculative M5 Pro runs and Python `mlx-vlm + DFlash2` (`24.70 tok/s`). Specialized compiled Metal/Swift/C++ runtimes with quantized drafters and tree verification (e.g., `mlx-serve`, `Kapitsa`, `oMLX`) reach **`40–86 tok/s`** on short coding benchmarks, though typically with different VLM/tool/APC tradeoffs.
* **Single-run long workload & sampling caveat:** The 12.5K-token full-compression comparison is a controlled single-run measurement per backend (complemented by 5 paired greedy handoff runs, short `T=0.0` vs. `T=0.6` coding ablations, and deterministic factual assertions). Because `MLX + DFlash2` was run sampled (`T=0.7`) to exercise `CandidateSelector`, its wall time is always evaluated both raw (`251.9s` at `5,364` tok) and length-normalized (`354.9s` at `7,908` tok; `413.4s` at `9,352` tok).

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

To reproduce the `mlx-vlm 0.8.1 + DFlash2` sampled run (`--draft-kind dflash --draft-block-size 8 --draft-model /path/to/Qwen3.8-27B-DFlash2`, `APC_ENABLED=0`), pass `--temperature 0.7 --top-p 0.8 --top-k 20` with `--mode long`.

### 3. Regenerate Charts from Verified JSON

```bash
python3 scripts/generate_charts.py
```

---

## Hardware & Software Environment

* **Machine:** Mac mini — Apple M5 Pro (15-core CPU, 16-core GPU, 48 GiB unified memory, 307 GB/s)
* **MLX Stack:** `mlx-vlm 0.8.1`, `mlx 0.32.5`, `mlx-metal 0.32.5`, `transformers 5.24.1`
* **DFlash2 Drafter Tested:** `incoai/Qwen3.8-27B-DFlash2` (BF16, `3.58 GiB`, `block_size=8`, `sliding_window=2048`)
* **llama.cpp Reference:** Official build `b11671`
* **Verification Scope:** Exact text completion, native JSON tool calling, PNG & WebP RGB vision order, unauthenticated 401/403 rejection, `launchd` crash auto-recovery, and client gateway restart PID persistence.

## License

MIT — see [`LICENSE`](LICENSE).
