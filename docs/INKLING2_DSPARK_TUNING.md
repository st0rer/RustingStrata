# Inkling-2-Mini + DSpark Speculative Decoding Tuning Guide

Target Architecture: NVIDIA CMP 50HX 20GB (TCC mode, SM 75 / Turing, Driver 617.14)  
Engine: RustingStrata (with GPU Argmax, Mutex elimination, and Paired `gemvq2` kernels)

---

## 1. Optimal Launch Parameters

### Benchmarking
```cmd
start /affinity 0xE /b /wait strata.exe bench ^
  --model "C:\models\inkling\Inkling-2-Mini-Abliterated-APEX-I-MiniPlus-V2.1.gguf" ^
  --draft-model "C:\models\inkling\dspark-Inkling-2-Mini-Q4_0.gguf" ^
  --spec-draft-n-max 3 ^
  --gpu ^
  --chunk 2048 ^
  --ctx 512000 ^
  --kv q8 ^
  --vram-margin 512 ^
  --pp 128,1024,4096 ^
  --tg 64 ^
  --reps 3
```

### Production Server (OpenAI-compatible REST API)
```cmd
start /affinity 0xE "" strata.exe serve ^
  --model "C:\models\inkling\Inkling-2-Mini-Abliterated-APEX-I-MiniPlus-V2.1.gguf" ^
  --draft-model "C:\models\inkling\dspark-Inkling-2-Mini-Q4_0.gguf" ^
  --spec-draft-n-max 3 ^
  --gpu ^
  --chunk 2048 ^
  --ctx 512000 ^
  --kv q8 ^
  --vram-margin 512 ^
  --addr 0.0.0.0:8081 ^
  --temp 0.2 ^
  --top-p 0.95 ^
  --top-k 40 ^
  --repeat-penalty 1.05 ^
  --repeat-last-n 64
```

---

## 2. Key Parameter Recommendations

| Parameter | Recommended Value | Reason |
|---|---|---|
| `--ctx` | **`512000`** | **512K Context:** Model native capacity expanded to 512,000 tokens. Dynamically reallocated up to 512K ceiling. |
| `--kv` | **`q8`** | **Zero Quality Loss (8-bit):** Preserves full generation fidelity and accuracy with Q8_0 precision while halving KV memory footprint to 8.3 GB at 512K tokens (fits comfortably in 20GB VRAM alongside 11.5 GB weights). |
| `--spec-draft-n-max` | **`3`** | **Sweet spot:** yields 85.2% - 93.3% acceptance rate while keeping LM-head memory bus reads under 4.0 GB per step. |
| `--chunk` | **`2048`** | **Prefill peak:** delivers **750+ tok/s** on 1024-token contexts without thrashing the L2 cache. For ultra-long inputs, chunks scale up to 65,536 tokens. |
| `--vram-margin` | **`512`** | Retains sufficient buffer for dynamic scratch expansions without triggering out-of-memory errors on 20GB cards. |
| `--temp` | **`0.0 - 0.2`** | For coding and deterministic agent workflows; maintains acceptance rate at >85% and decode speed at **80+ tok/s**. |
| CPU Affinity | **`0xE`** (Cores 1, 2, 3) | Keeps Core 0 free for Windows Desktop Window Manager (DWM) and PCIe driver dispatch. |

---

## 3. Benchmark Progression

| Optimization Stage | Prefill (pp128) | Decode (tg64) | Acceptance Rate |
|---|---|---|---|
| Baseline (CPU Drafter) | 420.0 tok/s | 29.5 tok/s | 68.0% |
| DSpark GPU Drafter (V1) | 435.0 tok/s | 74.2 tok/s | 84.1% |
| GPU Argmax & Zero-Alloc Sort (`4888f9e`) | 451.1 tok/s | 78.5 tok/s | 85.2% |
| Mutex Lock Elimination (`ca94029`) | 446.7 tok/s | 79.9 tok/s | 85.2% |
| Paired Projections `gemvq2` (`54481cf`) | 462.6 tok/s | 80.1 tok/s | 85.2% |
| DSpark Kernel Pairing & Zero-Alloc (`084aa96`) | 445.4 tok/s | **80.2 tok/s** (peak 80.4) | **93.3%** |


## Upstream Merge & CMP 50HX (`sm_75`) Optimizations

- **Upstream `RustingStudio/RustingStrata` Unified:** Preserves 100% of custom CMP 50HX work while merging mainline dynamic VRAM `Pool`, `TurboQuant` KV, `gemmd`/`gemmm`, Windows physical-core pinning / `PrefetchVirtualMemory` / EcoQoS opt-out, `--tail-skip`, `--calibrate`, `DraftGate`, and mainline DSpark support.
- **Turing (`sm_75`) INT8 Tensor Cores (`mma.sync.aligned.m8n8k16`):** `gemmi_*`/`gemmis_*` now compile cleanly on `sm_75` (single-buffered SMEM) and run automatically on Tensor Core Turing cards (CMP 50HX / RTX 20xx / T4). Disable with `STRATA_NO_DP4A=1`.
- **LM-Head & Multi-Row GEMV `quant_xq` Pre-Quantization:** `gemvq_pair` and `gemv_rows_n` pre-quantize input rows via `quant_xq` whenever SMEM > 64 KB on Turing, eliminating `nt` full-weight DRAM rereads and `gemv_rows` SMEM errors.
- **Upgraded GPU DSpark (`src/inkling2/dspark_gpu.rs` + `src/cuda/kernels.cu`):**
  - Supports both legacy `HiddenOut` and mainline `MarkovHead::Logits` (`markov_w2`, `token_embd_norm`, per-pos `mask_embd`) with 1-shot batched target LM-head projection.
  - Converts DSpark KV ring buffers to F16 (`u16`, 2x VRAM savings & bandwidth) and replaces per-token `__syncthreads()` with 16-token SMEM tiled GQA + `warp_sum` reduction.
  - Captures all 3 DSpark transformer layers into CUDA Graph via device-side `[pos0, first, n_ctx]` metadata (`scr_meta`).
- **Verify Threshold & Speculative Stops:** `Device::small` routes `nt >= 7` verify batches through grouped `gemmi` (`m8n8k16`); `chat.rs` keeps DSpark/n-gram speculation active even when stop strings (`--stop` / OpenAI `"stop"`) are supplied.
- **Adaptive Horizon & Hybrid Pruning:** `DraftGate` and `NgramDrafter` calibrate `t(T)/t(1)` verify cost and acceptance EMAs (`ApexCalib`/`ApexChain`). `Inkling2Model::ffn_batch` supports `STRATA_MOE_BMASS=1` (also active under `--tail-skip`) with `STRATA_BMASS_TAU=0.20` and `STRATA_BMASS_MINK=4` to skip low-mass CPU-missed singletons on `t >= 1` while protecting `t = 0`, GPU-resident, and shared (`cnt >= 2`) experts.
- **Avalon Runtime Guard:** `CUDA_MODULE_LOADING=EAGER` is defaulted at CUDA init to avoid lazy driver lock contention with mapped-memory host attention polling.
