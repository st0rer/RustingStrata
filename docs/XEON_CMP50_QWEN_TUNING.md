# Xeon E5-2696 v3 + 128 GB DDR3L-1866 4Rx4 + CMP 50HX 20 GB — Qwen 4 & Qwen Flash Next Tuning

## Hardware Profile & Bottlenecks

| Component | Exact Spec | Key Engine Implication |
| :--- | :--- | :--- |
| **CPU** | Intel Xeon E5-2696 v3 (Haswell-EP, 18 cores / 36 threads, AVX2 + FMA3 + F16C, no AVX-512, 45 MB L3, all-core Turbo Boost unlock) | Build directly on this host (`.cargo/config.toml` sets `rustflags = ["-C", "target-cpu=native"]`) for AVX2+FMA+F16C. Never use >18 worker threads or HT siblings. Reserve physical Core 0 for the CUDA/mailbox driver thread (`--pin`). |
| **RAM** | 128 GB = 4×32 GB Samsung `M386B4G70DM0-CMA3Q` (DDR3L-1866 PC3L-14900L **4Rx4** Load-Reduced / ECC, 4-channel, ~50 GB/s total read bandwidth, high quad-rank switching latency) | Prune redundant `t >= 1` CPU-missed singleton experts via `MOE_BMASS` (`--tail-skip` / `STRATA_MOE_BMASS=1`), keep 64-row MoE chunking for medium experts (`ff <= 1024`), and use software `_mm_prefetch` lookahead (`cpu_moe.rs`) across expert weight rows. |
| **GPU** | NVIDIA CMP 50HX (Turing `TU102`, `sm_75`, 20 GB VRAM, **unlocked compute / Tensor Cores (`m16n8k8` FP16 + `m8n8k16` INT8) & unlocked PCIe Gen2 x16** (~6–7 GB/s DMA)) | Keep VRAM for active MoE cache slots (`--kv q8` or `--kv q4` with Marlin `f16x2` KV dequant, `--chunk 1024..2048`). Unlocked `m8n8k16` INT8 TC (`turing_i8`) + PCIe Gen2 x16 allow async prefill expert staging (`stage_early` + `adjust_cpu_frac`) to feed GPU efficiently; for 1-token **decode**, CPU 4-ch DDR3-1866 (~50 GB/s) remains ~7–8× wider than PCIe Gen2 x16 (~6–7 GB/s), so keep `--host-share 0` and let Xeon handle decode misses. |

## Implemented Engine Optimizations for This Rig

1. **Windows Physical-Core Thread Pinning (`--pin`, [`src/cpu_worker.rs`](../src/cpu_worker.rs))**:
   - Uses `GetLogicalProcessorInformationEx(RelationProcessorCore)` + `SetThreadGroupAffinity`.
   - Pins the CUDA/host driver thread to physical Core 0 (`pin_host`) and pins `strata-experts-{i}` workers exclusively to primary HT logical processors on physical cores `1..=17`, avoiding Core 0 contention and HT sibling thrashing on the 45 MB L3 + 4Rx4 DDR3 bus.
2. **Survival-Weighted `MOE_BMASS` in `CpuWorker` ([`src/cpu_worker.rs`](../src/cpu_worker.rs))**:
   - During multi-token speculative verification (`nt >= 2`) on inner MoE layers when `--tail-skip > 0` or `STRATA_MOE_BMASS=1`, `tail_select_layer` runs `bmass_keep`: preserves anchor `t = 0`, all GPU/host-share experts (`slot != -1`), and all shared experts (`cnt >= 2`), pruning only low-mass `t >= 1` CPU-missed singletons (`sum(0.85^t * w) < 0.20`).
3. **Haswell + 4Rx4 DDR3 Prefetch, 2-Row AVX2 (`dot2_*`) & Chunking ([`src/cpu_moe.rs`](../src/cpu_moe.rs))**:
   - `DecodeExpertScratch::run` uses `int_dot2` (`dot2_iq4xs`, `dot2_q4k`, `dot2_q5k`, `dot2_q6k`, `dot2_q8_0`) to decode **2 weight rows simultaneously** per activation block: halves `xq` L1d loads, breaks Haswell `vpmaddubsw`/`vpmaddwd`/`vpaddd` latency chains, overlaps two Line Fill Buffer weight streams to hide `4Rx4` DDR3-1866 rank-switch latency, and produces bit-exact results.
   - `DecodeExpertScratch::run` and `group_rows` issue `_mm_prefetch(..., _MM_HINT_T0)` 2–3 rows ahead (`128`-byte step up to `512` B per row) and select 64-row chunks when `ff <= 1024` for balanced 17-core scaling.
4. **Online Verify-Cost Calibration for Qwen 4 & Qwen Flash Next ([`src/gpu_model.rs`](../src/gpu_model.rs))**:
   - `dflash_spec_step`, `hybrid_spec_step`, and `ngram_spec_step` time `step`/`verify` passes and feed `NgramDrafter::observe_verify_cost` (`ApexChain` + `ApexCalib`) so draft lengths auto-adapt to real DDR3-1866 + CMP 50HX verify latency.

## Recommended Launch Presets

Compile locally on the E5-2696 v3 machine first:
```powershell
cargo build --release --features cuda
```

### Qwen 4 (`qwen4exp`) / Qwen Flash Next (`qwen35moe` / `qwen3next`)
```powershell
# Balanced quality + high throughput on 20 GB CMP 50HX + 128 GB 4Rx4 DDR3 + E5-2696 v3 Turbo:
.\target\release\rustingstrata.exe serve `
  --model <path-to-qwen4-or-flash-next.gguf> `
  --gpu `
  --ctx 32768 `
  --kv q8 `
  --chunk 1024 `
  --pin `
  --threads 17 `
  --cache-ram 8192 `
  --spec-type ngram-simple
```

**Optional DDR3 bandwidth boost (minimal quality impact on long contexts/reasoning):**
- Add `--tail-skip 4` (automatically activates `MOE_BMASS` during speculative verify while keeping `t = 0`, shared experts, and top-4 routing weights intact), or set `$env:STRATA_MOE_BMASS = "1"` with `--tail-skip 0` to keep `t = 0` decode 100% lossless and prune only `t >= 1` speculative CPU singletons.
- Add `--arena` if benchmarking steady-state Windows heap/KV stability, and keep `--prefill-cpu` off unless prompt prefill is VRAM-bound.
- Verify on Windows/BIOS: Power Plan = **High Performance** (keeps unlocked all-core Turbo active without C-state wake jitter), DDR3 running at full **1866 MT/s Quad-Channel** (`4` channels populated, NUMA/Node Interleaving off since single-socket 2696 v3).

---

## CachyOS Linux Deep Tuning (`linux-cachyos` + Btrfs + ZRAM + BORE / `sched_ext`)

### Engine-level Linux Fixes Included
- **Coordinator Core 0 Isolation & Timer Slack ([`src/cpu_worker.rs`](../src/cpu_worker.rs))**: `strata-cpu-experts` now explicitly moves off Core 0 (`pin_coordinator`) onto worker cores `1..=17`, and Linux host/worker threads set `PR_SET_TIMERSLACK = 1000` ns so `wait_done` / `wait_req` sleeps don't suffer Linux's default 50 µs timer slack.
- **HugePage Anonymous Remapping for CUDA Pinning ([`src/cuda/mod.rs`](../src/cuda/mod.rs))**: When `STRATA_MLOCK_EXPERTS=1` triggers `remap_anon` for `cuMemHostRegister_v2`, it now issues `madvise(..., MADV_HUGEPAGE)` to back CUDA-pinned MoE pages with 2 MB Transparent HugePages (reducing Haswell 64-entry dTLB / 1024-entry STLB misses).
- **`STRATA_HUGEPAGE=0` Fix ([`src/gguf.rs`](../src/gguf.rs))**: Respects `STRATA_HUGEPAGE=0` cleanly instead of treating any set env var as enabled.

### CachyOS System Setup & Launch Recipe

1. **Btrfs `compress=zstd` Trap (CachyOS Default)**:
   - On compressed Btrfs, any GGUF larger than ~120 GB (or streamed without `--arena`) decompresses chunks repeatedly in kernel space (~2× slower CPU MoE decode).
   - Before placing models in your directory, disable Btrfs CoW/compression on that folder (only affects new files created/copied inside it):
     ```bash
     mkdir -p ~/models
     chattr +C ~/models   # disables CoW and compression for newly copied GGUF files
     ```
   - Never store GGUF files in `/tmp` on CachyOS (`/tmp` is `tmpfs` in RAM and doubles RAM consumption).

2. **ZRAM (`vm.swappiness`) + `RLIMIT_MEMLOCK` + 2 MB HugePages (128 GB DDR3)**:
   - CachyOS enables ZRAM with high `vm.swappiness` (often 100–150), which can compress/swap idle anonymous MoE pages into CPU ZRAM!
   - Grant unlimited `mlock` for `STRATA_MLOCK_EXPERTS=1` (`/etc/security/limits.d/99-strata.conf`):
     ```text
     * soft memlock unlimited
     * hard memlock unlimited
     ```
   - Verify THP allows `madvise`:
     ```bash
     cat /sys/kernel/mm/transparent_hugepage/enabled  # want [always] or [madvise]
     ```

3. **Unlocked CMP 50HX (`cmp50 unlock` + PCIe Gen2 x16 + `turing_i8`)**:
   - Confirm active link & unlocked clocks/power (`nvidia-smi -q -d PCIE` / `lspci -vv | grep LnkSta` -> `Speed 5GT/s (Gen2), Width x16`). Enable persistence (`sudo systemctl enable --now nvidia-persistenced && sudo nvidia-smi -pm 1`) or `nvidia-pstated` so `TU102` holds boost clocks cleanly.
   - With `cmp50 unlock` (active Tensor Cores `m16n8k8` FP16 + `m8n8k16` INT8 fixed in `cuda/mod.rs`) and PCIe Gen2 x16 (~6–7 GB/s DMA), **prefill** (`--chunk 1024..2048`) benefits from async expert staging over PCIe alongside CPU threads (`adjust_cpu_frac`), especially with `STRATA_MLOCK_EXPERTS=1` pinned pages.
   - **KV cache choice (`--kv q4` vs `--kv q8`)**: with the Marlin `f16x2` Q4 KV dequantizer (`kernels.cu` `ldkv<2>`), `--kv q4` avoids Turing's 1/4-rate `I2F` penalty and frees extra GBs inside the 20 GB VRAM pool for hot Qwen 4 / Qwen Flash Next experts on long contexts (`--ctx 32768..65536`).
   - **Decode split policy**: even on unlocked PCIe Gen2 x16 (~6–7 GB/s), 17 cores on 4-channel DDR3L-1866 (~50 GB/s) still outperform PCIe zero-copy per-token `gemv`, so keep `--host-share 0` for decode while letting `stage_early` + `turing_i8` accelerate prompt prefill.
   - Test `STRATA_MOE_PREFETCH=1` and `STRATA_GEMV_LOADW=1` against baseline on live prompts to pick the fastest option for your specific GGUF quant.

4. **Xeon E5-2696 v3 BIOS & Topology (`CoD`, Snoop Mode, Turbo Unlock)**:
   - **Disable Cluster-on-Die (CoD)** in BIOS so all 18 cores + 45 MB L3 + 4×DDR3-1866 channels stay a single UMA node (unless explicitly splitting multi-node workloads).
   - Compare **Early Snoop** vs **Home Snoop** on quad-rank `4Rx4` DDR3-1866 (Early Snoop often gives lower memory read latency on 1P X99/C612 boards).
   - With all-core **Turbo Unlock**, apply `-50 mV` to `-70 mV` core/cache undervolt + active VRM cooling so sustained AVX2 MoE decode doesn't hit VRM/package thermal throttling.

4. **Scheduler (`BORE` / `sched_ext` + `ananicy-cpp`) & CPU Frequency**:
   - Keep CachyOS CPU performance mode active (`cpupower frequency-set -g performance` or `powerprofilesctl set performance`) so E5-2696 v3 stays in all-core Turbo without C6 wake latency.
   - If using `sched_ext` on CachyOS, `scx_bpfland` or default `BORE` with `-p` / `nice -n -5` gives low Core-0 CUDA latency; ensure `ananicy-cpp` does not demote `rustingstrata`.

5. **Recommended CachyOS Launch Command (Qwen 4 / Qwen Flash Next)**:
   ```bash
   # Build locally on Xeon E5-2696 v3 (targets native Haswell AVX2+FMA+F16C; optional LLD linker):
   RUSTFLAGS="-C target-cpu=native" cargo build --release --features cuda

   # Launch with mlock + 2 MB THP arena + Core-0 CUDA isolation + BMASS:
   STRATA_MLOCK_EXPERTS=1 \
   STRATA_HUGEPAGE=1 \
   STRATA_MOE_PREFETCH=1 \
   ./target/release/rustingstrata serve \
     --model ~/models/<qwen4-or-flash-next.gguf> \
     --gpu \
     --ctx 32768 \
     --kv q8 \
     --chunk 1024 \
     --arena \
     --pin \
     --threads 17 \
     --cache-ram 8192 \
     --spec-type ngram-simple \
     --tail-skip 4
   ```
   *(If exact unpruned `t = 0` logits are desired instead of `--tail-skip 4`, drop `--tail-skip 4` and pass `STRATA_MOE_BMASS=1` so only speculative `t >= 1` CPU singletons are pruned.)*

