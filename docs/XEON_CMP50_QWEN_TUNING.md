# Xeon E5-2696 v3 + 128 ГБ DDR3L-1866 4Rx4 + CMP 50HX 20 ГБ — Настройка под Qwen 4 и Qwen Flash Next

## Профиль железа и узкие места

| Компонент | Точная спецификация | Ключевое влияние на движок |
| :--- | :--- | :--- |
| **CPU** | Intel Xeon E5-2696 v3 (Haswell-EP, 18 ядер / 36 потоков, AVX2 + FMA3 + F16C, без AVX-512, 45 МБ L3, all-core Turbo Boost unlock) | Собирайте бинарник прямо на этой машине (`.cargo/config.toml` задаёт `rustflags = ["-C", "target-cpu=native"]`) для активации AVX2+FMA+F16C. Никогда не ставьте >18 рабочих потоков и не грузите HT-потоки. Оставьте физическое Ядро 0 под драйвер CUDA и опрос mailbox (`--pin`). |
| **RAM** | 128 ГБ = 4×32 ГБ Samsung `M386B4G70DM0-CMA3Q` (DDR3L-1866 PC3L-14900L **4Rx4** Load-Reduced ECC, 4 канала, ~50 ГБ/с чтения, повышенная задержка переключения 4 рангов) | Отсекайте избыточные `t >= 1` одиночные промахи экспертов на CPU через `MOE_BMASS` (`--tail-skip` / `STRATA_MOE_BMASS=1`), держите нарезку по 64 строки для средних MoE (`ff <= 1024`) и программную предвыборку `_mm_prefetch` (`cpu_moe.rs`). Во всех пулах Rayon включён x86 MXCSR `FTZ|DAZ` во избежание 100-тактовых FP-assist остановок на субнормалах. |
| **GPU** | NVIDIA CMP 50HX (Turing `TU102`, `sm_75`, 20 ГБ VRAM, **разблокированный compute / Tensor Cores (`m16n8k8` FP16 + `m8n8k16` INT8) и разблокированный PCIe Gen2 x16** (~6–7 ГБ/с DMA)) | Берегите VRAM под кэш горячих экспертов (`--kv q8`, либо `--kv q4` с Marlin `f16x2` деквантом, `--chunk 1024..2048`). Разблокированный INT8 TC `m8n8k16` (`turing_i8`) и PCIe Gen2 x16 позволяют эффективно стримить экспертов в **prefill** (`stage_early` + `adjust_cpu_frac`); для 1-токенного **decode** 4-канальная DDR3-1866 (~50 ГБ/с) по-прежнему в 7–8× шире PCIe Gen2 x16 (~6–7 ГБ/с), поэтому оставляйте `--host-share 0`. |

## Внедрённые оптимизации движка под этот конфиг

1. **Привязка к физическим ядрам (`--pin`, [`src/cpu_worker.rs`](../src/cpu_worker.rs))**:
   - Использует `GetLogicalProcessorInformationEx(RelationProcessorCore)` + `SetThreadGroupAffinity` на Windows (и sysfs-топологию + `sched_setaffinity` на Linux).
   - Фиксирует поток CUDA/хоста на физическом Ядре 0 (`pin_host`), а воркеров `strata-experts-{i}` — строго на первых логических потоках физических ядер `1..=17`, убирая конкуренцию за Ядро 0 и перегрузку шины/L3 HT-братьями.
2. **Взвешенное отсечение `MOE_BMASS` в `CpuWorker` ([`src/cpu_worker.rs`](../src/cpu_worker.rs))**:
   - Во время многотокенной спекулятивной верификации (`nt >= 2`) на внутренних MoE-слоях при `--tail-skip > 0` или `STRATA_MOE_BMASS=1` сохраняет якорный токен `t = 0`, всех GPU/резидентных экспертов (`slot != -1`) и общих экспертов (`cnt >= 2`), отбрасывая только слабые одиночные CPU-промахи на `t >= 1` (`sum(0.85^t * w) < 0.20`).
3. **Haswell-оптимизированный планировщик `WorkLane`, расширенный `dot2_*`, `rows_x8` в `matmul_q8k` и префетч под 4Rx4 DDR3 ([`src/cpu_moe.rs`](../src/cpu_moe.rs))**:
   - **Изолированные полосы `WorkLane` / `dispatch_units` (`#[repr(align(64))]`)**: в `matvec`, `matvec_q8k`, `matmul_q8k`, `batch_rows`, `group_rows`, `DecodeExpertScratch::run` и `VerifyExpertScratch::run_fused_raw` (включая транспонирование `dtmp -> out`) убраны общий атомарный счётчик `next_a` и work-stealing `par_chunks_mut` / вложенных `par_iter`. Каждый из 17–18 потоков последовательно проходит свой непрерывный диапазон строк одного эксперта (минимум межкольцевых RFO по Dual-Ring шине Haswell-EP и больше попаданий в открытые DRAM-страницы на **4Rx4** DDR3), и лишь по исчерпании своей полосы добирает задачи из соседних с read-only проверкой.
   - `int_dot2` (`dot2_iq4xs`, `dot2_iq4nl`, `dot2_q4` для `Q4_0`/`Q4_1`/`Q5_0`/`Q5_1`, `dot2_q4k`, `dot2_q5k`, `dot2_q6k`, `dot2_q8_0`) одновременно декодирует **2 строки весов** на общую загрузку активаций `xq`, вдвое сокращая чтения `Q8K` из L1d и перекрывая LFB-задержки `4Rx4` DDR3-1866 (побитово точно).
   - Для `--fast-cpu` / многотокенного `matmul_q8k` (`n >= 4`) подключён 8-строчный `rows_x8_into` (`Q4_K`, `Q6_K`, `Q3_K`, `Q2_K`, `Q8_0`) с переиспользуемым буфером `tile` на поток (без лишних аллокаций).
   - Многотокенные `dotn_q8_0<4/8>` и `dotn_q6k<4/8>` загружают веса ровно 1 раз на 4–8 токенов в AVX2-регистры, `prefetch_row` предвыбирает на 2–3 строки вперёд **до 2048 байт на строку** (шаг 128 Б), порог спин-ожидания `claim_down` поднят с 256 до **8192** тактов (~25 мкс на Haswell перед `yield_now()`), а нарезка чанков в `DecodeExpertScratch::run` и `VerifyExpertScratch::run_fused_raw` адаптируется (`16/32/64` строк) под число потоков.
4. **PTX-оптимизации для Turing `sm_75` ([`src/cuda/kernels.cu`](../src/cuda/kernels.cu), [`src/cuda/mod.rs`](../src/cuda/mod.rs))**:
   - Исправлен хост-диспатч `turing_i8` (`m8n8k16` INT8 Tensor Core `gemmi_*` в `q8_x`/`mmq`/`int8_gemm`), добавлены `lop3.b32` в распаковку `Q3_K`/`Q5_K`/`Q6_K`, бес-`I2F` Marlin `f16x2` деквантование для `--kv q4`, `ld.global.cs` в `QR<8/12/13>`, 128-битная `uint4`-запись в WC mailbox `moe_route` и coalesced транспонированный `[nexp, rank, n_embd]` буфер для `lora_b`.
5. **Онлайн-калибровка, динамический solo-MTP под `--parallel` и умное управление 128 ГБ хост-памятью ([`src/memory.rs`](../src/memory.rs), [`src/gpu_model.rs`](../src/gpu_model.rs), [`src/main.rs`](../src/main.rs))**:
   - **Онлайн-адаптивная глубина черновиков `DraftPolicy` (`--mtp`, `--draft-model`)**: вместо жёсткого окна промахов движок регрессией замеряет реальную стоимость шага `draft_ms` и наклон верификации `verify_ms(w) = base + slope * (w - 1)`, собирает по-позиционную статистику принятия и 10-биновую калибровку уверенности (`temp > 0` / DFlash2), автоматически обрезая длину черновиков прямо внутри шага, когда лишний токен перестаёт окупаться на гибриде CMP 50HX + DDR3-1866 (`STRATA_MTP_ADAPT=0` для отключения).
   - `dflash_spec_step`, `hybrid_spec_step` и `ngram_spec_step` замеряют время `step`/`verify` и калибруют `NgramDrafter::observe_verify_cost` (`ApexChain` + `ApexCalib`), а однопроходный `suffix_draft_with_order` ускоряет CPU-драфтинг.
   - При `--parallel N` + `--mtp` / `--spec-type` работает динамический solo-режим (`lone_round`): когда активен один диалог (например основной агент Hermes), спекулятивное декодирование включено на полной скорости; при появлении субагента слоты переходят в `step_batch` без потери сессий. Поддержана спекулятивная проверка с `grammar` и `logit_bias` (`Constraint::prune_drafts` + `verify_for_sampler`), а динамический гибридный шортлист экспертов (`Shortlist + 512`) добирает горячих экспертов сверх базовой квоты VRAM.
   - Отложенные в `--cache-ram` состояния удерживаются в физической RAM (`LockedBytes` / `WorkingSetLedger`, отключаемо `STRATA_LOCK_PARKED=0`) с ценностным вытеснением `--cache-ram-eviction value` (защита длинных сессий и системного промпта от одноразовых подзапросов).
   - HTTP-сервер в [`src/main.rs`](../src/main.rs) включает `TCP_NODELAY` и отправляет SSE-события одним `write_all`.

## Рекомендуемые команды запуска

Сначала соберите движок локально прямо на машине с E5-2696 v3:
```powershell
cargo build --release --features cuda
```

### Qwen 4 (`qwen4exp`) / Qwen Flash Next (`qwen35moe` / `qwen3next`)
```powershell
# Баланс максимального качества и высокой скорости на 20 ГБ CMP 50HX + 128 ГБ 4Rx4 DDR3 + E5-2696 v3 Turbo:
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

**Дополнительный прирост полосы DDR3 (минимальное влияние на качество длинных рассуждений):**
- Добавьте `--tail-skip 4` (включает `MOE_BMASS` при верификации, оставляя `t = 0`, общих экспертов и топ-4 веса нетронутыми), либо задайте `$env:STRATA_MOE_BMASS = "1"` при `--tail-skip 0`, чтобы генерация `t = 0` была на 100% без потерь, а отсекались только спекулятивные `t >= 1` CPU-промахи.
- Добавьте `--arena` для стабильного удержания памяти KV на Windows, и не включайте `--prefill-cpu`, если prefill помещается в VRAM.
- Настройки Windows/BIOS: схема питания — **Высокая производительность (High Performance)**, 4 канала DDR3 на **1866 MT/s**, Single-Node UMA (Cluster-on-Die выключен).

---

## Глубокая настройка под CachyOS Linux (`linux-cachyos` + Btrfs + ZRAM + BORE / `sched_ext`)

### Встроенные в движок фиксы для Linux
- **Изоляция координатора от Ядра 0 и `PR_SET_TIMERSLACK` ([`src/cpu_worker.rs`](../src/cpu_worker.rs)):** поток `strata-cpu-experts` уходит с Ядра 0 (`pin_coordinator`) на рабочие ядра `1..=17`, а таймерный slack снижается до `1000` нс вместо дефолтных 50 мкс Linux.
- **`MADV_POPULATE_READ` при прогреве весов ([`src/weights.rs`](../src/weights.rs)):** при старте `preload` на ядре Linux 5.14+ заселяет PTE заранее одним системным вызовом `madvise(..., 22)` на каждые 2 МБ, убирая minor page faults на первом токене.
- **2 МБ HugePages при CUDA-пининге ([`src/cuda/mod.rs`](../src/cuda/mod.rs)):** `remap_anon` выставляет `madvise(..., MADV_HUGEPAGE)` для `cuMemHostRegister_v2`, снижая промахи dTLB/STLB на Haswell.
- **Фикс `STRATA_HUGEPAGE=0` ([`src/gguf.rs`](../src/gguf.rs)):** корректно отключает THP при значении `"0"`.

### Настройка CachyOS и команда запуска

1. **Ловушка Btrfs `compress=zstd` (включена в CachyOS по умолчанию):**
   - На сжатом разделе Btrfs при потоковом чтении больших GGUF ядро тратит CPU на постоянную распаковку блоков.
   - Перед копированием моделей отключите CoW и сжатие на целевой папке:
     ```bash
     mkdir -p ~/models
     chattr +C ~/models   # отключает CoW и сжатие для новых копируемых туда GGUF
     ```
   - Никогда не храните GGUF в `/tmp` в CachyOS (`/tmp` смонтирован в `tmpfs` в RAM и съедает двойной объём памяти).

2. **ZRAM (`vm.swappiness`), `RLIMIT_MEMLOCK` и Transparent HugePages (128 ГБ DDR3):**
   - В CachyOS по умолчанию высокий `vm.swappiness` под ZRAM (100–150), что может сжимать неактивные страницы MoE в CPU ZRAM.
   - Выдайте безлимитный `memlock` для `STRATA_MLOCK_EXPERTS=1` (`/etc/security/limits.d/99-strata.conf`):
     ```text
     * soft memlock unlimited
     * hard memlock unlimited
     ```
   - Проверьте режим THP и примените PCIe/sysctl-тюнинг с помощью [`tools/tune_xeon_pcie.sh`](../tools/tune_xeon_pcie.sh):
     ```bash
     cat /sys/kernel/mm/transparent_hugepage/enabled  # лучше [madvise] + defrag=defer+madvise
     bash tools/tune_xeon_pcie.sh                     # аудит текущих параметров (read-only)
     sudo bash tools/tune_xeon_pcie.sh --apply        # swappiness=1, sched_autogroup=0, THP madvise, performance
     ```
   - При загрузке очень крупных моделей (>100 ГБ) с `STRATA_MLOCK_EXPERTS=1` учитывайте `systemd-oomd`: чтение GGUF с диска заполняет page cache и при малом запасе unpinned RAM `systemd-oomd` может убить процесс по PSI (`memory pressure > 50%`). Помогает запуск без жёсткого `systemd-oomd` давления на scope или освобождение page cache читаемых файлов (не сбрасывайте кеш для таблиц PLE/Engram!).

3. **Разблокированная CMP 50HX (`cmp50 unlock` + PCIe Gen2 x16 + `turing_i8`):**
   - Проверьте реальный линк после старта (`nvidia-smi -q -d PCIE` / `lspci -vv | grep LnkSta` -> `Speed 5GT/s (Gen2), Width x16`). Включите persistence (`sudo systemctl enable --now nvidia-persistenced && sudo nvidia-smi -pm 1`) или `nvidia-pstated`, чтобы `TU102` не зависал в P8 между запросами.
   - Для PCIe Gen2 x16 на Xeon добавьте в `/etc/modprobe.d/nvidia-strata.conf` параметр **`options nvidia NVreg_EnablePCIERelaxedOrderingMode=1`**, а в командную строку ядра Linux — **`iommu=pt pcie_aspm=off pci=pcie_bus_perf intel_idle.max_cstate=1`** (убирает трансляционные и энергосберегающие задержки PCIe DMA и пробуждения ядер между слоями MoE).
   - С активным `cmp50 unlock` (полные тензорные ядра `m16n8k8` FP16 + `m8n8k16` INT8 с фиксом `turing_i8` в `cuda/mod.rs`) и PCIe Gen2 x16 (~6–7 ГБ/с DMA) **prefill** (`--chunk 1024..2048`) эффективно использует асинхронный стейджинг экспертов поверх CPU (`stage_early` + `adjust_cpu_frac`), особенно при `STRATA_MLOCK_EXPERTS=1`.
   - **Выбор KV-кэша (`--kv q4` против `--kv q8`):** благодаря Marlin `f16x2` декванту в `ldkv<2>` режим `--kv q4` не упирается в 1/4-rate `I2F` и освобождает дополнительные гигабайты из 20 ГБ VRAM под горячих экспертов Qwen 4 / Qwen Flash Next на длинных контекстах (`--ctx 32768..65536`).
   - **Политика разделения для decode и спекулятивного драфтинга:**
     - Даже на PCIe Gen2 x16 (~6–7 ГБ/с) физические ядра Xeon на 4-канальной DDR3-1866 (~50 ГБ/с) быстрее zero-copy DMA по PCIe для одиночных токенов — оставляйте `--host-share 0`.
     - На гибридном CPU+GPU спекулятивном декодировании с DFlash2 не занижайте порог принятия драфта ниже `--draft-conf 0.8`: отклонённые токены активируют лишних уникальных экспертов на CPU, и их прогон по DDR3 съедает весь выигрыш.
     - Если конвертируете драфтер в `Q4_0` (`STRATA_DFLASH_Q4=1`), конвертируйте из исходных весов `BF16` (`safetensors`), а не переквантовывайте из уже сжатого `Q8_0` (иначе накапливается двойная ошибка округления).
     - Для тяжёлых по вычислениям квантов вроде `IQ1_S` / `IQ2_*` иногда выгодно слегка превысить число физических ядер за счёт частичного SMT (например `--threads 20` на 18C/36T, но не все 36 потоков, чтобы не душить Ядро 0 / запуск CUDA), тогда как для memory-bound `Q4_K`/`Q8_0` оставляйте `17` потоков без HT.
   - Проверьте `STRATA_MOE_PREFETCH=1` и `STRATA_GEMV_LOADW=1` на ваших GGUF-квантизациях.

4. **BIOS для Xeon E5-2696 v3 (`CoD`, Snoop Mode, Turbo Unlock):**
   - **Отключите Cluster-on-Die (CoD)** в BIOS, чтобы все 18 ядер + 45 МБ L3 + 4 канала DDR3-1866 работали единым UMA-доменом.
   - Сравните **Early Snoop** и **Home Snoop** для 4-ранговой `4Rx4` DDR3-1866.
   - При all-core **Turbo Unlock** сделайте андервольт ядра/кэша `-50..-70 мВ` и обеспечьте обдув VRM.

5. **Планировщик CachyOS (`BORE` / `sched_ext`) и частоты CPU:**
   - Держите профиль производительности (`cpupower frequency-set -g performance` или `powerprofilesctl set performance`), чтобы E5-2696 v3 держал all-core Turbo без задержек пробуждения из C6.
   - Убедитесь, что `ananicy-cpp` не понижает приоритет процесса `rustingstrata`.

6. **Рекомендуемая команда запуска под CachyOS (Qwen 4 / Qwen Flash Next):**
   ```bash
   # Сборка прямо на Xeon E5-2696 v3 (под Haswell AVX2+FMA+F16C):
   RUSTFLAGS="-C target-cpu=native" cargo build --release --features cuda

   # Запуск с mlock + 2 МБ THP ареной + изоляцией Core-0 для CUDA + BMASS:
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
   *(Если нужны строго неизменённые логиты на шаге `t = 0`, уберите `--tail-skip 4` и передайте `STRATA_MOE_BMASS=1`, чтобы отсекались только спекулятивные `t >= 1` CPU-промахи.)*
