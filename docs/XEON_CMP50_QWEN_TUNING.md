# Xeon E5-2696 v3 + 128 ГБ DDR3-1866 4Rx4 ECC + CMP 50HX 20 ГБ — Настройка под Qwen3.8-Flash-Next и Qwen4

Практическое руководство по сборке, тюнингу и 24/7-развёртыванию форка `st0rer/RustingStrata` на гибридной связке **Haswell-EP (18 ядер, 4-канальная DDR3-1866 ECC)** + **NVIDIA CMP 50HX 20 ГБ (Turing `TU102`, `sm_75`)** под Linux.

---

## 1. Профиль железа и архитектурные ограничения

| Компонент | Спецификация | Влияние на инференс |
| :--- | :--- | :--- |
| **CPU** | Intel Xeon E5-2696 v3 (Haswell-EP, 18 ядер / 36 потоков, `AVX2 + FMA3 + F16C + BMI1/2`, 45 МБ L3, all-core Turbo Unlock, `NUMA=1` / `CoD=Disabled`) | Собирайте бинарник нативно (`RUSTFLAGS="-C target-cpu=native"`). Используйте `--pin --threads 17`: физическое Ядро `0` остаётся драйверу CUDA и циклу хоста, физические ядра `1..=17` без HT-братьев крутят CPU-экспертов MoE. |
| **RAM** | 128 ГБ (`4×32 ГБ` DDR3-1866 ECC `4Rx4` LRDIMM, 4 канала, ~50–55 ГБ/с реального трафика) | Главный ограничитель скорости на CPU-промахах MoE и чтении таблиц PLE/Engram. Критично: все 4 аппаратных префетчера в BIOS (`MSR 0x1A4 = 0`), 4 канала на `1866 MT/s`, `vm.swappiness=1`, `kernel.numa_balancing=0`, `governor=performance`, отключённый `C6/C7`. |
| **GPU** | NVIDIA CMP 50HX 20 ГБ (`TU102`, `sm_75`, разблокированные compute/Tensor Cores и **PCIe Gen2 x16**, ~6–7 ГБ/с DMA) | 20 ГБ VRAM хватает одновременно под веса, префилл, **полные `256K` lossless `q8/q8` KV** (без выгрузки KV в ОЗУ) и ~6 870 горячих MoE-экспертов на старте с динамическим ростом `STRATA_KV_GROW_MOE=1`. |

---

## 2. Оптимизации и исправления в форке `st0rer/RustingStrata`

Все оптимизации сохраняют **точную IEEE FP32 математику** (без `FTZ/DAZ` и без деградации качества логитов):

### CUDA Turing (`sm_75`, [`src/cuda/kernels.cu`](../src/cuda/kernels.cu), [`src/cuda/mod.rs`](../src/cuda/mod.rs))
- **Фикс `Xid 13` в `deltanet_seq` при `STRATA_KV_GROW_MOE=1`:** на `sm_75` при `__launch_bounds__(256, 4)` компилятор `nvrtc` вытеснял 64-битный указатель в локальный стек (`STACK:16`), что приводило к порче старших бит и `Out Of Range Address` на повторе CUDA-графов при динамическом росте KV. Переход на `__launch_bounds__(256, 3)` и чтение указателей из `c[0x0]` убрал спилл полностью (`REG:77, STACK:0, LOCAL:0`, `0 Xid`) и открыл **+921 дополнительный эксперт в VRAM на `128K`** и полноценные **`256K` 100% в VRAM**.
- **CUDA `SNAP_STRIDE = 4` для DeltaNet:** как в Vulkan, снэпшоты DeltaNet пишутся с шагом 4 (`deltanet_seq` сохраняет `REG:77 STACK:0 LOCAL:0`, `0 Xid`), что в 3–4× снижает запись в GDDR6 на каждом verify, экономит `-87…151 МБ` VRAM (`+49…75` доп. экспертов в видеопамяти) и позволяет расширить `nsnap` до `8` под суффикс-бёрсты при меньшем расходе VRAM.
- **Ускорение GEMV/MoE на Turing:** 2-строчный split-load `QR<20>` (`IQ4_NL`) + `rpw=4` для `cols <= 640` (`-10.1%` времени ядра), 2-строчные BF16 `gemv`/`gemvn`, объединённый `gemvq2_silu` для `nt=1..4`, opt-in Split-K для `gemvn_bf16` (`STRATA_SK=2|4|8`), настраиваемая политика синхронизации `STRATA_CUDA_WAIT` (`spin` / `blocking` / `adaptive`).
- **CUDA QSA gather TurboQuant + `auto`** (портировано из PR #481).

### CPU Haswell-EP AVX2 ([`src/cpu_moe.rs`](../src/cpu_moe.rs), [`src/cpu_worker.rs`](../src/cpu_worker.rs), [`src/weights.rs`](../src/weights.rs))
- **Битово-точные AVX2-ядра:** многотокенные verify-ядра `dot2`/`dot3` (11 форматов квантования), 2-строчные AVX2 decode-ядра (`IQ4_NL`, `Q2_0`, `IQ2_S`, `IQ3_XXS`, `IQ3_S` без медленного на Haswell `vpgatherdd`), 1-операционный `_mm256_sign_epi8` для `IQ3_S`/`IQ2_S` (`N >= 2`), 256-битный `vpshufb` в `IQ4_NL`, битово-точный IEEE AVX2 `scatter_weighted_add` (contiguous + strided).
- **Opt-in 4-битная bit-exact перепаковка `Iq3R` (`STRATA_CPU_REPACK_IQ3=1`):** на системах с большим объёмом ОЗУ (например, 128 ГБ DDR3) после завершения CUDA `cuMemHostRegister` перепаковывает все MoE-тензоры `IQ3_XXS`/`IQ3_S` в единую 2 МБ hugepage-арену (`136 Б` на блок 256 весов, ~22.4 GiB на 54 тензорах за `~3 с`, 100% побитово идентично) с чистым `vpshufb`-ядром без скалярных LUT/`KSIGNS`-обращений (GPU продолжает читать компактные GGUF-байты). Автоматически пропускается, если остаётся `< 12 GiB` свободного запаса ОЗУ.
- **Воркер и кэш:** проверка таймаута `Instant::now()` в `wait_req`/`wait_req_hot` только раз в 256 спинов (убирает `~8.5%` циклов CPU на vDSO `clock_gettime` на 17 ядрах), прямой `memcpy` в WB pinned RAM, привязка к физическим ядрам `--pin` с исправлением гонки `on_pool`, убран шторм контекстов `PR_SET_TIMERSLACK`, `MADV_RANDOM` + фоновый lookahead для таблиц PLE/Engram (PR #428).

### Спекулятивное декодирование без потерь (`--mtp 3 --spec-type suffix`, [`src/gpu_model.rs`](../src/gpu_model.rs))
- **Компактный lossless MTP-шортлист:** для крупных словарей `>160K` токенов (например `Qwen3.8-Flash-Next`, 248K) шортлист драфтера ограничивает чисто ASCII/знаки верхним порогом `STRATA_MTP_SHORTLIST_CAP` (по умолчанию `98304`), **сохраняя 100% кириллицы (`U+0400..U+045F`) по всему словарю**. Это сокращает трафик `lm_head` MTP на ~30% без потери качества (основная модель всегда верифицирует по полному словарю, а скользящее окно 64 токена с 5% OOB-защитой автоматически откатывается при смене языка). Для отключения компактного порога задайте `STRATA_MTP_SHORTLIST_CAP=0`.
- **Батчевый `eh_proj` (`hc_n = 4`) + умный `hybrid_spec_step`:** в `mtp_forward` все `nt * hc` потоков гиперсвязей объединены в один батчевый `gemvn` (в **4× меньше чтений `eh_proj` из GDDR6**) с параллельными `rms_norm`; при `head=false && fast` убран лишний `g.sync()`; `hybrid_spec_step` отдаёт раунд `suffix` только при уверенном совпадении (`len >= 3 && order >= 4` или `len >= 4`, с бёрстами до `8` токенов через `SNAP_STRIDE = 4`), не сбивая MTP слабыми матчами. В опциональной `STRATA_MTP_COST=1` добавлен per-width EMA `verify_ns_w`.

### Портированные улучшения `serve` / API / профилировщика (из upstream `v1.8.7`)
- Веб-интерфейс чата, сохранение лимита контекста при выгрузке/переключении моделей, блокировка `usage.json.lock`, точный подсчёт токенов в Anthropic `/v1/messages/count_tokens`, `draft_n`/`draft_n_accepted` в `timings`, `return_progress` в стриминге, метрики Prometheus (`strata_model_info`, `strata_context_limit_tokens`), поэтапное профилирование MoE `pf_prof`, фикс KV Gemma 4 при смене изображения и чистое освобождение VRAM `dev_free()` при выходе.

---

## 3. Замеры скорости на реальной системе (`0 Xid`)

Стенд: `Xeon E5-2696 v3` (`3.4 ГГц` AVX2 / `3.8 ГГц` Turbo) + `128 ГБ DDR3-1866 ECC 4-ch` + `CMP 50HX 20 ГБ` (`180 Вт`, `+180/+800 МГц`, `PCIe Gen2 x16`), Ubuntu Linux.

### `Qwen3.8-Flash-Next` (`IQ3_S`, 51.3 GiB + 26.8 GiB PLE + 2.05 GiB MTP `Q4_0`, **lossless `q8/q8` KV**)

| Режим | Контекст | KV в ОЗУ | Экспертов в VRAM на старте | Prefill | Decode | Примечание |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `bench` (`32K`) | `32 768` | `0` | ~7 300+ | — | **`99.6 (пик 100.0) tok/s`** (`pp 4096`) / **`86.3 (пик 90.1) tok/s`** (`pp 16384`) | Макс. скорость на коротком окне |
| `bench` (`128K` + `KV_GROW_MOE=1`) | `131 072` | `0` | `7 056 / 25 088` | **`668.9 (пик 736.3) tok/s`** (`pp 4096`) / **`633–640 tok/s`** (`pp 16384`) | **`93.9 (пик 98.2) tok/s`** (`pp 4096`) / пик **`89.4 tok/s`** (`pp 16384`) | `+11.9%` vs `83.9 tok/s` без `KV_GROW_MOE` |
| `eval_ru_code` (`128K`, реальный RU+код) | `131 072` | `0` | `7 056 / 25 088` | — | **`57.7 (пик 62.9) tok/s`** (`77.0%` hit rate) | С `STRATA_PREFILL_PROTECT=0` (было `28.9–30.9`) |
| `bench` (`256K` + `KV_GROW_MOE=1` + `SNAP_STRIDE=4` + `Iq3R`) | **`262 144`** | **`0`** | **`6 919 / 25 088`** (`13 598 МБ`) | **`640.6–648.8 (пик 763.7) tok/s`** (`pp 4096`) | **`94.6–95.9 (пик 100.9) tok/s`** (`tg 256`) | `+3.4% / +5.8%` пик prefill vs `627.4 (722.1)` |
| `generate` (`256K`, реальный RU+Rust, `256 / 512 tok`) | **`262 144`** | **`0`** | **`6 919 / 25 088`** | **`165.9–175.9 tok/s`** (`84 tok`, `+27%`) | **`55.31 tok/s`** (`256t, temp=0`) / **`53.4–54.0 tok/s`** (`512t`) | Доля CPU-экспертов упала с `35.5–37.1%` до `26.5–28.4%`; `Iq3R` 100% побитово идентичен |

> **Почему `q8/q8`, а не `turbo4` для `Qwen3.8-Flash-Next`:** `q8/q8` даёт `PPL = 2.9671` (эквивалентно `f16/f16`, 0% потерь качества), а при 12 QSA-слоях занимает всего `3 264 МБ` на полных `262 144` токенах. В сочетании с `STRATA_KV_GROW_MOE=1` KV стартует с `6 МБ` (`512` токенов) и растёт в VRAM по требованию без выгрузки в DDR3.

### `Qwen4-35B-A3B` (`UD-IQ4_XS`, 19.1 GiB + 10.7 GiB Engram, `1M` `turbo4` KV)
- **`pp 512`:** `738.0 tok/s` (пик `894.0`) | **`tg 128`:** **`89.2 tok/s`** (пик `90.0 tok/s`)
- **`pp 4096`:** **`1 794.1 tok/s`** (пик `1 799.2`) | **`tg 128`:** **`87.9 tok/s`** (`5 370 / 10 240` экспертов в VRAM, `99.9%` hit rate)

### Профиль маршрутизации важнее свапов (обновление, `Qwen3.8-Flash-Next`, 262K)

| Режим (64 / 256 токенов, `temp=0`) | Профиль | Hit rate | CPU-эксперты | Prefill 84 tok | Decode |
| :--- | :--- | :--- | :--- | :--- | :--- |
| Холодный/чужой профиль, `ADAPT_SWAPS=0` | `.ru_code_base` | 57.5-58.2% | 56% | 133-135 tok/s | 59.7-61.2 / 55.7 tok/s |
| Холодный профиль + `STRATA_SETTLE_PROMPT=1` | `.ru_code_base` | 76.1% (64t) / 72.5% (256t) | 41-44% | 65 tok/s (2 611 копий) | 74.8 / 63.6 tok/s |
| **Прогретый профиль того же рабочего класса** | `.fresh_code` | **95.0%** (64t) / **93.9%** (256t) | **16.6-19.1%** | **233-242 tok/s** | **83.8-85.4 / 75.0 tok/s** |

- **Что дало +65% / +47% без разгона и без потери качества:** файл `profile-qwen4exp-48x512-1224.f32` — это распределение обращений к 25 088 экспертам (49 слоёв). Старый профиль от другого диалога ставил в `7 115` слотов VRAM экспертов с hit ~58%; при этом GPU простаивал, а CPU-эксперты читали до `963 МБ/токен` при DDR3 ~50 ГБ/с. Если удалить профиль и один раз прогнать рабочий тип запроса, движок запишет профиль по фактическому декоду; на следующем запуске `fill` выбирает горячие для этого класса ответов эксперты, hit растёт до **94-95%**, CPU-доля падает до **16-19%** (`1.7-1.9 мс/токен`), и декод идёт **~84-85 tok/s на 64 токенах / ~75 tok/s на 256** (`--threads 24 --vram-margin 128`, без `STRATA_SK`; с `threads 17 --pin --vram-margin 512` — 80.9 / 74.4 tok/s). В `serve` с `threads=24`, `pin=false`, `vram-margin=384` и тем же прогретым профилем API-запрос на 64 токена дал **87.6 tok/s** (`hit 89.0%`, черновики `50/53 = 94.3%`); `vram-margin=128` в `serve` падает на первом же запросе (`3 MiB requested with 66 MiB free`), поэтому в роутере оставлен `384`. Целевая модель, KV `q8/q8` и lossless-верификация MTP не меняются: sha256 64-токенного ответа `41cd27fc041b` совпадает у всех вариантов; у 256-токенного — `e485fdf92b9d`. Профиль хранит только счётчики маршрутизации, его можно безопасно удалить (движок создаст заново) и пересоздать на репрезентативном запросе.
- **`STRATA_SETTLE_PROMPT=1`** — холодный старт без прогретого профиля: раскладывает слоты по маршрутизации промпта (2 611 копий, +0.65 с к prefill), даёт hit 72-76% и 64-75 tok/s. С прогретым профилем его включать нельзя: он перезаписывает раскладку на промптную (hit 95% -> 72%).
- **Почему `STRATA_ADAPT_SWAPS=16` больше не нужен:** найден баг: `adapt` мог срабатывать несколько раз подряд/за раунд и делать ~1 000 свапов за 64 токена; свап одного эксперта через PCIe (~2 МБ, 6-8 ГБ/с) дороже экономии CPU на коротком ответе (нужно >8 будущих промахов на скопированного эксперта). Исправлен триггер (по позиции токена), добавлены неблокирующие копии на `copy`-стрим с публикацией на следующем verify и общий бюджет свапов (глобальный top по value/byte; `STRATA_ADAPT_PER_POOL=1` возвращает старое поведение). С warmed-профилем оптимально `STRATA_ADAPT_SWAPS=0`.
- **IQ2R/arena pin не внедрять:** `STRATA_CPU_REPACK_IQ2=1` (4-битная `Iq2R` арена, 138 Б/256, bit-exact) замедлил CPU-эксперты (плотнее упаковка +68% байт; 8.53 против 7.94 µs/токен; 64t 46.86 против 59.95 tok/s) — ядра упираются в DDR3. `STRATA_ARENA_PIN=0` дал 60.13 против 59.66 tok/s и замедлил prefill (125 против 135) — THP не был узким местом. Оба оставлены opt-in.
- **Где потолок и как взят 100+ tok/s (обновление 2026-12-21):** при hit 95% CPU-воркер занимает ~16-19% времени, а GPU-ядра — ~11 мс/токен. На холодном свежем RU+Rust промпте `generate` (84 входа, 64 выхода, профиль `.fresh_code`, `--mtp 3 --spec-type suffix`, без совпадений в суффиксе) декод остаётся **86-87 tok/s**: `--mtp 4/5/7` дали 79.9/68.9/67.1 tok/s даже после того, как CUDA `gemvn`/`gemv_row` научили проверять 5-8 строк за один проход весов — каждый лишний ряд verify тащит своих экспертов и свой draft, и амортизации dense-весов не хватает. Другое дело — `serve` с повторами: ngram/suffix-черновики дают бурсты до 7 токенов (+бонус = 8 строк), а раньше `gemvq` при `nt > 4` решал батч как 4+остаток и читал все dense-матрицы дважды. Теперь `nt=5..8` идут одним проходом, а суффиксный черновик ограничен 7 токенами (8 строк): на одном и том же API-промпте (98 входных, 64 выходных, temp=0) запросы 1/2/3 дали у старого бинаря **85.4 / 99.9 / 95.4 tok/s**, у нового — **91.5 / 109.1 / 108.7 tok/s** (принято 50/53, 53/56 и 54/57 черновиков; повторный запрос попадает в глобальный suffix-корпус). То есть 100+ достигнуты на тёплых/повторяющихся промптах без разгона и без потерь качества; cold-start прозаический промпт без suffix-совпадений по-прежнему упирается в ~87 tok/s. `STRATA_VERIFY_GEMM=2/4`, `STRATA_RPW(_MOE/_DENSE)=2/4/8`, `STRATA_GEMV_BLOCK_MOE/DENSE=128/512`, `STRATA_BF16_RPW=1`, `STRATA_MTP_SHORTLIST_CAP=0`, `STRATA_SK` и `--spec-type none` — всё в пределах ±1-2% или хуже. sha256 64-токенного `generate`-ответа `41cd27fc041b` одинаков для mtp3/4/5/7: верификация идёт по полному словарю, качество не менялось.

---

## 4. Сборка и настройка Linux 24/7

### Сборка прямо на целевом Xeon
```bash
RUSTFLAGS="-C target-cpu=native" cargo build --release
install -m 755 target/release/rustingstrata ~/.local/bin/rustingstrata
```

### Настройка ОС и ядра Linux
1. **Параметры ядра (`/etc/default/grub`):**
   - `pci=realloc=on intel_iommu=on iommu=pt intel_pstate=passive` (плюс `dis_ucode_ldr`, если используется BIOS-анлок Turbo Boost).
   - В BIOS отключите `Cluster-on-Die (CoD)`, оставьте `Package C State Limit = C2` и выключите `C6/C7` при андервольте.
2. **Память и планировщик (`/etc/sysctl.d/99-ai-workstation.conf`):**
   ```ini
   vm.nr_hugepages=4096
   vm.swappiness=1
   vm.vfs_cache_pressure=50
   kernel.numa_balancing=0
   ```
3. **Губернатор CPU:** держите `performance` (`cpupower frequency-set -g performance`), чтобы Haswell-EP не терял миллисекунды на пробуждении ядер между слоями MoE.
4. **Файловая система (если Btrfs):** отключите сжатие и CoW на каталоге моделей (`chattr +C ~/models`), не храните GGUF в `/tmp` (`tmpfs`).
5. **Лимит `memlock`:** при использовании `systemd` укажите `LimitMEMLOCK=infinity` в unit-файле (или в `/etc/security/limits.d/99-strata.conf`).

---

## 5. Пример конфигурации роутера и `systemd`-сервиса

### `router.conf` (полный нативный `256K` 100% в VRAM без `kv-host`)
```ini
[qwen38-flash-next]
model = /path/to/models/Qwen3.8-Flash-Next-IQ3_S.gguf
mtp-model = /path/to/models/mtp-Qwen3.8-Flash-Next-Q4_0.gguf
gpu = true
arena = true
pin = true
fast-cpu = true
prefill-cpu = true
threads = 17
vram-margin = 512
ctx = 262144
k = q8
v = q8
chunk = 1024
cache-ram = 8192
mtp = 3
spec-type = suffix
preserve-thinking = true

[qwen38-flash-next-fast32k]
model = /path/to/models/Qwen3.8-Flash-Next-IQ3_S.gguf
mtp-model = /path/to/models/mtp-Qwen3.8-Flash-Next-Q4_0.gguf
gpu = true
arena = true
pin = true
fast-cpu = true
prefill-cpu = true
threads = 17
vram-margin = 384
ctx = 32768
k = q8
v = q8
chunk = 1024
cache-ram = 8192
mtp = 3
spec-type = suffix
preserve-thinking = true
```

> **Почему `vram-margin = 512` для `256K`:** при `262 144` буфер `save_state` и CUDA-графы требуют чуть больше свободного запаса, чем на `32K/128K`. При `384` первый запрос может упереться в порог `margin / 2` (`192 MiB`), тогда как `512` даёт стабильный запас без единого OOM.

### `/etc/systemd/system/rustingstrata.service`
```ini
[Unit]
Description=RustingStrata 24/7 LLM Server
After=network-online.target
Wants=network-online.target

[Service]
Type=simple
User=<your-user>
Group=<your-user>
Environment=CUDA_VISIBLE_DEVICES=0
Environment=CUDA_DEVICE_ORDER=PCI_BUS_ID
Environment=STRATA_KV_GROW_MOE=1
Environment=STRATA_PRELOAD_PLE=1
Environment=STRATA_CPU_REPACK_IQ3=1
Environment=STRATA_PREFILL_PROTECT=0
Environment=STRATA_ADAPT_EVERY=24
Environment=STRATA_ADAPT_SWAPS=16
ExecStart=/usr/local/bin/rustingstrata serve --addr 0.0.0.0:8080 --router /path/to/router.conf
Restart=on-failure
RestartSec=10
LimitNOFILE=65536
LimitMEMLOCK=infinity

[Install]
WantedBy=multi-user.target
```

### Ключевые env-переменные для гибридного `serve`
- `STRATA_KV_GROW_MOE=1` — KV стартует с `512` позиций и растёт по требованию до `--ctx`, отдавая всё свободное место горячим MoE-экспертам в VRAM (на `sm_75` работает стабильно с `0 Xid` благодаря фиксу `deltanet_seq`).
- `STRATA_PRELOAD_PLE=1` — на системах с достаточным объёмом ОЗУ (например 128 ГБ DDR3) один раз последовательно прогревает отдельный `26.8 ГБ` PLE/Engram-шард в page cache при старте, полностью исключая случайные NVMe page faults на новых токенах.
- `STRATA_CPU_REPACK_IQ3=1` — перепаковывает `IQ3_XXS`/`IQ3_S` MoE-эксперты в 2 МБ hugepage-арену (`~22.4 GiB`, 100% bit-exact) после CUDA `cuMemHostRegister` для чистого AVX2 `vpshufb`-декода на CPU; в сочетании с `cache-ram = 8192` задействует свободную DDR3-память без риска OOM/swap.
- `STRATA_PREFILL_PROTECT=0` — позволяет префиллу сразу перестраивать слоты экспертов под тематику/язык текущего диалога (по умолчанию в `serve` префилл ограничен перестановкой <=10% слотов, что замедляет переход между языками/кодом).
- `STRATA_ADAPT_EVERY=24`, `STRATA_ADAPT_SWAPS=16` — плавная онлайн-адаптация горячих экспертов в процессе генерации.
- `STRATA_CUDA_WAIT=spin|blocking|adaptive` — выбор политики ожидания CUDA-стрима (по умолчанию `spin`).
- **MTP draft-only оптимизации (opt-in, 100% lossless верификация):** `STRATA_MTP_Q4=proj|head|all` переквантовывает только веса черновика MTP в `Q4_0` (целевая модель не меняется): `proj` — плотные проекции MTP-слоя (если в MTP GGUF они уже `Q4_0`, как в `mtp-...-Q4_0.gguf`, режим ничего не делает), `head` — непрерывная `Q4_0`-копия строк shortlist `lm_head` (для 111K строк +153 МБ VRAM и −59 GPU-экспертов); `STRATA_MTP_MIN_P=0.4..0.5` — ранняя остановка драфта по `max_prob` (CUDA-ядро `argmax_maxprob`). A/B на `Qwen3.8-Flash-Next-IQ3_S` (`mtp=3`, `suffix`, 256 токенов RU+Rust): база ~54.9 tok/s, `MTP_Q4=proj` — no-op (MTP уже `Q4_0`), `MTP_Q4=head` ~52.6 tok/s (медленнее из-за −59 экспертов), `MIN_P=0.4/0.5` ~53.4–54.2 tok/s — без выигрыша при высокой доле принятия (~75%). Оставлять выключенными; включать только после замера на конкретном MTP GGUF/профиле.
- **Turing split-load `QR<2>`/`QR<42>`:** специализации `QR` для `Q4_0` и `Q2_0` подключены к `gemv_`/`moe_gemv_` (`gemv_rows_q`) на CUDA — побитово те же суммы, что у `QI<2>`/`QI<42>`, меньше отдельных загрузок на строку.
- `STRATA_MTP_SHORTLIST_CAP=N` — порог компактного lossless MTP-шортлиста (по умолчанию `98304` для словарей `>160K` со 100% кириллицы; `0` отключает компактный порог).
- `STRATA_SK=2|4|8` — опциональный Split-K для `gemvn_bf16` (`nt=1..4`; по умолчанию выключен).
