# Результаты на V100

Машина: Tesla V100-SXM2-32GB, драйвер 580.178.04, Vulkan 1.4.312, CachyOS.
`strata` v1.2.0 + исправление разделяемой памяти для `gemmi_dp` (ветка `v100`).

## 2026-11-06 — Qwen3.6-35B-A3B-UD-Q2_K_XL.gguf, Vulkan

```
plan: weights+state+scratch 2580 MB (KV 642 MB for 32896 tokens, prefill 512 MB),
      expert slots 10040 MB, resident experts 10240/10240
pp    512: prefill  635.6 (361.6-774.2) tok/s | tg 128: decode 109.8 (82.7-123.4) tok/s
pp   4096: prefill 1423.9 (1422.0-1427.0) tok/s | tg 128: decode 108.6 (91.1-117.7) tok/s
pp  32768: prefill  523.5 (522.1-525.1) tok/s | tg 128: decode  95.7 (95.4-96.1) tok/s
expert hit rate 100.0% (0 misses), cache swaps 0
```

Примечание: первое повторение `pp 512` включает компиляцию пайплайнов Vulkan;
установившееся значение составляет ~775 tok/s.

## 2026-11-06 — Qwen3.8-27B-UD-Q4_K_XL.gguf, Vulkan (плотная модель, без тензорных ядер)

```
plan: weights+state+scratch 17118 MB (KV 512 MB for 8192 tokens, prefill 706 MB)
pp    512: prefill 317.9 (315.8-319.4) tok/s | tg 128: decode 27.6 (27.5-27.7) tok/s
pp   4096: prefill 291.1 (290.5-291.6) tok/s | tg 128: decode 26.6 (26.1-26.9) tok/s
```

## Эталон llama.cpp (та же видеокарта)

Замеры выполнены с помощью `llama-server` (`/completion`, `cache_prompt: false`, temp 0):

| Модель | промпт | префилл | декод |
| --- | --- | --- | --- |
| Qwen3.6-35B-A3B Q2_K_XL | 416 tok | 496 tok/s | 101.9 tok/s |
| Qwen3.6-35B-A3B Q2_K_XL | 1261 tok | 1243 tok/s | 101.9 tok/s |
| Qwen3.6-35B-A3B Q2_K_XL | 2941 tok | 1352 tok/s | 99.3 tok/s |
| Qwen3.8-27B Q4 (логи продакшена) | 1092 / 4381 tok | 292 / 491 tok/s | ~49-53 tok/s |

## Примечания

- До исправления любой фрагментированный (chunked) префилл на Vulkan завершался ошибкой
  `Xid 13 SKEDCHECK18_L1_CONFIG_TOO_SMALL` и потерей устройства.
- Инструкций `mma` и `cp.async` архитектуры sm_80 на sm_70 не существует: бэкенду CUDA требуется
  порт, описанный в `docs/ROADMAP.md`.

## 2026-11-07 — M0-T4 предварительная проверка (preflight) разделяемой памяти (Vulkan, V100)

```
strata check --backend vulkan: maxComputeSharedMemorySize 49152
  60 (kernel, spec) pairs checked, largest gemmi_dp = 49152 (at the limit, accepted)
  no cooperative-matrix kernels (gemmi, gemmi_s, gemm_f, gemm_fs) on this device
  cost 1.1-4.8 ms

STRATA_VK_SMEM_LIMIT=40000: exit 1
  vulkan: kernel gemmi_dp with specialization [[0, 13, 176, 176947200, 0]]
  needs 40960 bytes of shared memory; this device allows 40000
  (raised before any weight upload)

bench --pp 512  --tg 128 --ctx 32768: prefill 761.6, decode 121.4 tok/s
bench --pp 4096 --tg 128 --ctx 32896 (x3): prefill 1401-1404, decode 115.5-116.2 tok/s
same-window v100 baseline: prefill 1398-1407, decode 113.9-115.5 tok/s -> no regression
no new Xid; device usable after the forced-oversize run
```

Примечание: значения 1423.9 / 108.6 ранее в этом файле относятся к другой
сессии; сравнивайте показатели внутри одного окна измерений.

## 2026-11-07 — M0-T5 матрица типов GGUF (Vulkan, V100, sm_70)

Коммит: `1b19139` | драйвер 580.178.04 | Vulkan 1.4.312 | maxComputeSharedMemorySize 49152
Команда: `STRATA_TEST_BACKENDS=vulkan cargo test --release --test kernels vulkan_type_matrix -- --nocapture --exact --test-threads=1`

Тест создаёт по одному синтетическому конечному блоку для каждого `GgmlType` со смещениями полей масштаба,
которые читает каждый деквантизатор, загружает сырые байты (в обход `Backend::upload`, чтобы выполнялись
нативные ядра) и сравнивает деквантизацию, GEMV, GEMV-N, GEMV-Q (побитово равный GEMV-N на том же
`quant_xq`), MoE GEMV (первый эксперт, пропущенный слот `-1`, последний эксперт), плотный GEMM по 130
позициям и тайловый `gemm` с 3 тайлами против эталона на CPU по тем же байтам.
`strata check` и `Vk::max_shared_bytes` используют зафиксированный в репозитории учёт SPIR-V.

| Тип | Элементов в блоке | Путь загрузки (загрузчик) | dequant | gemv | gemvn | gemvq | moe_gemv | gemm_dense | gemm (тайловый) | макс. shared (B) | Итог | Примечания |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| F32 | 1 | нативный | pass | pass | pass | pass | pass | pass | pass | 27664 | pass | входы f16 GEMM усекаются (Volta `OpFConvert`); эталон совпадает |
| F16 | 1 | нативный F32 (`upload_type`) | unsupported | unsupported | unsupported | unsupported | unsupported | unsupported | unsupported | 49152 | unsupported | нет шейдерного пути F16; загрузчик отправляет как F32 |
| Q4_0 | 32 | нативный Q8_0 (`upload_type`) | pass | pass | pass | pass | pass | pass | pass | 40960 | pass | протестированы сырые нативные ядра; загрузчик отправляет Q8_0 |
| Q4_1 | 32 | нативный | pass | pass | pass | pass | pass | pass | pass | 40960 | pass | |
| Q5_0 | 32 | нативный Q8_0 (`upload_type`) | pass | pass | pass | pass | pass | pass | pass | 40960 | pass | протестированы сырые нативные ядра; загрузчик отправляет Q8_0 |
| Q5_1 | 32 | нативный | pass | pass | pass | pass | pass | pass | pass | 40960 | pass | |
| Q8_0 | 32 | нативный | pass | pass | pass | pass | pass | pass | pass | 40960 | pass | |
| Q2_K | 256 | нативный | pass | pass | pass | pass | pass | pass | pass | 49152 | pass | |
| Q3_K | 256 | нативный | pass | pass | pass | pass | pass | pass | pass | 49152 | pass | |
| Q4_K | 256 | нативный | pass | pass | pass | pass | pass | pass | pass | 40960 | pass | |
| Q5_K | 256 | нативный | pass | pass | pass | pass | pass | pass | pass | 40960 | pass | |
| Q6_K | 256 | нативный | pass | pass | pass | pass | pass | pass | pass | 49152 | pass | |
| IQ2_XXS | 256 | нативный | pass | pass | pass | pass | pass | pass | pass | 40960 | pass | |
| IQ2_XS | 256 | нативный | pass | pass | pass | pass | pass | pass | pass | 49152 | pass | входы f16 GEMM усекаются (Volta `OpFConvert`); эталон совпадает |
| IQ3_XXS | 256 | нативный | pass | pass | pass | pass | pass | pass | pass | 40960 | pass | |
| IQ1_S | 256 | нативный | pass | pass | pass | pass | pass | pass | pass | 40960 | pass | |
| IQ4_NL | 32 | нативный | pass | pass | pass | pass | pass | pass | pass | 49152 | pass | |
| IQ3_S | 256 | нативный | pass | pass | pass | pass | pass | pass | pass | 40960 | pass | |
| IQ2_S | 256 | нативный | pass | pass | pass | pass | pass | pass | pass | 49152 | pass | входы f16 GEMM усекаются (Volta `OpFConvert`); эталон совпадает |
| IQ4_XS | 256 | нативный | pass | pass | pass | pass | pass | pass | pass | 40960 | pass | |
| IQ1_M | 256 | нативный | pass | pass | pass | pass | pass | pass | pass | 49152 | pass | |
| BF16 | 1 | нативный | pass | pass | pass | pass | pass | pass | pass | 27664 | pass | входы f16 GEMM усекаются (Volta `OpFConvert`); эталон совпадает |
| Q2_0 | 64 | нативный | pass | pass | pass | pass | pass | pass | pass | 40960 | pass | |

Итог: 22/23 типов пройдены, 1 задокументированно не поддерживается (F16, нет шейдерного пути; загрузчик
отправляет его как F32), 0 ошибок. Наибольшая разделяемая память — 49152 B (`gemmi_dp`, на границе лимита
49152 B, принято) — табличный путь `COOP = 0` из `53f823e` всё ещё помещается. Новых Xid нет.

Примечание: на этом драйвере путь Vulkan f16 GEMM (`packFloat2x16`, SPIR-V `OpFConvert`)
усекает свои f16-входы к нулю, тогда как `__float2half` в CUDA округляет к ближайшему
чётному. Эталон GEMM использует преобразование, выполняемое конкретным бэкендом, поэтому матрица оценивает
именно работу ядра. Двум существовавшим ранее тестам Vulkan, которые предполагали округление к ближайшему
(`gemv_partial_superblocks_and_q2_0`, `gemm_matches_reference_for_every_type`, а также
`f16_weight_uploads_as_f32`), потребовался такой же эталон с учётом особенностей бэкенда; шейдеры и
численная логика не менялись. Остаточный риск: Vulkan f16 GEMM отличается от CUDA до ~6e-4
относительной ошибки на этих синтетических входах.

Attention: не зависит от типа (f32 после деквантизации). Покрыт тестами
`attn_prefill_matches_decode` и `strata generate` на обеих моделях.

### Проверки

```
strata check --model Qwen3.6-35B-A3B-UD-Q2_K_XL.gguf --backend vulkan
  60 (kernel, specialization) pairs checked, largest 49152 bytes (gemmi_dp) of 49152 allowed
  exit 0

strata check --model Qwen3.8-27B-UD-Q4_K_XL.gguf --backend vulkan
  66 (kernel, specialization) pairs checked, largest 49152 bytes (gemmi_dp) of 49152 allowed
  exit 0
```

### Сквозная проверка (End-to-end)

```
strata generate --model Qwen3.6-35B-A3B-UD-Q2_K_XL.gguf --gpu --backend vulkan \
  --prompt "The river town woke before dawn." -n 32
  prefill 94.48 tok/s | gen 125.86 tok/s, exit 0
  "The first light of day was just beginning to touch the eastern horizon when the first
   sounds of activity could be heard. The clatter of hooves on cobble"

strata generate --model Qwen3.8-27B-UD-Q4_K_XL.gguf --gpu --backend vulkan \
  --prompt "The river town woke before dawn." -n 32
  prefill 27.10 tok/s | gen 27.97 tok/s, exit 0
  "Not with birdsong or the creak of shutters, but with the low, insistent hum of the
   *Königstein*—the old"
```

### Бенчмарк (информационно, то же окно)

```
strata bench --pp 4096 --tg 128 --reps 1 --ctx 32896
  prefill 1402.2 tok/s | decode 116.3 tok/s
  adjacent M0-T4 window: prefill 1401-1404, decode 115.5-116.2 -> no regression
```

### Xid

`dmesg -T | grep -i Xid` до завершения окна в `Fri Nov 6 20:40:46 2026`
(принудительный прогон M0-T4 с превышением лимита); после всех прогонов M0-T5 хвост лога не изменился.
Новых Xid в окне нет.

## 2026-11-07 — M0-T7 базовый паритет Vulkan (V100, sm_70)

Коммит `d6c2beb` (v100) | драйвер 580.178.04 | Vulkan 1.4.312 | maxComputeSharedMemorySize 49152
Окно: продакшен (`llama.router.service`) остановлен координатором, V100 свободна (0 MiB занято);
других процессов на карте нет. Общая длительность окна 13 мин 43 с.

```
strata d6c2beb, --gpu --backend vulkan --llama-numerics --fixed-experts, tag vk-sm70
llama-server 0.9.0-dev build 12110 (cd959bae9), -ngl 99 -fa auto -c 4096, CUDA on the V100
20 prompts x 32 greedy tokens = 640 positions
strict vs llama.cpp token-by-token: 625/640 = 97.66%
either llama.cpp mode:              629/640 = 98.28%
llama.cpp self-agreement:           630/640 = 98.44%
verdict: FAIL (629/640, below 634/640 either-mode); documented deviation, see below
Xid: none in the window (dmesg tail unchanged since Fri Nov 6 20:40:46 2026)
```

Окружение и эталонная сборка:

- `llama-server` `/srv/llama.cpp/build/bin/llama-server`, `version: 0.9.0-dev (build 12110,
  commit cd959bae9)`, `/props` `build_info: b12110-cd959bae9`, на `127.0.0.1:8199`.
- Флаги: `-m Qwen3.6-35B-A3B-UD-Q2_K_XL.gguf --host 127.0.0.1 --port 8199 -ngl 99 -fa auto
  -c 4096 --seed 1234`; `n_ctx_slot = 4096`, `n_slots = 4`, `kv_unified = true`, модель на CUDA0,
  12185 MiB резидентно.
- `-fa auto` выбрал **disabled**: сервер вывел в лог
  `resolve_fused_ops: Flash Attention over K/V rows not supported, set to disabled`
  (проверка на 3060 запускалась с `-fa 1`; зафиксировано здесь, поскольку эталон отличается).
- Загрузка модели 4.4 с (страничный кэш тёплый), прогрев кэша эталона + один прогон-проверка 32 с, `tools/selfparity.py`
  300 с (640 запросов, 0 отказов), прогон под гейтом 145 с.

Результаты по промптам для `vk-sm70` (режим паритета):

| # | промпт | токены промпта | совп./n | first_miss | top2_gap_at_miss |
| --- | --- | --- | --- | --- | --- |
| 1 | Write a Rust function that returns the n-th Fibona | 26 | 32/32 | None | None |
| 2 | In Python, how do I read a CSV file and compute th | 33 | 32/32 | None | None |
| 3 | Explain what this C code does: int f(int *a, int n | 54 | 32/32 | None | None |
| 4 | Write a SQL query that returns the top 5 customers | 42 | 32/32 | None | None |
| 5 | Write a regular expression that matches an IPv4 ad | 27 | 32/32 | None | None |
| 6 | Fix the bug: def avg(xs): return sum(xs) / len(xs) | 36 | 32/32 | None | None |
| 7 | Give a bash one-liner that finds the 10 largest fi | 31 | 31/32 | 9 | 0.0329 |
| 8 | Why is the sky blue? Answer in three sentences. | 23 | 32/32 | None | None |
| 9 | Розкажи коротко про історію Києва. | 26 | 32/32 | None | None |
| 10 | Объясни, что такое квантовая запутанность, простым | 31 | 28/32 | 3 | 0.5055 |
| 11 | 请用简单的语言解释什么是机器学习。 | 19 | 30/32 | 23 | 0.0837 |
| 12 | A train leaves at 9:15 and travels 180 km at 72 km | 44 | 32/32 | None | None |
| 13 | Define the word 'entropy' as used in information t | 24 | 32/32 | None | None |
| 14 | Give me a simple recipe for pancakes. | 20 | 31/32 | 11 | 0.1449 |
| 15 | Summarize this design document in five bullet poin | 995 | 32/32 | None | None |
| 16 | What license terms apply here? Summarize: | 444 | 30/32 | 0 | 0.0319 |
| 17 | Find the error in this log: | 1367 | 30/32 | 8 | 0.1615 |
| 18 | Which of these cities is the largest by population | 281 | 31/32 | 30 | 0.1016 |
| 19 | List the keys whose value is false: | 553 | 30/32 | 0 | 0.3904 |
| 20 | Which row has the highest score? | 541 | 32/32 | None | None |

Второй блок — тот же сервер, то же окно:

```
tag vk-sm70-r2 (repeat of parity mode): strict 625/640 = 97.66% | either 629/640 = 98.28%
tag vk-sm70-default (--gpu --backend vulkan only): strict 626/640 = 97.81% | either 630/640 = 98.44%
```

Повторный прогон попозиционно идентичен первому (625/629), поэтому отставание от порога не связано со случайным
шумом от размещения экспертов (`--fixed-experts`) или планирования.

Примечание об отклонении (ниже порога 99% either-mode; требование задачи #6: «если ниже порога, не
писать вердикт PASS»):

- 629/640 (98.28%) на 5 позиций ниже гейта 634/640; на RTX 3060 прогоны в режиме паритета набирали
  635–637/640 either-mode (99.32%), то есть это на 6–8 позиций и ~1 процентный пункт ниже того диапазона.
  Путь по умолчанию здесь *лучше* (630/640) — противоположно ситуации на 3060 (98.85% по умолчанию против
  99.32% в режиме паритета).
- Порог для 3060 измерялся против **CPU**-сборки llama.cpp; в этом прогоне использовалась **CUDA**-сборка
  с отключённым самой сборкой flash attention (в задаче #34 уже наблюдалось 97.34% strict против
  CUDA-эталона). Здесь два собственных режима llama.cpp согласуются лишь на 630/640 (98.44%), поэтому гейт
  either-mode 634/640 строже собственной согласованности llama.cpp на этой видеокарте.
- Движок не изменялся: правки шейдеров, SPIR-V или численной логики не входят в M0-T7. Диагностика
  11 оставшихся позиций (10 из них сосредоточены в промптах 10, 16, 17, 19; промпт 10 промахивается при
  разрыве top-2 0.5055, то есть это не near-tie) — отдельная последующая задача.
- Новых Xid нет, потери устройства нет, сбоев `strata score` нет; пиковая VRAM сервера + score составила
  ~29 GB из 32 GB, ни один процесс не был вытеснен.

## 2026-11-07 — Qwen3.6-35B-A3B-UD-Q2_K_XL.gguf, CUDA sm_70 (запуск M1-T7)

Первый запуск бэкенда CUDA на этой карте (задача #20, ветка `task/20-cuda-sm70-bringup`).
Цифры этапа запуска (bring-up), **не** протокол бенчмарка M2: одно повторение, одно окно, без настройки,
`llama.router.service` остановлен. Модель, машина и драйвер те же; NVRTC 12.9.

```
cuda device 0: Tesla V100-SXM2-32GB, sm_70 (Volta fallback)
cuda shared memory: opt-in 98304 B per block, attn_decode_gqa*: 2112 B static, dynamic max 73728 B
cuda shared memory: opt-in 98304 B per block, attn_prefill_*: 0 B static, dynamic max 67584 B
cuda shared memory: opt-in 98304 B per block, gemvn_*: 0 B static, dynamic max 98304 B
plan: weights+state+scratch 1984 MB (KV 80 MB for 4096 tokens, prefill 512 MB),
      expert slots 10040 MB, resident experts 10240/10240
pp    512: prefill 836.5 (836.5-836.5) tok/s | tg 32: decode 116.2 (116.2-116.2) tok/s
expert hit rate 100.0% (0 misses), cache swaps 0
```

`generate --prompt "The capital of France is"`: `-n 8` генерация 122.78 tok/s, `-n 32`
промпт 5 ток 84.03 tok/s | генерация 32 ток 124.27 tok/s. Вывод связный ("…Paris is the capital and
most populous city of France…"). Базовый уровень Vulkan от 2026-11-06 на той же модели был
`pp 512` 635.6 tok/s (установившийся ~775) и `tg 128` 109.8 tok/s; приведённые выше цифры CUDA
выше, но получены по более короткому протоколу, поэтому являются лишь ориентировочными.

Измеренные здесь характеристики устройства (они отвечают на открытый вопрос M1-T7): драйвер сообщает
лимит opt-in динамической разделяемой памяти **98304 B (96 KiB) без резерва**, `attn_decode_gqa_*` использует
**1920–2112 B статической разделяемой памяти** (1920 в режиме `--llama-numerics`), `attn_prefill_*` и
`gemvn_*` используют 0 B. Таким образом, `optin - static` составляет 96192 B для `attn_decode_gqa_*` — ниже
98304 B, которые сборка sm_70 раньше запрашивала для каждой из этих функций.

Фактически выполненные ядра (`nsys profile --trace=cuda --cuda-graph-trace=node`):

- `generate -n 8`: `gemv_q4_k`, `gemv_q5_k`, `gemv_q6_k`, `gemv_q8_0`, `gemv_f32`,
  `moe_gemv_iq2_xs`, `moe_gemv_iq3_xxs`, `moe_gemv_iq4_xs`, `moe_route`, `moe_combine`,
  `rms_norm`, `rms_norm_rope`, `swiglu_q`, `deltanet_seq`, `conv_silu`, `norm_gate`,
  `rope_freq`, `attn_decode_256`, `attn_merge`, `argmax_part`, `argmax_rows`.
- `bench --pp 512 --tg 32` добавляет набор префилла: `attn_prefill_256` (10 запусков, 2.04 с всего,
  то есть запуск с 67584 B динамической разделяемой памяти), `gemm_q5_k`, `gemm_q6_k`, `gemm_q8_0`,
  `gemm_iq2_xs`, `gemm_iq3_xxs`, `gemm_iq4_xs`, `gemms_q5_k`, `gemms_q6_k`, `gemms_iq2_xs`,
  `gemms_iq3_xxs`, `gemms_iq4_xs`, `gemms_f32`, плюс `l2_norm`, `rope_neox`, `conv_seq`,
  `conv_state`, `router_topk`, `ssm_gates`, `moe_combine_seq`, `kv_store`.
- Отсутствуют `gemmi_*`/`gemmis_*` и `quant_q8`: как и задумано, в сборке sm_70 нет int8 префилл-GEMM
  (`Backend::mmq` там равен false, и `gemm_raw` идёт по пути f16 `gemm_*`).
- `gemvn_*` **не** запускался ни одной из команд (lm head работал через `gemv_q4_k`, один вход),
  поэтому его opt-in 98304 B был выставлен, но само ядро пока не задействовано.

### Набор тестов (то же окно)

`STRATA_MODEL=$M cargo test --release --no-fail-fast`: 121 пройден, 2 провалены, 5 проигнорированы,
`grep -c "SKIP: cuda"` = 0 (бэкенд CUDA открывается во всех бинарниках тестов GPU). Провалы:

- `backend::spirv_is_fresh` — известное предсуществующее расхождение Vulkan/инструментария (40 из 47 зафиксированных
  `.spv` побайтово отличаются при сборке с shaderc 2025.2-1); задачей не затрагивалось.
- `gpu_model::prefill_matches_reference` — падает **только на Vulkan**: на шаге после префилла в 73 токена
  argmax на Vulkan даёт 15019, тогда как CPU и CUDA дают 4938 (`max |dlogit|` 1.4263 при префилле
  против 1.4200 при декоде). Воспроизводится идентично на базовом коммите `f295a6c` с
  `STRATA_TEST_BACKENDS=vulkan`, то есть предшествует M1-T7 и находится вне его области (численная точность Vulkan).

Межбэкендные показатели GEMM, теперь записываемые в `kernels::gemm_matches_reference_for_every_type`
(каждый бэкенд укладывается в свой собственный порог 1e-4 относительно эталона; межбэкендное число сохраняется как данные):

- sm_70 CUDA f16 против Vulkan int8, тот же тензор, разная математика GEMM: 3.17e-3 - 4.08e-3 относительная
  (квантование X в int8, а не порядок суммирования).
- путь f16 с разными преобразованиями входа (в CUDA `__float2half` округляет, на этом драйвере
  `OpFConvert` усекает): 5.41e-4 (IQ2_XS), 4.79e-5 (F32).
- CUDA против эталонов пути CUDA: 2.6e-7 - 8.2e-7 относительная ошибка на бэкенд.

Новых строк `Xid`/`NVRM` в `dmesg` ни до, ни после прогонов нет; на GPU осталось 0 MiB.

## 2026-11-07 — M1-T8 базовый паритет CUDA (V100, sm_70)

Коммит `ae95739` (v100, ветка `task/22-cuda-parity`, задача #22) | драйвер 580.178.04 |
CUDA toolkit 12.9.2 (nvcc 12.9.86) | NVRTC 12.9.86
Окно: продакшен (`llama.router.service`) остановлен координатором, V100 свободна (0 MiB,
0 %); других процессов на карте нет. Прогон паритета 124 с, вся последовательность (проверка целостности,
20 запусков `strata score`, артефакт) 2 мин 04 с астрономического времени.

```
strata ae95739, --gpu --backend cuda --llama-numerics --fixed-experts, tag cuda-sm70
reference: target/parity-ref.json (sha256 0c30267c…, llama.cpp 0.9.0-dev build 12110
           cd959bae9, FA disabled by the build) reused as-is; llama-server not started
           (0 cache misses, 0 "ref <n> prompt tokens" lines)
20 prompts x 32 greedy tokens = 640 positions
strict vs llama.cpp token-by-token: 630/640 = 98.44%
either llama.cpp mode:              636/640 = 99.38%
llama.cpp self-agreement:           630/640 = 98.44%
verdict: PASS (636/640, above the 634/640 either-mode bar)
Xid: none in the window (42 lines before and after, last Fri Nov 6 20:40:46 2026)
```

Проверка целостности эталона перед прогоном: `sha256sum` совпал с обоими значениями из M0-T7
(`0c30267cb673…` / `ba5e28ac2368…`), 20 × 32 строки, `prompt_tokens` равны
`docs/parity/vk-sm70.json` ([26,33,54,42,27,36,31,23,26,31,19,44,24,20,995,444,1367,281,
553,541]), самосогласованность llama.cpp 630/640. `tools/parity.py` не вывел ни одной строки о промахе кэша,
так что движок был единственным процессом, работавшим с моделью. Первый `strata score` оплатил
холодную компиляцию NVRTC/cubin (sm_70, ~10 с); остальные 19 переиспользуют кэш.

Результаты по промптам для `cuda-sm70` (режим паритета, тот же эталон, что и для `vk-sm70`):

| # | промпт | токены промпта | совп./n | first_miss | top2_gap_at_miss |
| --- | --- | --- | --- | --- | --- |
| 1 | Write a Rust function that returns the n-th Fibona | 26 | 32/32 | None | None |
| 2 | In Python, how do I read a CSV file and compute th | 33 | 32/32 | None | None |
| 3 | Explain what this C code does: int f(int *a, int n | 54 | 32/32 | None | None |
| 4 | Write a SQL query that returns the top 5 customers | 42 | 32/32 | None | None |
| 5 | Write a regular expression that matches an IPv4 ad | 27 | 32/32 | None | None |
| 6 | Fix the bug: def avg(xs): return sum(xs) / len(xs) | 36 | 32/32 | None | None |
| 7 | Give a bash one-liner that finds the 10 largest fi | 31 | 31/32 | 9 | 0.0329 |
| 8 | Why is the sky blue? Answer in three sentences. | 23 | 32/32 | None | None |
| 9 | Розкажи коротко про історію Києва. | 26 | 32/32 | None | None |
| 10 | Объясни, что такое квантовая запутанность, простым | 31 | 28/32 | 3 | 0.5055 |
| 11 | 请用简单的语言解释什么是机器学习。 | 19 | 30/32 | 23 | 0.0837 |
| 12 | A train leaves at 9:15 and travels 180 km at 72 km | 44 | 31/32 | 5 | 0.0564 |
| 13 | Define the word 'entropy' as used in information t | 24 | 32/32 | None | None |
| 14 | Give me a simple recipe for pancakes. | 20 | 31/32 | 11 | 0.1449 |
| 15 | Summarize this design document in five bullet poin | 995 | 32/32 | None | None |
| 16 | What license terms apply here? Summarize: | 444 | 32/32 | None | None |
| 17 | Find the error in this log: | 1367 | 31/32 | 13 | 0.2825 |
| 18 | Which of these cities is the largest by population | 281 | 32/32 | None | None |
| 19 | List the keys whose value is false: | 553 | 32/32 | None | None |
| 20 | Which row has the highest score? | 541 | 32/32 | None | None |

10 строгих (strict) промахов приходятся на 6 промптов (7, 10, 11, 12, 14, 17); шесть из них (промпт 10
позиции 3 и 12, промпт 11 позиция 23, промпт 12 позиция 5, промпт 14 позиция 11,
промпт 17 позиция 13) — это та же позиция, которую выдаёт второй режим llama.cpp (контекст как один батч,
`target/llama-batch-argmax.json`), что и доводит счётчик either-mode
до 636/640. Промпт 10 (4 промаха, разрыв top-2 на первом 0.5055) не является near-tie.

Сравнение с прогоном Vulkan в M0-T7 (тот же эталон, те же флаги; `d6c2beb`, strict
625/640 = 97.66 %, either 629/640 = 98.28 %):

- CUDA strict составляет 630/640, то есть в точности совпадает с собственной самосогласованностью llama.cpp (630/640), на 5
  позиций лучше Vulkan; по either-mode — +7 (636 против 629).
- Расхождение на уровне токенов между CUDA и Vulkan: 9/640 позиций на 5 промптах.
  - промпт 12 (поз. 5): CUDA выбирает второй режим llama.cpp, Vulkan — эталон.
  - промпт 16 (поз. 0, 23), промпт 18 (поз. 30), промпт 19 (поз. 0, 3): CUDA совпадает с
    эталоном, Vulkan — нет.
  - промпт 17 (поз. 8, 13, 16): CUDA совпадает с эталоном на 8 и 16, Vulkan — на 13;
    оба промахиваются на одной позиции этого 32-токенного продолжения.
  - Промпты 7, 10, 11, 14 попозиционно идентичны на обоих бэкендах, так что отклонение Vulkan,
    диагностированное в M3-T5, не наследуется в CUDA на этом наборе промптов.
- Это первый численный замер пути CUDA `--llama-numerics`
  (`attn_prefill_llama` / `attn_decode_llama` на sm_70); он завершился без ошибок NVRTC,
  без сбоев запуска, без NaN и без сбоев `strata score` (20/20 запусков,
  exit 0).

Новых строк `Xid`/`NVRM` в `dmesg` нет (`grep -ic Xid` = 42 до и после окна, хвост
по-прежнему заканчивается на `Fri Nov 6 20:40:46 2026`). Потери устройства нет, падений движка нет; на GPU
осталось 0 MiB. Артефакт: `docs/parity/cuda-sm70.json` (`gate: pass`; сгенерированный
`target/parity-result-cuda-sm70.json` в репозиторий не закоммичен).

## 2026-11-07 — Масштабирование по контексту, CUDA, KV q8 (V100, sm_70)

Модель: `Qwen3.8-27B-UD-Q4_K_XL.gguf`. Сборка: `v100` на `b055eff` (M1 завершён;
CUDA использует запасной путь FMA для sm_70, без тензорных ядер до M2).

```
strata bench --gpu --backend cuda --kv q8 --ctx 262272 \
  --pp 32768,65536,131072,262144 --tg 128 --reps 1

plan: weights+state+scratch 25280 MB (KV 8708 MB for 262272 tokens, prefill 706 MB)
pp  32768: prefill 104.3 tok/s | tg 128: decode 25.0 tok/s
pp  65536: prefill  79.5 tok/s | tg 128: decode 22.0 tok/s
```

128k и 256k не были завершены: прогон был остановлен по лимиту производственного
окна. Оценка на этой сборке: 128k ~30–40 мин, 256k ~80–100 мин на
префилл. KV q8 при 256k занимает 8708 MB; план помещается в 32 GB.

### Продолжение: 128k измерено, 256k не завершено

```
strata bench --gpu --backend cuda --kv q8 --ctx 262272 \
  --pp 131072,262144 --tg 128 --reps 1

pp 131072: prefill 53.9 tok/s | tg 128: decode 17.8 tok/s
```

256k не завершился: префилл всё ещё выполнялся, когда производственное
окно закрылось и прогон был остановлен. При такой скорости ему требуется около 100–120
минут префилла на этой сборке (запасной путь FMA для sm_70).

## 2026-11-08 — Тензорные ядра Volta в GEMM префилла (M2-T1, V100, sm_70)

Модель: `Qwen3.6-35B-A3B-UD-Q2_K_XL.gguf`. Сборка: `task/24-cuda-tensor-core-gemm`
(PR #25) на базе `v100` в коммите `58fc084`. f16 префилл-GEMM (`gemm_q`,
`gemm_*`/`gemms_*`) теперь использует `mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32`
на sm_70; путь `m16n8k16` для sm_80+ не изменён, а `STRATA_GEMM_FMA=1`
выбирает старый запасной путь на CUDA-ядрах.

### Отображение фрагментов (Fragment mapping)

Отображение на нить соответствует PTX ISA 8.5 §9.7.16.5.1 (четыре вычисления
выбираются по `g = lane >> 2 & 3`): строка A `t + 4*(g >= 4)` (построчно, k 0..3),
столбец B `t + 4*(g >= 4)` (постолбцово, k 0..3) и регистр D
`i = 4*p4 + 2*p2 + e` в строке `(t & 1) + 2*p2 + 4*(g >= 4)`, столбце
`(t & 2) + 4*p4 + e`, где `t = lane & 3`. `SM == false` отображает четыре
вычисления на четыре тайла n8 (`m8 = j`, `n8 = c = g & 3`, 16 операций на
шаг k глубиной 16); `SM == true` отображает их на четыре квадранта 8x8 тайла варпа
16x16 (`m8 = c >> 1`, `n8 = c & 1`, 4 операции). Автономный ассемблер, скомпилированный
NVRTC 12.9 для sm_70, транслируется в `HMMA.884.F32.F32.STEP0..3` (`cuobjdump -sass`),
а препроцессированный исходный код для sm_80+ побайтово идентичен `v100` (1861 строка).

### Корректность (без устройства + V100)

```sh
STRATA_MODEL=$M STRATA_TEST_BACKENDS=cuda cargo test --release --test kernels \
  gemm_matches_reference_for_every_type -- --nocapture --test-threads=1

cuda device 0: Tesla V100-SXM2-32GB, sm_70 (Volta, m8n8k4)
Q5_K     blk.0.attn_gate.weight: gemm rel err 9.58e-7
IQ3_XXS  blk.0.ffn_down_exps.weight: gemm rel err 6.31e-7
Q6_K     blk.0.ffn_down_shexp.weight: gemm rel err 6.47e-7
IQ2_XS   blk.0.ffn_gate_exps.weight: gemm rel err 8.95e-7
F32      blk.0.ffn_gate_inp.weight: gemm rel err 4.87e-7
IQ4_XS   blk.1.ffn_down_exps.weight: gemm rel err 6.42e-7
Q8_0     blk.1.ffn_down_shexp.weight: gemm rel err 6.01e-7
Q4_K     output.weight: gemm rel err 9.13e-7
ok
```

Все относительные ошибки `<= 1e-6` при пороге проверки 1e-4; покрыты как `gemm_*`,
так и `gemms_*` (включая неполные тайлы). `strata generate
--prompt "The capital of France is" -n 32` выдал связный текст (" Paris. ...
That is correct.") без NaN. На стороне CPU `cargo test --release --lib cuda::`
компилирует sm_70 с `GEMM_TC=1`, sm_70 с `GEMM_TC=0` и sm_80 с помощью NVRTC
12.9 (14/14 тестов зелёные).

### Бенчмарки (то же окно, медиана по 3 повторениям)

```sh
M=/mnt/models/unsloth/Qwen3.6-35B-A3B-GGUF/Qwen3.6-35B-A3B-UD-Q2_K_XL.gguf
target/release/strata bench --model "$M" --gpu --backend cuda \
  --pp 512,4096 --tg 128 --reps 3 --ctx 32896            # GEMM_TC = 1
STRATA_GEMM_FMA=1 target/release/strata bench ...        # FMA fallback
```

| прогон | pp 512 (tok/s) | pp 4096 (tok/s) | tg 128 @512 (tok/s) | tg 128 @4096 (tok/s) |
| --- | ---: | ---: | ---: | ---: |
| `GEMM_TC = 1` (m8n8k4) | 1880.4 (1767.1-1948.2) | 1976.0 (1974.1-1977.6) | 123.0 (121.8-123.7) | 119.6 (118.6-120.1) |
| `STRATA_GEMM_FMA=1` | 840.9 (839.5-842.2) | 1036.1 (1034.9-1037.3) | 123.3 (122.3-123.9) | 119.3 (119.0-119.6) |
| разница | **+123.6 %** | **+90.7 %** | -0.2 % | +0.3 % |

Префилл быстрее в 2.24x на 512 и в 1.91x на 4096; декод не изменился в пределах
шума (99.8 % и 100.3 % от прогона FMA, как и ожидалось: декод не использует
`gemm_q`). Абсолютное значение на 512 также в 2.25x выше результата M1-T7 в 836.5 tok/s
(`docs/V100-results.md`, M1-T7; та же модель, тот же протокол), потому что тот результат
был снят на запасном пути FMA.

Новых строк `Xid`/`NVRM` в `dmesg` нет (`grep -ic Xid` = 42 до и после
окна), потери устройства нет, падений движка нет; на GPU осталось 0 MiB, и
`llama.router.service` был перезапущен координатором после окна.

## 2026-11-08 — Тензорные ядра Volta в attention префилла (M2-T2, V100, sm_70)

Модель: `Qwen3.6-35B-A3B-UD-Q2_K_XL.gguf`. Сборка: `task/26-cuda-attn-tc`
(PR #27) на базе `v100` в коммите `1aaf6af`. `attn_prefill_t` теперь вычисляет оба своих
произведения (QKᵀ и PV) с помощью `mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32`
на sm_70 под тем же переключателем `GEMM_TC`, что и префилл-GEMM в M2-T1; путь
`m16n8k16` сохранён для sm_80+, а `STRATA_GEMM_FMA=1` выбирает запасной путь на
CUDA-ядрах для обоих.

### Отображение фрагментов (Fragment mapping)

Константы как в `gemm_q` (`l = lane`, `t = l & 3`, `g = l >> 2`, `c = g & 3`,
`hi = g >> 2`). QKᵀ: A = строки Q `8*j + t + 4*hi` 16-строчного тайла варпа, B = строка K
`8*(4*ng + c) + t + 4*hi`, восемь `mma884` на шаг k глубиной 16 (2 `j` x 4
`ks4`), аккумуляторы `s2[ng][j][4*p4 + 2*p2 + e]` =
`S[8*j + (t & 1) + 2*p2 + 4*hi][8*(4*ng + c) + (t & 2) + 4*p4 + e]`. Softmax в
этой раскладке: строки `qp2[j][p2]`, ключи `k0 + 8*(4*ng + c) + (t & 2) + 4*p4 + e`,
максимум/сумма по строке через восемь нитей строки с помощью `__shfl_xor_sync(.., 2/4/8)`
(`xor 2` меняет местами `t & 2`, `xor 4`/`8` меняют местами `c`), `mT`/`lT` по четыре элемента каждый,
`lT` редуцируется один раз после последнего тайла. P помещается для каждого варпа в
полутайл `FA_BQ x (FA_BK + 8)`, добавленный после `vs` в `fa_sm` (5120 B,
`__syncwarp()` перед чтениями); PV читает A двумя `ld_s32` из него, а B из
транспонированного тайла V четырьмя `ld.shared.u16` (`vs + (4*kg + {0..3})*PQ + ...`),
64 `mma884` на тайл при HD = 128, аккумуляторы
`o2[j][grp][4*p4 + 2*p2 + e]`, а цикл сохранения повторяет sm_70-вариант из `gemm_q`.
SASS (`cuobjdump -sass`, NVRTC 12.9 sm_70 cubin): `attn_prefill_128` содержит 128
`HMMA.884.F32.F32` (64 QKᵀ + 64 PV, столько же FLOP, сколько 32 `m16n8k16`),
`REG:159 LOCAL:0` (сборка FMA: `REG:248`). Препроцессированный исходный код для sm_80+
побайтово идентичен `v100` (1861 строка), а вариант sm_70 `GEMM_TC=0` идентичен
по исходному коду (1763 строки); `kernels.cu` изменился на +187 и -0 строк.

### Корректность (то же окно)

```sh
M=/mnt/models/unsloth/Qwen3.6-35B-A3B-GGUF/Qwen3.6-35B-A3B-UD-Q2_K_XL.gguf
STRATA_MODEL=$M STRATA_TEST_BACKENDS=cuda cargo test --release --test kernels \
  attn_prefill_matches_decode -- --nocapture --test-threads=1
STRATA_GEMM_FMA=1 STRATA_MODEL=$M ... (same test)
STRATA_MODEL=$M cargo test --release --test kv_q8 -- --test-threads=1
```

Относительная ошибка `attn_prefill_{hd}` относительно декода, порог `<= 5e-4`:

| случай | `GEMM_TC = 1` | `STRATA_GEMM_FMA=1` |
| --- | ---: | ---: |
| hd 64, nh 4/nkv 2 | 6.42e-5 | 6.44e-5 |
| hd 128, nh 4/nkv 2 | 7.26e-5 | 7.39e-5 |
| hd 256, nh 4/nkv 2 | 6.37e-5 | 6.40e-5 |
| hd 256, nh 16/nkv 2 | 6.11e-5 | 6.11e-5 |
| hd 128, nh 8/nkv 8 | 6.13e-5 | 6.17e-5 |
| hd 128, nh 32/nkv 8 | 6.24e-5 | 6.26e-5 |
| hd 128, nh 32/nkv 8, pos 2100 | 2.98e-5 | 2.83e-5 |
| hd 256, nh 16/nkv 2, pos 1000 | 3.51e-5 | 3.36e-5 |
| hd 256, nh 24/nkv 2, pos 0 | 6.14e-5 | 6.18e-5 |

Сам эталон декода даёт `8.7e-8 … 1.4e-7` относительно CPU. Две
реализации согласуются с декодом в третьей значащей цифре метрики ошибки,
то есть разница между ними намного меньше ошибки округления f16.
`kv_q8`: `q8 prefill vs decode` 6.16e-5 / 7.67e-5 / 6.16e-5 / 5.98e-5
(hd 64 / 128 / 256 / nh 8,nkv 8), `q8 vs f16 decode` 1.55e-3 … 2.06e-3
(квантование кэша, без изменений). Путь маски QSA
(`qwen4exp_qsa_gpu_matches_cpu`) **не запускался**: GGUF модели qwen4exp на этом
хосте отсутствует.

### Бенчмарки (медиана по 3 повторениям, `--pp 512,4096,32768 --tg 128 --ctx 32896`)

| прогон | pp 512 | pp 4096 | pp 32768 | tg 128 @512 | @4096 | @32768 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `GEMM_TC = 1` (m8n8k4) | 2045.3 | 2795.3 | 2263.7 | 123.1 | 119.1 | 105.5 |
| `STRATA_GEMM_FMA=1` | 833.6 | 1030.7 | 489.2 | 121.9 | 118.4 | 105.3 |
| разница | **+145.3 %** | **+171.2 %** | **+362.7 %** | +1.0 % | +0.6 % | +0.2 % |

Относительно M2-T1 (та же модель и протокол, блок `docs/V100-results.md` выше):
префилл @512 1880.4 → **2045.3** (+8.8 %), @4096 1976.0 → **2795.3** (+41.5 %),
таким образом, целевой показатель выхода из M2 в 2000 tok/s на 4096 выполнен с переходом attention на
тензорные ядра. Декод не изменился в пределах шума (декод не использует
`attn_prefill_t`). Диапазоны повторений: 2034.8-2062.3 / 2786.7-2803.5 / 2263.1-2264.2.

`strata generate --prompt "The capital of France is" -n 32` (сборка TC) выдал
"That is correct. Paris is the capital and most populous city of France. …"
на скорости 123.38 tok/s, без NaN.

### Время ядра (`nsys profile --trace=cuda`, pp 4096, 10 чанков префилла)

```sh
nsys profile --trace=cuda -o nsys_tc target/release/strata bench --model "$M" \
  --gpu --backend cuda --pp 4096 --tg 1 --reps 1 --ctx 4200
nsys stats --report cuda_gpu_kern_sum nsys_tc.nsys-rep
```

| ядро | `GEMM_TC = 1` | `STRATA_GEMM_FMA=1` | разница |
| --- | ---: | ---: | ---: |
| собственное время `attn_prefill_256` на запуск | 6.124 ms | 70.760 ms | **-91.3 %** |
| доля `attn_prefill_256` во времени ядер | 4.5 % | 18.3 % | |
| суммарное время ядер (10 чанков) | 1.371 s | 3.869 s | -64.6 % |

Требование по отдельному ядру (снижение собственного времени на запуск не менее чем на 20 %) выполнено с
большим запасом. Сквозной выигрыш префилла (+171 % против сборки FMA) также
включает выигрыш `gemm_q` из M2-T1, так как эта сборка содержит оба изменения.

Новых строк `Xid`/`NVRM` в `dmesg` нет (`grep -ic Xid` = 42 до и после обоих
окон), потери устройства нет, NaN ни в одном из 3 повторений нет; на GPU осталось
0 MiB, а `llama.router.service` оставлен остановленным для перезапуска координатором.

## 2026-11-08 — Carveout разделяемой памяти и размеры тайлов (M2-T3, V100, sm_70)

Окно: `llama.router.service` остановлен, очередь очищена координатором,
V100 свободна, `dmesg | grep -ic Xid` = **42 до и после**. Бюджет времени 50 мин.
Сборка: `59bf0d4` + инфраструктура M2-T3 (тайлы под управлением Rust, `attn_prefill_smem`,
решение `carveout()`). Протокол не изменён по сравнению с M2-T1/T2:
`--pp 512,4096 --tg 128 --reps 3 --ctx 32896`, медиана по 3 повторениям.

### Исходное потребление ресурсов (`cuobjdump -res-usage`, cubin sm_70)

| ядро | REG | стат. smem | потоки | блоки/SM по REG | по smem | варпы/SM |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `gemm_q2_k` | 157 | 27648 | 256 | 1 | 1 при выбранной конфигурации 32 KiB | 8 (12.5 %) |
| `gemms_q2_k` | 64 | 13824 | 256 | 4 | 4 при 64 KiB | 32 (50 %) |
| `attn_prefill_64` | 123 | 0 (+23552 дин.) | 128 | 4 | 4 | 16 |
| `attn_prefill_128` | 159 | 0 (+39936 дин.) | 128 | 3 | 2 только при carveout 96 KiB | 8 |
| `attn_prefill_256` | 244 | 0 (+72704 дин.) | 128 | 2 | 1 (142 KiB для двух) | 4 (6.25 %) |
| `attn_decode_gqa_128` | 113 | 2112 (+36864 дин.) | 256 | 2 | 2 | 16 |
| `attn_decode_gqa_256` | 164 | 2112 (+73728 дин.) | 256 | 1 | 1 | 8 |

Это подтверждает таблицу из задачи: `gemm_*` ограничен регистрами на уровне одного блока/SM,
`attn_prefill_256` ограничен разделяемой памятью на уровне одного блока.

`ncu` LaunchStats/Occupancy (`--pp 4096 --tg 1 --launch-count 6`) захватил
первые шесть запусков `gemm_*` до исчерпания лимита; ядра attention
повторно не профилировались (ограничение по времени). Важный результат замера: при
поведении по умолчанию (без атрибута carveout) драйвер уже выбирает **минимальную**
конфигурацию для `gemm_q5_k` (`Shared Memory Configuration Size` 32768 B для
27648 B статической), поэтому высвобождать память под L1 там было негде:

| ядро | REG | конфиг shared | статическая | динамическая | предел блоков (regs/smem) | теоретич. occupancy |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `gemm_q5_k` | 157 | 32768 | 27648 | 0 | 1 / 1 | 12.50 % |
| `gemm_q6_k` | 128 | 65536 | 27648 | 0 | 2 / 2 | 25 % |
| `gemms_f32` | 58 | 65536 | 13824 | 0 | 4 / 4 | 50 % |

### Кандидаты (медиана по 3 повторениям)

Все кандидаты переключаются переменными окружения без пересборки: `STRATA_SMEM_CARVEOUT=off|policy|min`,
`STRATA_GEMM_MIN_BLOCKS`, `STRATA_GEMM_BK`. C0 — `off`, то есть прежнее
поведение; строка запуска выглядит так:
`cuda shared memory: opt-in 98304 B per block, attn_prefill_*: 0 B static, dynamic max 72704 B, carveout default`.

| прогон | изменения | pp 512 | pp 4096 | tg @512 | tg @4096 | против C0 512 / 4096 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| C0 | нет (carveout off) | 2050.8 | 2779.1 | 123.0 | 119.0 | — |
| C1 policy | carveout 82 % (`attn_prefill_*`), 78 % (`attn_decode_gqa_256`) | 2027.2 | 2781.4 | 122.9 | 119.1 | −1.15 % / +0.08 % |
| C1 min | policy + минимальный carveout для gemm (29 %) | 1476.7 | 2466.6 | 123.0 | 119.3 | **−28.0 % / −11.3 %** |
| C2 | `__launch_bounds__(·, 2)` (REG 157→128) | 2012.5 | 2989.4 | 122.5 | 118.6 | −1.87 % / **+7.57 %** |
| C3 | `GEMM_BK = 32` (REG 157→80, smem 15360) | 1940.8 | 2884.6 | 122.8 | 119.2 | −5.36 % / +3.80 % |
| C2+C3 | оба | 1952.9 | 2862.5 | 123.1 | 119.4 | −4.77 % / +3.00 % |
| итог (сборка по умолчанию) | тот же cubin, что и C0 | 2029.2 | 2758.8 | 122.9 | 118.7 | −1.05 % / −0.73 % |

Диапазоны повторений: C0 2044.9-2054.0 / 2776.3-2781.7; C2 2001.2-2023.4 /
2981.9-2999.9; C3 1931.4-1946.1 / 2871.3-2894.8. Итоговая строка — повторный прогон
побайтово идентичного cubin от C0 после тестов корректности (2029.2/2758.8,
2029.2/2765.1 и 2016.2/2765.1); разброс в 0.5–1 % — дрейф от прогона к прогону, а не
изменение кода.

### Решение

**Ни один кандидат не принят.** Правило принятия: pp 4096 **≥ +2 %** *и*
pp 512 **≥ −1 %**:

- **C1 отклонён** — +0.08 % на 4096, −1.15 % на 512, декод без изменений. Замер
  `ncu` показывает, что драйвер уже выбирает минимально подходящую
  конфигурацию для `gemm_*`, так что явный запрос мог лишь добавить подсказку.
  Режим `min` оказался прямо вреден (−28 % на 512): снижение carveout ниже
  выбора драйвера напрямую отнимает L1.
- **C2 отклонён** — единственный кандидат с реальным выигрышем на префилле (+7.6 % на
  4096), но −1.87 % на 512. `cuobjdump`: `REG:128 STACK:16 LOCAL:0`, то есть флага
  вытеснения в локальную память нет, но есть стековый фрейм в 16 байт из-за ограничения регистров
  157→128; у `gemms_*` число регистров растёт 64→101 REG. Правило строгое, поэтому это зафиксировано
  для последующего разбора (почему проседает путь малых батчей?).
- **C3 отклонён** — +3.8 % на 4096, −5.4 % на 512. `REG:80 SHARED:15360
  LOCAL:0` для `gemm_q2_k`; у `gemms_*` 48 REG. `GEMM_BK=32` вдвое уменьшает шаг по K
  и вдвое увеличивает число шагов.
- **C2+C3 отклонён** — +3.0 % на 4096, −4.8 % на 512.
- **C4 отброшен** — `GEMM_BM=64` меняет шаг списка тайлов, общий с
  Vulkan (`backend.rs`, `gpu_model/prefill.rs`); вне области задачи.

Таким образом, поставляемая конфигурация по умолчанию сохраняет прежние константы (`GEMM_BM 128`,
`GEMM_BK 64`, `FA_BQ 64`, `FA_BK 32`, без подсказки минимального числа блоков), а
`STRATA_SMEM_CARVEOUT` по умолчанию равен `off`. R1/R2 остаются в силе: значения принадлежат
Rust, подставляются как `#define` со `static_assert`, а
`attn_prefill_smem` является единственным источником раскладки attention.

### Корректность и безопасность

```sh
M=/mnt/models/unsloth/Qwen3.6-35B-A3B-GGUF/Qwen3.6-35B-A3B-UD-Q2_K_XL.gguf
STRATA_MODEL=$M STRATA_TEST_BACKENDS=cuda cargo test --release --test kernels matches \
  -- --nocapture --test-threads=1        # tensor-core path: 10 passed
STRATA_GEMM_FMA=1 STRATA_MODEL=$M ...    # FMA fallback: 10 passed
```

Оба прогона включают `gemm_matches_reference_for_every_type` и
`attn_prefill_matches_decode`; без ошибок, без NaN. `dmesg | grep -ic Xid` = 42
после окна (без изменений), нет строк `NVRM`/`device lost`, на GPU осталось
**0 MiB**. `llama.router.service` оставлен остановленным для координатора.

## 2026-11-08 — Пропускная способность GEMV при декодировании (M2-T5, V100, sm_70)

Окно: `llama.router.service` остановлен, очередь очищена координатором,
V100 свободна, `dmesg | grep -ic Xid` = **42 до и после**, на GPU осталось
**0 MiB**, сервис оставлен остановленным для координатора. Сборка: `task/30` поверх
`d59a52b`. Потолок (roofline): пик HBM2 = 2 x 877 MHz x 4096 bit / 8 = **898.0 GB/s**;
цель 85 % = 763 GB/s. Протокол бенчмарка не изменился с M2-T3:
`--pp 512,4096,32768 --tg 128 --reps 3 --ctx 32896`, медиана по 3.

### Бюджет байтов на токен (знаменатель roofline)

Из таблицы тензоров GGUF эталонной модели, 100 % попаданий по экспертам, без
межтокенного переиспользования в L2, `token_embd.weight` исключён (одна строка на токен):

| категория | MB/токен | доля | семейство |
| --- | ---: | ---: | --- |
| attention / SSM 2-D | 713.3 | 41.2 % | плотный GEMV |
| маршрутизируемые эксперты, top-8 | 329.0 | 19.0 % | `moe_gemv_*` |
| `output.weight` (lm head) | 286.1 | 16.5 % | плотный GEMV |
| SSM / delta 2-D | 226.1 | 13.1 % | плотный GEMV |
| общий эксперт (`*_shexp`) | 92.9 | 5.4 % | плотный GEMV |
| маршрутизатор (`gate_inp`) | 83.9 | 4.8 % | плотный GEMV |
| **итого** | **1731.3** | 100 % | плотные 81.0 %, маршрутизируемые 19.0 % |

Roofline: 1.7313 GB x 898.0 GB/s -> **518.7 tok/s при 100 %**, 440.9 при 85 %.
Измеренный базовый уровень 119.9 tok/s = **207.6 GB/s = 23.1 %** сквозной;
принятая сборка 123.7 tok/s = **214.2 GB/s = 23.9 %**.

### Достигнутая пропускная способность по формам и % от roofline (базовый, `gemv_bandwidth`)

200 запусков после 300 мс разгона частот, по одному запуску на строку (MoE: 8 экспертов,
`grid.y = 8`) — `при 100 %` равно `bytes / 898 GB/s`, поэтому `измерено - при 100 %` — это
накладные расходы на запуск/разгон данной формы.

| тензор | тип | форма | измерено | GB/s | % от 898 | при 100 % | байты |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| `blk.0.attn_gate` | Q5_K | 4096x2048 | 10.47 us | 551.0 | 61.4 % | 6.42 us | 5.77 MB |
| `blk.0.attn_qkv` | Q5_K | 8192x2048 | 25.51 us | 452.2 | 50.4 % | 12.84 us | 11.53 MB |
| `blk.0.ffn_down_exps` (8) | IQ3_XXS | 2048x512 | 15.39 us | 208.7 | 23.2 % | 3.58 us | 3.21 MB |
| `blk.0.ffn_down_shexp` | Q6_K | 2048x512 | 4.89 us | 175.9 | 19.6 % | 0.96 us | 0.86 MB |
| `blk.0.ffn_gate_exps` (8) | IQ2_XS | 512x2048 | 10.15 us | 238.9 | 26.6 % | 2.70 us | 2.42 MB |
| `blk.0.ffn_gate_inp` | F32 | 256x2048 | 4.95 us | 423.8 | 47.2 % | 2.34 us | 2.10 MB |
| `blk.0.ffn_gate_shexp` | Q5_K | 512x2048 | 5.05 us | 142.6 | 15.9 % | 0.80 us | 0.72 MB |
| `blk.0.ssm_alpha` | F32 | 32x2048 | 3.46 us | 75.8 | 8.4 % | 0.29 us | 0.26 MB |
| `blk.0.ssm_out` | Q6_K | 2048x4096 | 21.46 us | 320.7 | 35.7 % | 7.66 us | 6.88 MB |
| `blk.1.attn_gate` | Q6_K | 4096x2048 | 15.62 us | 440.4 | 49.0 % | 7.66 us | 6.88 MB |
| `blk.1.attn_qkv` | Q6_K | 8192x2048 | 28.31 us | 486.1 | 54.1 % | 15.33 us | 13.76 MB |
| `blk.1.ffn_down_exps` (8) | IQ4_XS | 2048x512 | 16.80 us | 265.2 | 29.5 % | 4.96 us | 4.46 MB |
| `blk.1.ffn_down_shexp` | Q8_0 | 2048x512 | 4.69 us | 237.7 | 26.5 % | 1.24 us | 1.11 MB |
| `blk.1.ffn_gate_exps` (8) | IQ3_XXS | 512x2048 | 10.94 us | 293.4 | 32.7 % | 3.58 us | 3.21 MB |
| `blk.1.ffn_gate_shexp` | Q6_K | 512x2048 | 5.18 us | 166.1 | 18.5 % | 0.96 us | 0.86 MB |
| `blk.11.attn_output` | Q5_K | 2048x4096 | 11.90 us | 484.5 | 54.0 % | 6.42 us | 5.77 MB |
| `output.weight` (lm head) | Q4_K | 248320x2048 | 594.41 us | 481.3 | 53.6 % | 318.56 us | 286.06 MB |
| `token_embd.weight` (1 строка) | Q5_K | 248320x2048 | 603.66 us | 579.2 | 64.5 % | 389.35 us | 349.63 MB |

`token_embd` выведен только для полноты картины: декод читает из него одну строку, поэтому
он не входит в бюджет.

### Кандидаты (медиана по 3 повторениям, по одному процессу на каждый)

| id | env | tg @512 | tg @4096 | pp 4096 | tg @32768 | решение |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| B0 | — | 123.8 | 119.9 | 2934.2 | 106.5 | базовый |
| R1 | `STRATA_RPW_MOE=4` | 128.2 (+3.55 %) | 124.0 (+3.42 %) | 2929.4 (-0.16 %) | 109.7 | прототип |
| B2 | `STRATA_GEMV_BLOCK=512` | 124.3 (+0.40 %) | 120.5 (+0.50 %) | 2930.7 (-0.12 %) | 107.0 | отклонён: < +2 % |
| W | R1 + B2 | 128.2 (+3.55 %) | 124.1 (+3.50 %) | 2922.3 (-0.40 %) | 110.0 | отклонён: по формам |
| **D** | **rpw: эксперты 2048-col `1`, 512-col `4`** (умолч. в Rust) | **127.9 (+3.31 %)** | **123.7 (+3.17 %)** | **2933.1 (-0.04 %)** | **109.5 (+2.82 %)** | **принят** |

Отклонены по предохранителю на регрессию отдельных форм или по итоговым показателям:

- **R1** (все эксперты по 4 строки на варп): весь выигрыш приходится на down GEMV —
  `ffn_down_exps` 208.7 -> 262.4 GB/s (+25.7 %, 15.4 -> 12.2 us) и 265.2 ->
  328.8 (+24.0 %) — но gate/up (2048 столбцов) потеряли 7.4 % (238.9 -> 221.2) и
  2.8 %. Запуск на 2048 столбцов весит 2.4 MB — достаточно мало, чтобы уменьшение числа блоков вредило
  сильнее, чем помогает большее число строк на блок.
- **W** (R1 + блоки по 512 потоков): тот же выигрыш на декоде, но `attn_gate` -5.4 %
  (551.0 -> 521.5), `ffn_gate_exps` -4.4 %, `blk.1.attn_qkv` -2.8 %: не проходит
  ограничение «нет регрессии по отдельной форме > 2 %».
- **B2** (только блоки по 512 потоков): `attn_output` +6.2 % и `ssm_out` +3.3 %,
  но `attn_qkv` -2.5 %, а декод лишь +0.5 % — ниже порога +2 %.
- **L1** (`STRATA_GEMV_LOADW=1`, одна 16-байтная загрузка заголовка Q4_K): **отклонён**,
  lm head 481.3 -> 376.7 GB/s (-21.7 %, 594 -> 759 us). Ветвление по равномерному выравниванию
  и векторная загрузка обходятся дороже четырёх скалярных загрузок, которые они заменяют
  при такой раскладке блока.
- **R2** (`STRATA_RPW_DENSE=4`): lm head +2.2 %, но `ssm_out` -33 %
  (320.7 -> 214.1) и `attn_output` -30 % (484.5 -> 338.6). Отклонён.

Принятая конфигурация по умолчанию: `Gpu::rpw` использует **4 строки на варп для экспертного
GEMV на 512 столбцов** (было 16) и сохраняет 1 (2 после сдвига MoE) для gate/up на 2048 столбцов.
По формам после принятия: down 262.0/327.0 GB/s (+25.5 %/+23.3 %), gate/up
238.8/295.6 (без изменений), все плотные формы без изменений. Переменные окружения не требуются.

### Почему не достигается 85 % (потолок)

Атрибуцию в `ncu` не удалось завершить в рамках этого окна: неограниченный запуск
`tools/ncu_gemv.sh` (kernel replay, 4 метрики, все ядра декода)
продолжал выполняться спустя 17 мин и был остановлен, а ограниченный перезапуск
(`--launch-count 240`, `gemv|gemvn|moe_gemv`) не выдал ни одной строки метрик — ncu
2025.2.1 не профилирует запуски CUDA-графов этой сборки на sm_70 с
драйвером 580 (при подключённом профилировщике приложение показало `decode 0.0 tok/s`). Ни один
счётчик, который не был измерен, не приводится; атрибуция ниже основана на
собственных замерах байтов/времени по формам из тестовой оснастки, как допускается в задаче.

Арифметика по формам (байты / 898 GB/s против измеренного времени) показывает фиксированные
накладные расходы на запуск/разгон примерно в 4–13 us, которые доминируют на небольших запусках:

- MoE gate/up: 2.42–3.21 MB -> 2.70–3.58 us при 100 %, измерено 10.2–10.9 us.
- MoE down: 3.21–4.46 MB -> 3.58–4.96 us, измерено 15.4–16.8 us (до
  принятого изменения rpw) и 12.3–13.7 us после.
- lm head: 286.06 MB -> 318.6 us при 100 %, измерено 594.4 us: 276 us
  накладных расходов на единственной форме, достаточно крупной, чтобы амортизировать всё остальное, то есть сам
  поток работает примерно на ~53.6 %.
- Лучшая потоковая форма: `attn_gate` 5.77 MB на уровне 61.4 % (551 GB/s).

Общий ограничивающий фактор объясняется заполненностью (occupancy): `cuobjdump -res-usage` даёт
`gemv_q4_k` 56 REG, `moe_gemv_q4_k` 64, `gemvn_q4_k` 96, `moe_gemv_iq3_xxs` 56,
`gemv_q5_k` 64 — при 56–64 регистрах SM вмещает 4 блока по 256 потоков
(32 из 64 варпов, occupancy 50 %), независимо от того, составляет ли блок 128, 256 или 512 потоков,
поэтому перебор размера блока почти ничего не изменил. На sm_70 нет
`cp.async` (M1-T6), поэтому единственными байтами в полёте остаются 8 B на нить на
суперблок (`ldu32`+`ldu32`), а occupancy 50 % не может скрыть оставшуюся
задержку. Для достижения 85 % (763 GB/s) потребовалась бы стоимость запуска ~1 us на 5 MB запуска
и поток в несколько раз параллельнее текущих 8 B/нить: это уже
перестройка ядра (больше независимых загрузок на нить, меньше shuffle-операций по строкам),
а не параметр формы запуска. Зафиксировано как потолок; слияние gate/up или
down/combine заново не предпринималось.

### Корректность и безопасность

```sh
STRATA_MODEL=$M STRATA_TEST_BACKENDS=cuda cargo test --release --test kernels matches \
  -- --nocapture --test-threads=1        # 11 passed, 0 failed (gemvn_matches_gemv, gemm, moe, attn)
dmesg -T | grep -ic Xid                  # 42 before and after (unchanged)
nvidia-smi --query-gpu=memory.used       # 0 MiB at the end
```

`gemv_byte_budget_matches_issue` (без устройства) фиксирует приведённую выше таблицу бюджета.
`llama.router.service` оставлен остановленным для координатора.

## 2026-11-08 — Резидентность экспертов MoE и предвыборка следующего слоя (M2-T4, V100, sm_70)

Окно: `llama.router.service` остановлен, очередь очищена координатором, V100 свободна,
`dmesg | grep -c Xid` = **42 до и после** (записи от 6 ноября, без изменений), на GPU осталось
**0 MiB** / 50 °C в простое, сервис оставлен остановленным для координатора. Сборка:
`task/34-cuda-moe-residency`, слитая с `v100` @ `fd78100` (M2-T5 `b4d7408`), по одному бинарнику на ветку
эксперимента (CUDA sm_70 через NVRTC 12.9). Протокол не изменён: `tools/bench_v100.sh` →
`--pp 512,4096,32768 --tg 128 --reps 3 --ctx 32896`, медиана по 3 повторениям, мин–макс в скобках,
по одному процессу на конфигурацию, ~60 с на конфигурацию.

### Полностью резидентный быстрый путь (R1/R2)

Эталонная модель резидентна на 100 %, поэтому теперь в логе каждый счётчик задачи выводится как
измеренный ноль вместо пропуска (лог прогона 1; остальные конфигурации отличаются только цифрами):

```
plan: weights+state+scratch 2560 MB (KV 642 MB for 32896 tokens, prefill 512 MB), expert slots 10040 MB, resident experts 10240/10240
expert traffic: 10.4 MB per layer active set (top-8), 313.8 MB per token over 40 MoE layers
pp    512: prefill 2135.7 (2129.6-2144.9) tok/s | tg 128: decode 129.5 (128.9-129.8) tok/s
expert traffic: 313.8 MB/token -> 42.7 GB/s at 129.7 tok/s
pp   4096: prefill 2970.2 (2966.9-2973.0) tok/s | tg 128: decode 125.2 (124.9-125.4) tok/s
expert traffic: 313.8 MB/token -> 41.2 GB/s at 125.2 tok/s
pp  32768: prefill 2386.8 (2385.6-2388.1) tok/s | tg 128: decode 110.6 (110.5-110.6) tok/s
expert traffic: 313.8 MB/token -> 36.4 GB/s at 110.6 tok/s
expert hit rate 100.0% (0 misses), cache swaps 0
worker busy 0.0 µs/token, worker stalls 0
mailbox traffic: 0 GPU writes, 0 host routing reads (fast path on, 10240/10240 experts resident)
```

`10.4 MB` — активный набор **самого крупного** слоя (наибольший класс размера эксперта, 1.30 MB на слот);
средний слой равен **7.85 MB** (313.8 MB / 40), что совпадает со значением 7.9 MB из задачи. Оба превышают
объём L2 в 6 MB, а набор на токен составляет 313.8 MB, считываемый на **36.4–42.7 GB/s = 4.1–4.8 %** от 898.0 GB/s
потолка HBM2 из M2-T5: декод не упирается в пропускную способность экспертов, как предполагает R3.

| конфигурация | pp 512 | pp 4096 | pp 32768 | tg @512 | tg @4096 | tg @32768 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `v100` `fd78100` (без #34) | 2122.7 (2116.9–2129.0) | 2939.3 (2935.7–2941.4) | 2364.8 (2361.2–2368.3) | 128.1 (127.4–128.4) | 123.7 (123.4–123.9) | 109.5 (109.5–109.5) |
| #34, прогон 1 | 2135.7 (2129.6–2144.9) | 2970.2 (2966.9–2973.0) | 2386.8 (2385.6–2388.1) | 129.5 (128.9–129.8) | 125.2 (124.9–125.4) | 110.6 (110.5–110.6) |
| #34, прогон 2 | 2113.5 (2106.1–2123.9) | 2924.7 (2921.2–2929.1) | 2360.3 (2358.9–2362.4) | 129.4 (128.6–129.8) | 125.1 (125.0–125.3) | 110.6 (110.5–110.7) |

Против эталона на том же коде декод выигрывает **+1.1 / +1.2 / +1.0 %** (`tg @512/@4096/@32768`,
прогон 1) и **+1.0 / +1.1 / +1.0 %** (прогон 2); префилл находится в пределах −0.5 … +1.1 % от собственного
разброса эталона. На каждом токене убрано (и теперь печатается как ноль): запрос воркеру, сканирование воркером слов
REQ/SKIP каждого слоя, чтение маршрутизации хостом + `record` на слой и сканирование `adapt` по всем 10240
записям каждые 8 токенов. Остаётся только работа GEMV из M2-T5.

Оговорка по величине выигрыша: *тот же* эталонный бинарник `v100` показал **121.2 (120.9–121.3)
@4096 и 107.4 @32768** в 07:33 UTC и **123.7 / 109.5** в 08:42 UTC в этом же окне, то есть само
окно дрейфует примерно на ~2 % (разгон частот) — больше, чем +1 %, который даёт эта задача. Направление
устойчиво в двух прогонах и на трёх размерах, но запас находится внутри межоконного шума.

Критерии приёмки из задачи (выведенные из M2-T2/T3): `tg @4096 ≥ 121.8` → 125.2 **пройдено**,
`pp 512 ≥ 2010` → 2135.7 **пройдено**, `pp 4096 ≥ 2730` → 2970.2 **пройдено**, `tg @32768 ≥ 117.5` → 110.6
**не выполнено**. Этот порог предшествует M2-T5, чьё собственное окно показало 109.5 @32768 после изменения
`rpw` для экспертов на 512 столбцов (блок выше), и эталон на том же коде здесь тоже равен 109.5: #34 даёт
**+1.0 % относительно него**, так что невыполнение объясняется устаревшим порогом, а не регрессией этой задачи.

### Принудительная частичная резидентность (R2c)

`STRATA_EXPERT_MB=6000` на том же бинарнике, `--pp 4096 --tg 128 --reps 1`: резидентны 6117/10240
экспертов, путь промахов доходит до конца без зависаний, без ловушек (trap), без `Xid`:

```
plan: weights+state+scratch 2560 MB (KV 642 MB for 32896 tokens, prefill 512 MB), expert slots 5997 MB, resident experts 6117/10240
pp   4096: prefill 2648.3 (2648.3-2648.3) tok/s | tg 128: decode 72.0 (72.0-72.0) tok/s
expert hit rate 98.3% (702 misses), cache swaps 594
worker busy 5937.3 µs/token, worker stalls 0
mailbox traffic: 80 GPU writes, 5120 host routing reads (fast path off, 6117/10240 experts resident)
```

Доля попаданий < 100 %, ненулевые свопы (594) и 5.9 мс/токен работы CPU над экспертами доказывают, что частичный путь
по-прежнему публикует в почтовый ящик (mailbox), ожидает воркера и адаптируется точно так же, как до #34. 702
промаха — это 1.7 % от 40 960 маршрутизируемых экспертов за прогон. `80 GPU writes` считает запуски `moe_route`,
поставленные в очередь **хостом** (две записи графа по 40 слоёв каждая); воспроизведение CUDA-графа
перезаписывает тот же mailbox без вызова хоста, поэтому число является нижней оценкой на частичном пути
и ровно 0 на быстром пути, где записанный граф несёт `mb = 0`.

### Предвыборка следующего слоя в L2 (`STRATA_MOE_PREFETCH=1`) — отклонено

Тот же бинарник, то же окно, тот же протокол, одна ветка с этим параметром (по умолчанию выкл.), перемежается с
двумя базовыми прогонами выше:

| конфигурация | pp 512 | pp 4096 | pp 32768 | tg @512 | tg @4096 | tg @32768 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| #34, без предвыборки (2 прогона) | 2113.5–2135.7 | 2924.7–2970.2 | 2360.3–2386.8 | 129.4–129.5 | 125.1–125.2 | 110.6 |
| #34, `STRATA_MOE_PREFETCH=1` | 2121.7 (2117.8–2124.6) | 2933.7 (2930.4–2937.2) | 2361.6 (2358.9–2365.4) | 126.7 (126.0–127.1) | 122.5 (122.2–122.7) | 108.5 (108.4–108.6) |
| Δ декод | | | | −2.2 % | −2.1 % | −1.9 % |

Правило принятия (из задачи): принимать только если медианный прирост декода превышает разброс повторений на
обоих размерах 4K и 32K. Здесь наблюдается **потеря 1.9–2.2 % при разбросе ±0.3 %** на всех трёх размерах, то есть
далеко за пределами шума и в обратную сторону: **отклонено** и оставлено выключенным по умолчанию.

Результат совпадает с прогнозом анализа: маршрутизация предыдущего токена для следующего слоя
(8 экспертов ≈ 7.85 MB в среднем, 10.4 MB максимум) не помещается в 6 MB L2 вместе с вычисляемым сейчас
слоем, а декод работает на 4.1–4.8 % от roofline, поэтому скрывать промахи там нечем.
Предвыборка добавляет ~256 блоков на слой на токен (одна 128-байтная строка на поток по всему
слоту), чья пропускная способность выдачи не бесплатна, и ни одна ветка не показывает прироста хотя бы на одно попадание в L2. Переключатель
остаётся как измерительный хук (`STRATA_MOE_PREFETCH=1`), по умолчанию выключен, без флага CLI.

### Безопасность

```sh
dmesg -T | grep -c Xid        # 42 before the window and 42 after
nvidia-smi --query-gpu=...    # 0 MiB used, 50 C, 0 % utilisation at the end
```

Ни одного `Xid`, ни одной `device lost`, ни одного trap (`worker stalls 0` во всех конфигурациях). `llama.router.service`
оставлен **остановленным** для координатора.

## 2026-11-08 — Флаги на sm_70: KV q8, serve --parallel, MTP (M2-T6, V100, sm_70)

Сборка `c54714b` (`task/32-cuda-flags`, текущая `v100` влита, поэтому M2-T4/M2-T5 включены). Эталон
`M=/mnt/models/unsloth/Qwen3.6-35B-A3B-GGUF/Qwen3.6-35B-A3B-UD-Q2_K_XL.gguf` (без головы `nextn`),
модель для MTP `M27=/mnt/models/unsloth/Qwen3.8-27B-GGUF/Qwen3.8-27B-UD-Q4_K_XL.gguf` (`n_nextn: 1`).
Одно окно, `llama.router.service` остановлен координатором; только бэкенд `cuda`.

### Корректность после слияния

`STRATA_MODEL=$M STRATA_TEST_BACKENDS=cuda cargo test --release --test kv_q8 -- --test-threads=1`
→ 2 пройдены. q8 префилл против декода 5.98e-5…7.67e-5 (лимит 5e-4), q8 против f16 декод 1.55e-3…2.06e-3
(лимит 3e-3), план для 3 слотов `KV 3 MB for 256 tokens in each of 3 slots`.

`cargo test --release --test serve serve_parallel_smoke -- --nocapture` → 1 пройден: `serve --parallel 2
--kv q8` ответил на два параллельных чат-запроса с `200`/`choices`, план `KV 5 MB for 512 tokens in each
of 2 slots`.

### Кэш KV: f16 против q8 (`--pp 512,4096 --tg 128 --reps 3 --ctx 32896`)

| кэш | KV @32896 | pp 512 | pp 4096 | tg @512 | tg @4096 |
| --- | ---: | ---: | ---: | ---: | ---: |
| f16 | 642 MB | 2132.3 (2119.5–2139.5) | 2945.2 (2941.8–2948.6) | 129.5 (128.7–129.9) | 125.1 (124.8–125.3) |
| q8 | 341 MB | 2129.6 (2124.6–2132.1) | 2950.9 (2948.0–2956.8) | 129.1 (128.5–129.5) | 124.2 (124.0–124.3) |

q8 сокращает KV вдвое (341/642 = 53.1 %) и сдвигает пропускную способность на −0.1…+0.2 % для префилла и −0.3…−0.7 %
для декода (в пределах разброса повторений). Гейт регрессии (0.97 × медианы M2-T2, pp 4096 ≥ 2711, tg @4096 ≥
115.5): **пройдено** для обеих конфигураций.

`generate --kv q8 -n 64` выдал связный текст и остановился на EOS после 22 токенов
(`prompt 5 tok 102.96 tok/s | gen 22 tok 130.32 tok/s`, 100 % попаданий по экспертам).

### `serve --parallel`: суммарный декод

`serve --model $M --gpu --backend cuda --kv q8 --parallel 4 --ctx 4096`, один прогрев, затем по одному раунду для каждого N,
четыре одинаковых greedy-запроса по 64 токена, число токенов завершения из `/metrics`:

| N одновременных | wall | токены завершения | суммарно tok/s | на запрос (с) |
| ---: | ---: | ---: | ---: | --- |
| 1 | 0.57 s | 64 | 112.4 | 0.56 |
| 2 | 0.84 s | 128 | 153.1 | 0.84 / 0.83 |
| 4 | 1.37 s | 256 | 187.2 | 1.35 / 1.35 / 1.37 / 1.35 |

Масштабирование относительно одного запроса: **1.36× при N=2, 1.67× при N=4**. План: `KV 42 MB for 4096 tokens in each of
4 slots`.

### `--mtp` на Qwen3.8-27B (`--pp 512 --tg 128 --reps 1 --ctx 8192`)

В эталонной модели нет черновой головы, поэтому цифры MTP взяты с `$M27` (другая модель: несопоставимо
с гейтом M2-T8). `bench` не перебирает k; четыре отдельных прогона, один и тот же промпт:

| черновых/шаг | префилл 512 | декод | принято черновых |
| ---: | ---: | ---: | ---: |
| 0 (без `--mtp`) | 377.1 | 28.7 | — |
| 1 | 370.7 | 41.5 | 63/65 (96.9 %) |
| 2 | 372.9 | 47.1 | 85/90 (94.4 %) |
| 3 | 372.1 | 46.5 | 94/102 (92.2 %) |

Лучшее значение k = 2 (**+64 %** к обычному декодированию). `generate --mtp 3 -n 64` выдал связный текст,
`prompt 5 tok 26.83 tok/s | gen 64 tok 32.86 tok/s`, `MTP drafts accepted 40/72 (55.6 %)` (другой,
свободно продолжающийся промпт, не из бенчмарка; доля принятия падает на более длинной greedy-цепочке).

### Неподдерживаемые сочетания

Во всех сообщениях указаны названия флагов; без молчаливого отката (silent fallback).

| команда | код выхода | сообщение |
| --- | ---: | --- |
| `bench --kv q8 --llama-numerics …` | 1 | `--kv q8 does not combine with --llama-numerics (its attention reads f16 KV)` |
| `serve --parallel 0` | 1 | `--parallel 0: 1 to 255 slots` |
| `serve --parallel 256` | 1 | `--parallel 256: 1 to 255 slots` |
| `serve --parallel 4 --mtp 1` | работает | `--parallel 4 and --mtp 1: not supported together, decoding without MTP drafts` (MTP выкл., код выхода 0) |
| `generate --mtp 1` на `$M` (без головы) | 0 | `--mtp 1: this model has no MTP head: decoding without drafts` |
| `generate --mtp 1` без `--gpu` | 0 | `--mtp 1: requires --gpu: decoding without drafts` |

### Безопасность

```sh
dmesg -T | grep -c Xid        # 42 before the window and 42 after
nvidia-smi --query-gpu=...    # 0 MiB used, 47 C, 0 % utilisation at the end
```

Ни одного `Xid`, ни одной `device lost`, ни одного trap. Один процесс `serve` из параллельного теста всё ещё слушал порт после
того, как оболочке-обёртке был отправлен сигнал; ему был послан SIGTERM, и GPU вернулась к 0 MiB до снятия показаний Xid/`nvidia-smi`
выше. `llama.router.service` оставлен **остановленным** для координатора.

## 2026-11-08 — Межбэкендная численная согласованность (M2-T7, часть CPU)

Задача #36, ветка `task/36-cuda-consistency-report`, база `v100` после M2-T6. Этот блок — CPU-половина
отчёта: воспроизводимый скрипт сравнения, реестр допустимых расхождений и
пробный прогон, воспроизводящий задокументированные 9/640 на артефактах **до M2**. Цифры сборки M2
(пооперационные, паритет, ветки атрибуции, KLD) добавлены в разделе GPU-окна сразу ниже, под тем же
заголовком и с теми же артефактами.

### Скрипт сравнения

`tools/consistency.py` (новый, без GPU, без модели, без сети) превращает два файла `target/parity-result-<tag>.json`
в `docs/parity/cross-backend.json` плюс markdown-строки этого раздела:

- сквозное сравнение (end-to-end): strict/either по каждому бэкенду, число межбэкендных расхождений и их классификация
  (верна только CUDA, верен только Vulkan, ошиблись оба);
- список расхождений: промпт, позиция, id токена обоих бэкендов, эталонный токен llama.cpp,
  токен llama.cpp в режиме одного батча, разрыв top-5 каждого бэкенда в этой позиции, если артефакт содержит
  `top5` (записывается начиная с этого изменения в `tools/parity.py`), и запись реестра, объясняющая расхождение;
- пооперационная таблица, собранная из логов `--nocapture` тестов `tests/kernels.rs`,
  `tests/llama_numerics.rs` и `tests/kv_q8.rs` (`--kernels`), со столбцами CUDA против CPU, Vulkan против CPU и
  CUDA против Vulkan; строки замеров, не подошедшие ни под один шаблон, попадают в
  `per_op_unparsed`, а не отбрасываются;
- ветки атрибуции (`--arm name=file`), сравниваемые с артефактом CUDA: сколько базовых
  расхождений ветка устраняет и сколько оставляет;
- KLD по полному словарю из двух дампов `perplexity --kld-base` (`--kld`) на чистом Python (на этом хосте нет numpy),
  вычисляющий среднее/макс. KLD, RMS Δp, совпадение top-1 и Σp в качестве проверки нормировки;
- код выхода 1, если хоть одно расхождение не объяснено. В закоммиченной сводке нет массивов по всему словарю: нет
  640-позиционных `argmax` и попозиционных logprob. Единственные массивы — пять пар `(token, logprob)`
  в каждой точке расхождения для обоих бэкендов (7 позиций × 2 × 5 в прогоне M2) —
  доказательная база, нужная отчёту для разрывов top-5, а не дамп логитов.

### Пробный прогон на артефактах до M2 (история, не текущие данные)

```
python3 -I tools/consistency.py \
  --cuda   target/parity-result-cuda-sm70.json \
  --vulkan target/parity-result-vk-sm70.json \
  --cuda-tag cuda-sm70 --vulkan-tag vk-sm70 --status pre-m2 \
  --out docs/parity/cross-backend.json     # exit 0
```

Артефакт CUDA взят со сборки M1 `ae95739`, артефакт Vulkan — с M0 `d6c2beb`: этот прогон лишь
доказывает, что сравнение воспроизводит известные 9/640 и что реестр их покрывает. Это **не**
свидетельство о сборке M2.

| бэкенд | тег | strict | either | расхождений с другим бэкендом |
| --- | --- | ---: | ---: | ---: |
| CUDA sm_70 | `cuda-sm70` (M1 `ae95739`) | 630/640 (98.44 %) | 636/640 (99.38 %) | 9 из 640 (1.41 %) |
| Vulkan sm_70 | `vk-sm70` (M0 `d6c2beb`) | 625/640 (97.66 %) | 629/640 (98.28 %) | те же позиции |

- CUDA совпадает с эталоном, а Vulkan — нет: 7 позиций.
- Vulkan совпадает с эталоном, а CUDA — нет: 2 позиции (обе также являются токеном llama.cpp в режиме одного
  батча: near-tie, где два собственных режима llama.cpp расходятся).
- оба промахиваются мимо эталона: 0. необъяснённых: 0.
- разрывы top-5: `n/a` в этих артефактах, они предшествуют появлению поля `top5`; прогон M2 их заполняет.

### Расходящиеся позиции (пробный прогон до M2)

| # | промпт | поз. | CUDA | Vulkan | эталон | llama один батч | объяснено через |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | --- |
| 12 | A train leaves at 9:15 and travels 180 km at 72 km | 5 | 314 | 11 | 11 | 314 | `either-mode-ambiguity` |
| 16 | What license terms apply here? Summarize: | 0 | 27775 | 760 | 27775 | 27775 | `gemm-int8-vs-f16` |
| 16 | What license terms apply here? Summarize: | 23 | 3665 | 4530 | 3665 | 3665 | `gemm-int8-vs-f16` |
| 17 | Find the error in this log: | 8 | 29269 | 12662 | 29269 | 29269 | `gemm-int8-vs-f16` |
| 17 | Find the error in this log: | 13 | 8240 | 332 | 332 | 8240 | `either-mode-ambiguity` |
| 17 | Find the error in this log: | 16 | 4490 | 1412 | 4490 | 4490 | `gemm-int8-vs-f16` |
| 18 | Which of these cities is the largest by population | 30 | 364 | 12041 | 364 | 364 | `gemm-int8-vs-f16` |
| 19 | List the keys whose value is false: | 0 | 27775 | 760 | 27775 | 27775 | `gemm-int8-vs-f16` |
| 19 | List the keys whose value is false: | 3 | 4566 | 3766 | 4566 | 4566 | `gemm-int8-vs-f16` |

Это список, ранее описанный прозой в блоке M1-T8 выше, а теперь сгенерированный машинно. Семь
позиций — промахи только на стороне Vulkan, которые CUDA решает; две — позиции, где собственные
прогоны llama.cpp токен-за-токеном и одним батчем расходятся, а бэкенды разделяются по разные стороны ничьей.

### Сквозная проверка (end-to-end) на сборке M2

Оба бэкенда перепроверены на этой сборке (`8200a75`, `v100` + только инструменты/документация этого PR) с тем же
кэшированным эталоном (`target/parity-ref.json`, sha256 `0c30267c…`, без изменений; `target/llama-batch-argmax.json`,
sha256 `ba5e28ac…`):

```
python3 -I tools/parity.py "$M" --extra "--gpu --backend cuda   --llama-numerics --fixed-experts" --tag m2-cuda-sm70
python3 -I tools/parity.py "$M" --extra "--gpu --backend vulkan --llama-numerics --fixed-experts" --tag m2-vk-sm70
STRATA_MMQ=       python3 -I tools/parity.py "$M" --extra "--gpu --backend vulkan --llama-numerics --fixed-experts" --tag m2-vk-sm70-f16
STRATA_GEMM_FMA=1 python3 -I tools/parity.py "$M" --extra "--gpu --backend cuda   --llama-numerics --fixed-experts" --tag m2-cuda-sm70-fma
```

CUDA набирает **628/640 strict, 634/640 either** (98.12 % / 99.06 %): **на 2 позиции ниже показателей M1**
(630/636, `ae95739`). Vulkan набирает **625/640 strict, 629/640 either** (97.66 % /
98.28 %), побитово идентично базовому уровню M0 (`d6c2beb`), код выхода 1, как и задумано в `tools/parity.py:140` для
Vulkan. Снижение у CUDA связано с путём тензорных ядер M2 и изолируется ветками ниже; это измеренная
регрессия относительно рекорда паритета M1, и она отражена здесь, а не скрыта. M2-T8 опирается на этот
отчёт и должен её учитывать.

| бэкенд | тег | strict | either | расхождений с другим бэкендом |
| --- | --- | ---: | ---: | ---: |
| CUDA sm_70 | `m2-cuda-sm70` | 628/640 (98.12 %) | 634/640 (99.06 %) | 7 из 640 (1.09 %) |
| Vulkan sm_70 | `m2-vk-sm70` | 625/640 (97.66 %) | 629/640 (98.28 %) | те же позиции |

- CUDA совпадает с эталоном, а Vulkan — нет: 5
- Vulkan совпадает с эталоном, а CUDA — нет: 2
- оба промахиваются мимо эталона: 0
- необъяснённых: 0

### Расходящиеся позиции

| # | промпт | поз. | CUDA | Vulkan | эталон | альт. | объяснено через | разрыв top-5 CUDA | разрыв top-5 Vulkan |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | --- | ---: | ---: |
| 12 | A train leaves at 9:15 and travels 180 km at 72 km | 5 | 314 | 11 | 11 | 314 | `either-mode-ambiguity` | 0.08893 | 0.2579 |
| 16 | What license terms apply here? Summarize: | 0 | 27775 | 760 | 27775 | 27775 | `gemm-int8-vs-f16` | 0.3123 | 0.0319 |
| 16 | What license terms apply here? Summarize: | 23 | 3665 | 4530 | 3665 | 3665 | `gemm-int8-vs-f16` | 0.5384 | 0.4321 |
| 17 | Find the error in this log: | 13 | 8240 | 332 | 332 | 8240 | `either-mode-ambiguity` | 0.03493 | 0.02267 |
| 17 | Find the error in this log: | 16 | 4490 | 1412 | 4490 | 4490 | `no-coop-matrices` | 0.2655 | 0.2728 |
| 18 | Which of these cities is the largest by population | 30 | 364 | 12041 | 364 | 364 | `gemm-int8-vs-f16` | 0.249 | 0.1016 |
| 19 | List the keys whose value is false: | 3 | 4566 | 3766 | 4566 | 4566 | `gemm-int8-vs-f16` | 0.2722 | 0.2307 |

### Ветки атрибуции

| ветка | файл | strict | either | расхождений с CUDA | снято базовых расхождений | осталось расхождений |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `f16` | `target/parity-result-m2-vk-sm70-f16.json` | 629/640 | 635/640 | 3 | 6 | 3 |
| `cuda-fma` | `target/parity-result-m2-cuda-sm70-fma.json` | 630/640 | 636/640 | 2 | 7 | 2 |

**Атрибуция**

- Артефакт CUDA M2 отличается от артефакта M1 ровно в **2 позициях**: промпт 17 поз. 8
  (29269 → 12662) и промпт 19 поз. 0 (27775 → 760). Ветка `STRATA_GEMM_FMA=1` воспроизводит артефакт M1
  **бит в бит** (0 различающихся позиций, 630/636): сдвиг вызван порядком суммирования
  `mma.sync.m8n8k4` из M2-T1/M2-T2, а не ошибкой ядра. Обе позиции — near-tie (разрыв top-2 у CUDA
  на 17/8 = 0.1714, на 19/0 = 0.0642).
- Ветка Vulkan `STRATA_MMQ=` (пустая, f16 GEMM) сдвигает **8 позиций** и достигает **629/640 strict,
  635/640 either** (рост с 625/629). Она снимает **6 из 7** межбэкендных расхождений, так что эти
  шесть вызваны путём int8 GEMM, а не attention или KV-кэшем (гипотеза M3-T5 теперь измерена). Она
  оставляет **3** расхождения:
  - промпт 17 поз. 16 **сохраняется**: f16 Vulkan GEMM всё равно выбирает 1412, где CUDA и эталон
    берут 4490. Эта ветка опровергает `gemm-int8-vs-f16` для данной позиции: это порядок редукции при той же математике
    у f16 GEMM без кооперативных матриц, поэтому она отнесена к `no-coop-matrices`
    (M3-T5).
  - промпт 17 поз. 8 и промпт 19 поз. 0 становятся расхождениями **в обратную сторону**: f16
    Vulkan GEMM там совпадает с эталоном, а путь тензорных ядер M2 CUDA — нет (те самые две позиции,
    изолированные веткой FMA выше).
- Там, где в таблице ниже указано `0 bits`, ядра побитово идентичны между бэкендами (decode
  attention, DeltaNet, KV store, dequant, GEMV); сквозные отличия вызваны только арифметикой GEMM.
  MoE combine, conv, router top-k, norm/rope/gate и swiglu/add в тестах проверяются только утверждениями (assert-only), поэтому
  они несут измерительные строки, добавленные этим PR (см. пооперационную таблицу): они побитово идентичны
  между бэкендами, кроме одного бита в `ssm_gates_g` (см. ключевые выводы).

### Пооперационная таблица (сборка M2)

`STRATA_MODEL=$M STRATA_TEST_BACKENDS=cuda,vulkan cargo test --release --test kernels -- --nocapture
--test-threads=1` (23 пройдены, 4 проигнорированы, 11.97 с), то же для `llama_numerics` (1 пройден, 48.29 с)
и `kv_q8` (2 пройдены, 4.03 с); `grep -c "SKIP: cuda"` = 0, `grep -c "SKIP: model file missing"` = 0
в обоих логах, `per_op_unparsed` = 0.

Тесты, ранее работавшие только через assert, теперь печатают измерительные строки (`op <op> <backend> [<case>]: rel err vs CPU …,
<n> of <m> differ from the first backend`), добавленные этим PR без изменения проверок: MoE GEMV,
conv (`conv_seq`, `conv_state`, `conv_silu+l2_norm`), MoE combine, `rms_norm`/`l2_norm`/`rope_neox`/
`norm_gate`/`ssm_gates`, router top-k и `swiglu`/`add` теперь имеют строки для обоих бэкендов.

Оговорка: в одном процессе `kernels` Vulkan перестаёт перечисляться после ~20 созданий бэкенда
(`no usable Vulkan device 0 (… llvmpipe …)`). Поэтому `router_topk_matches_ops_top_k`,
`ssm_gates_match_across_backends` и `vulkan_type_matrix` в полном логе прошли только на CUDA и
были перезапущены в свежем процессе (`cargo test --test kernels -- --nocapture --test-threads=1 router_topk
ssm_gates_match_across_backends`, 0.69 с): у `router_topk` теперь есть оба бэкенда, `ssm_gates` не печатает строку
`op` (он по-прежнему assert-only, побитовое равенство между бэкендами), а `vulkan_type_matrix` относится к
M0-T5 и здесь повторно не записывается. Без `Xid`, GPU 0 MiB.

