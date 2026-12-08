# Руководство по настройке Inkling-2-Mini + DSpark

Целевая архитектура: NVIDIA CMP 50HX 20GB (режим TCC, SM 75 / Turing, драйвер 617.14)  
Движок: RustingStrata (с GPU Argmax, устранением мьютексов и спаренными ядрами `gemvq2`)

---

## 1. Оптимальные параметры запуска

### Бенчмаркинг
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

### Сервер для продакшена (OpenAI-совместимый REST API)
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

## 2. Рекомендации по ключевым параметрам

| Параметр | Рекомендуемое значение | Причина |
|---|---|---|
| `--ctx` | **`512000`** | **Контекст 512K:** нативная вместимость модели расширена до 512 000 токенов с динамическим выделением вплоть до потолка 512K. |
| `--kv` | **`q8`** | **Нулевая потеря качества (8 бит):** сохраняет точность генерации Q8_0 и вдвое уменьшает KV-кэш (8.3 ГБ при 512K токенов — свободно помещается в 20 ГБ VRAM вместе с 11.5 ГБ весов). |
| `--spec-draft-n-max` | **`3`** | **Оптимум:** даёт 85.2%–93.3% acceptance rate и удерживает чтения LM-головы ниже 4.0 ГБ на шаг. |
| `--chunk` | **`2048`** | **Пиковый prefill:** даёт **750+ tok/s** на 1024-токенном контексте без вымывания кэша L2. На сверхдлинных входах чанки масштабируются до 65 536 токенов. |
| `--vram-margin` | **`512`** | Оставляет достаточный резерв под динамические scratch-буферы без OOM на картах 20 ГБ. |
| `--temp` | **`0.0 - 0.2`** | Для программирования и детерминированных агентных сценариев: acceptance rate >85% и скорость генерации **80+ tok/s**. |
| Привязка CPU (Affinity) | **`0xE`** (ядра 1, 2, 3) | Оставляет Ядро 0 свободным для Windows DWM и диспетчеризации PCIe-драйвера. |

---

## 3. Прогрессия бенчмарков

| Этап оптимизации | Prefill (pp128) | Decode (tg64) | Доля принятия (Acceptance Rate) |
|---|---|---|---|
| Базовый (CPU Drafter) | 420.0 tok/s | 29.5 tok/s | 68.0% |
| GPU-драфтер DSpark (V1) | 435.0 tok/s | 74.2 tok/s | 84.1% |
| GPU Argmax и сортировка без аллокаций (`4888f9e`) | 451.1 tok/s | 78.5 tok/s | 85.2% |
| Устранение блокировок Mutex (`ca94029`) | 446.7 tok/s | 79.9 tok/s | 85.2% |
| Спаренные проекции `gemvq2` (`54481cf`) | 462.6 tok/s | 80.1 tok/s | 85.2% |
| Спаривание ядер DSpark & Zero-Alloc (`084aa96`) | 445.4 tok/s | **80.2 tok/s** (пик 80.4) | **93.3%** |

## Слияние с апстримом и оптимизации под CMP 50HX (`sm_75`)

- **Объединение с `RustingStudio/RustingStrata`:** сохраняет 100% доработок под CMP 50HX, добавляя динамический `Pool` VRAM, `TurboQuant` KV, `gemmd`/`gemmm`, привязку к физическим ядрам / `PrefetchVirtualMemory` / выход из EcoQoS на Windows, `--tail-skip`, `--calibrate`, `DraftGate` и основную поддержку DSpark.
- **Turing (`sm_75`) INT8 Tensor Cores (`mma.sync.aligned.m8n8k16`):** ядра `gemmi_*`/`gemmis_*` чисто компилируются под `sm_75` (single-buffered SMEM) и автоматически работают на Turing с тензорными ядрами (CMP 50HX / RTX 20xx / T4). Отключение — `STRATA_NO_DP4A=1`.
- **Предквантование `quant_xq` для LM-Head и многострочных GEMV:** `gemvq_pair` и `gemv_rows_n` предварительно квантуют строки входа через `quant_xq`, когда SMEM превышает 64 КБ на Turing, устраняя `nt` повторных чтений весов из DRAM и ошибки нехватки SMEM.
- **Улучшенный GPU DSpark (`src/inkling2/dspark_gpu.rs` + `src/cuda/kernels.cu`):**
  - Поддерживает как старую схему `HiddenOut`, так и новую `MarkovHead::Logits` (`markov_w2`, `token_embd_norm`, попозиционный `mask_embd`) с пакетной проекцией LM-головы за один запуск.
  - Переводит кольцевые буферы KV у DSpark на F16 (`u16`, экономия 2× VRAM и полосы памяти) и заменяет по-токенные `__syncthreads()` на 16-токенный тайловый GQA в SMEM + `warp_sum`.
  - Захватывает все 3 слоя трансформера DSpark в CUDA Graph через метаданные на устройстве `[pos0, first, n_ctx]` (`scr_meta`).
- **Порог верификации и стоп-строки при спекуляции:** `Device::small` направляет батчи верификации `nt >= 7` в группированный `gemmi` (`m8n8k16`); `chat.rs` сохраняет активность спекулятивного декодирования DSpark / n-gram даже при переданных стоп-строках (`--stop` / OpenAI `"stop"`).
- **Адаптивный горизонт и гибридное отсечение:** `DraftGate` и `NgramDrafter` калибруют стоимость верификации `t(T)/t(1)` и EMA вероятности принятия (`ApexCalib`/`ApexChain`). `Inkling2Model::ffn_batch` поддерживает `STRATA_MOE_BMASS=1` (активно также при `--tail-skip`) с `STRATA_BMASS_TAU=0.20` и `STRATA_BMASS_MINK=4` для пропуска низковесовых CPU-промахов на `t >= 1` при защите `t = 0`, резидентных GPU-экспертов и общих (`cnt >= 2`) экспертов.
- **Защита рантайма Avalon:** по умолчанию при инициализации CUDA выставляется `CUDA_MODULE_LOADING=EAGER`, чтобы избежать блокировок драйвера во время активного опроса mapped-memory при host attention.
