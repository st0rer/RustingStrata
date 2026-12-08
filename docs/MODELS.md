# Модели

Какие GGUF-файлы запускает RustingStrata, какими командами и какие ограничения действуют для каждой модели. Флаги описаны в
[USAGE.md](USAGE.md). Таблицы скорости — в [BENCHMARKS.md](BENCHMARKS.md).

## Архитектуры

| Семейство моделей | `general.architecture` | GPU | Декодирование | Примечания |
|---|---|---|---|---|
| Qwen3 | `qwen3`, `qwen3moe` | CUDA или Vulkan с `--gpu`, без него — CPU | сэмплирование | |
| Qwen3-Next | `qwen3next` | то же | сэмплирование | |
| Qwen3.5 / Qwen3.6, [Ternary Bonsai 2](#ternary-bonsai-2-2b-и-9b-ptq1_0) | `qwen35`, `qwen35moe` | то же | сэмплирование | |
| Qwen3.8-Flash-Next, [Qwen4-35B-A3B](#qwen4-35b-a3b-ud-q5_k_m-395-гб) | `qwen4exp` | то же | сэмплирование | передавайте первый шард |
| SenseNova-Loop | `sensenova_loop` | то же | сэмплирование | |
| Recursive Flint | `flint` | то же | сэмплирование | |
| [Gemma 4](#gemma-4-26b-a4b-ud-q4_k_xl-17-гб) | `gemma4` | открывает GPU сама | только greedy | внимание работает на CPU |
| [DeepSeek-V4.1-Flash](#deepseek-v41-flash-iq2_xxs-249-гб) | `deepseek41` | CUDA | только greedy | передавайте первый шард |
| [GLM-5.3-Flash](#glm-53-flash-ud-q2_k_xl-119-гб) | `glm5-next` | CUDA | только greedy | передавайте первый шард |
| [Hy4-flash](#hy4-flash-iq2_siq2_xxs-85-гб) | `hy_v4_flash` | CUDA или Vulkan | только greedy | передавайте первый шард |
| [Kolibri 1.1](#kolibri-11-q4_k_m-434-гб) | `kolibri1` | CUDA или Vulkan | только greedy | |
| [GigaChat 4](#gigachat-4-37b-a4b-q4_k_m-23-гб) | `gigachat4` | CUDA, HIP на AMD | только greedy | черновики MTP, Vulkan не тестировался |
| [Inkling 2 Mini](#inkling-2-mini-iq4_nl-176-гб) | `inkling2_loop`, `inkling2` | CUDA или Vulkan | сэмплирование | |
| Raon-1 mini | `raon1` | CUDA или Vulkan | только greedy | |

Строки начиная с Gemma 4 и ниже используют собственный проход (forward):

- Они открывают GPU самостоятельно. Флаг `--gpu` не нужен.
- Эксперты, не помещающиеся в VRAM, выполняются на CPU.
- Страница чата одного сервера загружает их так же, как остальные модели.
- `rustingstrata calibrate` замеряет и их чанк prefill, кроме DeepSeek. См. [CALIBRATION.md](CALIBRATION.md).

Каждая модель запускается через `chat`, `generate`, `serve` и `bench`. `score` поддерживает модели семейства Qwen, Kolibri 1.1,
GigaChat 4 и Inkling 2. `check` описан в [USAGE.md](USAGE.md). Ввод изображений — в [VISION.md](VISION.md).

Переменные VRAM для этих моделей:

| Имя | По умолчанию | Назначение |
|---|---|---|
| `STRATA_DS_GPU_EXPERTS` | не задана | Бюджет VRAM в ГБ под веса и кэш экспертов |
| `STRATA_DS_GPU_FRACTION` | зависит от модели | Доля свободной VRAM, которую занимают веса, если бюджет не задан |
| `STRATA_DS_GPU` | `1` | `0` запускает всё на CPU |

`STRATA_DS_GPU_FRACTION` по умолчанию равна 0.9 для Gemma 4, GLM и Inkling 2 и 0.95 для DeepSeek и GigaChat 4. На
карте с менее чем 8 ГБ свободной VRAM она равна 0.6 для Inkling 2 и 0.8 для DeepSeek и GigaChat 4. Пара вроде
`0.6,0.9` задаёт оба значения.

## Типы GGUF

| Группа | Типы |
|---|---|
| Float | F32, F16, BF16, F8_E4M3 |
| Legacy | Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, Q8_1 |
| K-quants | Q2_K, Q3_K, Q4_K, Q5_K, Q6_K, Q8_K |
| I-quants | IQ1_S, IQ1_M, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S, IQ4_XS, IQ4_NL |
| Low-bit и ternary | Q1_0, Q2_0, PQ2_0, TQ1_0, TQ2_0, PTQ1_0 |
| FP4 | MXFP4, NVFP4 |
| Trellis-типы форка llama.cpp от agentionai | TQ2_T, TQK6, TQK7 |

Файлы Gyro от agentionai также загружаются. В их названиях указаны TQ1_0 и TQ2_0, но эксперты хранятся в trellis-типах.

- `Gyro-S-TQ1_0` (TQK6, TQK7) протестирован на CPU, CUDA и Vulkan. `Qwen3.8-Flash-Next-Gyro-S-TQ1_0` — это файл на 58 ГБ.
- `Gyro-M-TQ2_0` (TQ2_T) имеет ту же структуру, но здесь не запускался.
- Gyro-L (от TQP5 до TQP7) пока не поддерживается.

## Модели Qwen

```bash
rustingstrata chat --gpu --model <file>.gguf
```

Декодирование — жадное (greedy) на промпте "The capital of France is" с `--gpu` (CUDA / Vulkan, второй прогон) на RTX 3060 12 ГБ с
Ryzen 5 7600X и 32 ГБ RAM.

| Модель | Типы | Decode |
|---|---|---|
| Qwen3.5-2B (fine-tune) Q4_K_M | Q4_K, Q6_K, ... | 208 / 208 tok/s |
| Qwen3-4B-Instruct-2507 Q4_K_M (dense) | Q4_K, Q6_K | 104 / 110 tok/s |
| Qwen3.5-9B Q5_K_S | Q5_K, Q6_K, Q8_0 | 51 / 53 tok/s |
| Qwen3-30B-A3B-Instruct-2507 UD-Q2_K_XL | от Q2_K до Q6_K | 114 / 123 tok/s |
| Qwen3.8-27B UD-IQ3_XXS (dense, 10.8 ГБ на GPU) | от IQ1_S до IQ4_XS, от Q2_K до Q8_0 | 20.6 / 20.5 tok/s |
| Qwen3.6-35B-A3B UD-IQ4_XS (57% экспертов помещается в VRAM) | IQ3_S, IQ4_XS, Q6_K, Q8_0 | 94 / 96 tok/s |
| Qwen3-Next-80B-A3B-Instruct UD-IQ1_S (большинство экспертов на CPU) | от IQ1_S до IQ4_NL, от Q4_K до Q8_0, BF16 | 92 / 90 tok/s |
| Qwen3.8-Flash-Next GSQ-RCO IQ2_XS (64 ГБ в двух файлах, передавайте `-00001-of-00002`; 18% экспертов помещается в VRAM, при 32 ГБ RAM остальное частично читается с диска) | Q2_0, от IQ1_M до IQ4_XS, Q6_K, Q8_0, F16, BF16 | 22 / 20 tok/s |

## Qwen4-35B-A3B (UD-Q5_K_M, 39.5 ГБ)

```bash
rustingstrata chat --gpu --model Qwen4-35B-A3B-UD-Q5_K_M-00001-of-00002.gguf
rustingstrata serve --gpu --model Qwen4-35B-A3B-UD-Q5_K_M-00001-of-00002.gguf --parallel 4 --ctx 16384
```

- Передавайте файл `-00001-of-00002`. Второй шард содержит n-граммную таблицу размером 14.3 ГиБ, которая остаётся в RAM.
- Файл не помещается в 12 ГБ VRAM. Наиболее используемые эксперты остаются на карте. Остальные работают на CPU.
- `--mtp N` предсказывает N черновых токенов за шаг с помощью MTP-слоя файла. См. [USAGE.md](USAGE.md).
- `serve --parallel N` работает.
- Разделение слоёв между двумя GPU реализовано в коде, но на двух картах не запускалось.

Поле `reasoning_effort` в запросе задаёт уровень рассуждений в шаблоне чата:

| `reasoning_effort` | Уровень в промпте |
|---|---|
| `xhigh`, `max` | `xhigh` |
| `high`, `medium` | `high` |
| `low`, `minimal` | `low` |
| `off`, `none` | `off`, рассуждения выключены |
| любое другое значение | игнорируется |

- Если уровень не указан, при включённых рассуждениях подставляется `high`. При выключенных (`--think false`, `enable_thinking: false`) подставляется `off`.
- Если уровень и `enable_thinking` противоречат друг другу, рассуждения выключаются.

Качество: совпадение первого по вероятности токена с llama.cpp (1579b02) на 618 (CPU), 615 (CUDA) и 618 (Vulkan) из 640 шагов. llama.cpp
согласуется сама с собой на 613 из 640. Скорость приведена в [BENCHMARKS.md](BENCHMARKS.md).

## Ternary Bonsai 2 (2B и 9B, PTQ1_0)

```bash
rustingstrata chat --model Ternary-Bonsai-2-9B-PTQ1_0.gguf --gpu
```

- Файлы от PrismML: `Ternary-Bonsai-2-2B-PTQ1_0.gguf` (429 МБ) и `Ternary-Bonsai-2-9B-PTQ1_0.gguf` (2.0 ГБ).
- Это плотные модели Qwen3.5 (`qwen35`), все веса которых представлены в PTQ1_0, по 1.75 бита на вес.
- Файлы Q2_0 тех же моделей также загружаются.

Качество: llama.cpp не читает PTQ1_0, поэтому эталоном служит llama.cpp (ветка GigaChat 4 на коммите 0541e50e2) на файле Q2_0.
Файл PTQ1_0 даёт тот же лучший токен на 637 из 640 шагов (99.5%), для 2B и 9B, на CUDA и Vulkan.

## Gemma 4 (26B-A4B UD-Q4_K_XL, 17 ГБ)

```bash
rustingstrata chat --model <file>.gguf
```

- `--kv`, `--chunk`, `--parallel` и `--cache-ram` не оказывают эффекта.
- Декодирование жадное (greedy).
- Для ввода изображений требуется `--mmproj`. См. [VISION.md](VISION.md).

Скорость на эталонной машине (RTX 3060 12 ГБ), промпт 595 токенов и 64 токена ответа, тёплый кэш страниц: prefill
109–114 tok/s, decode 34 мс/токен (29 tok/s). llama.cpp здесь не запускалась. По отзывам пользователей, на RTX
4070 SUPER модель заметно быстрее.

## Kolibri 1.1 (Q4_K_M, 43.4 ГБ)

Файл: [Aleph-Alpha/Kolibri-1.1-GGUF](https://huggingface.co/Aleph-Alpha/Kolibri-1.1-GGUF).

```bash
rustingstrata chat --model Kolibri-1.1-Q4_K_M.gguf
rustingstrata serve --model Kolibri-1.1-Q4_K_M.gguf --addr 127.0.0.1:8080
```

- На GPU выбирается CUDA, если есть карта и драйвер NVIDIA, иначе Vulkan. `--backend vulkan` или `--backend cuda`
  задают бэкенд явно.
- `--think` задаёт системный раздел "Reasoning effort" в шаблоне чата.
- Декодирование жадное (greedy). Рассуждения модели приходят внутри `content`.
- Файл больше, чем 30 ГБ RAM и 12 ГБ VRAM вместе взятые. Эксперты, которых нет на карте, читаются с накопителя,
  поэтому первый запрос после запуска работает медленнее.
- Vulkan запускался только на RTX 3060, не на картах AMD или Intel.
- На Vulkan одному кернелу внимания требуется около 35 КБ разделяемой памяти рабочей группы (workgroup shared memory).
  На карте с меньшим лимитом это внимание выполняется на CPU.

Качество: совпадение лучшего токена с llama.cpp на 45, 46, 44 и 46 из 48 шагов после промптов длиной 2k, 3.8k, 16k и 32k токенов.
Два запуска llama.cpp одного и того же файла согласуются друг с другом на 40–45 из 48. Скорость — в [BENCHMARKS.md](BENCHMARKS.md).

## GigaChat 4 (37B-A4B Q4_K_M, 23 ГБ)

Файл: [ai-sage/GigaChat4-37B-A4B](https://huggingface.co/ai-sage/GigaChat4-37B-A4B).

```bash
rustingstrata chat --model GigaChat4-37B-A4B-Q4_K_M.gguf
rustingstrata serve --model GigaChat4-37B-A4B-Q4_K_M.gguf --addr 127.0.0.1:8080
```

- `--mtp 1` предсказывает один черновой токен за шаг с помощью MTP-слоя файла. По умолчанию выключен.
- Рассуждения включены по умолчанию и приходят в `reasoning_content`. `--think false` даёт пустой блок `think`. Так же
  работают `"think": false` и `"reasoning_effort": "none"` в запросе.
- На карте AMD (`--backend hip`) ограничивайте кэш экспертов, например `STRATA_DS_GPU_EXPERTS=4`, иначе он переполнит
  карту на 16 ГБ. См. [HIP.md](HIP.md).
- `serve` при загрузке выполняет один незамеряемый prefill на 512 токенов (`warm-up: ... s` в логе), от 10 до 17 с при холодном кэше
  страниц. Запрос, пришедший в это время, ждёт. `STRATA_WARMUP=0` пропускает его, но тогда первый запрос делал prefill на 33 tok/s
  вместо 180–231.

Ограничения:

- Декодирование жадное (greedy).
- Запускался только CUDA (RTX 3060). Путь Vulkan не тестировался.
- Черновики MTP требуют GPU и отсутствия грамматики. В спорных точках вывод с `--mtp 1` может отличаться от запуска без него.
- Модель оценивает каждый предыдущий ключ, поэтому стоимость генерации токена растёт вместе с контекстом.

Качество: совпадение лучшего токена с llama.cpp на 625 из 640 шагов (97.7%). Скорость — в [BENCHMARKS.md](BENCHMARKS.md).

## DeepSeek-V4.1-Flash (IQ2_XXS, 249 ГБ)

```bash
M=DeepSeek-V4.1-Flash-1017-GSQ-RCO-IQ2_XXS-00001-of-00006.gguf
rustingstrata chat     --model $M [--think]
rustingstrata generate --model $M --prompt "The capital of France is" -n 64
rustingstrata serve    --model $M --addr 127.0.0.1:8080 [--api-key K]
```

- Передавайте первый шард. Остальные находятся рядом с ним автоматически.
- Требуется карта CUDA.
- Декодирование жадное (greedy).
- Сумма промпта и ответа ограничена контекстом обучения модели из GGUF (1,048,576). `STRATA_DS_CTX` снижает этот лимит.
  Сверка с llama.cpp проводилась только до промпта длиной 1425 токенов.
- Вызовы инструментов в `serve` реализованы, но на самой модели этот путь не запускался.
- Эксперты, отсутствующие в VRAM, читаются из GGUF, поэтому скорость декодирования зависит от кэша страниц. См.
  [BENCHMARKS.md](BENCHMARKS.md).

## GLM-5.3-Flash (UD-Q2_K_XL, 119 ГБ)

```bash
M=GLM-5.3-Flash-UD-Q2_K_XL-00001-of-00004.gguf
rustingstrata chat     --model $M
rustingstrata generate --model $M --prompt "The capital of France is" -n 64
rustingstrata serve    --model $M --addr 127.0.0.1:8080 [--api-key K]
```

- Передавайте первый шард.
- Требуется карта CUDA. Веса занимают 90% свободной VRAM — около 10 ГБ на карте с 12 ГБ.
- Декодирование жадное (greedy).
- Сумма промпта и ответа ограничена контекстом обучения модели из GGUF (1,048,576). `STRATA_GLM_CTX` снижает лимит.
  KV-кэш растёт вместе с текстом, поэтому реальным ограничением выступает RAM.
- Длинные промпты сверялись с llama.cpp до 3.6k токенов.
- Короткие промпты обходятся дороже в пересчёте на токен. Эксперты читаются с SSD один раз на чанк в 512 токенов.
- Вызовы инструментов работают в `serve`. Слой NextN/MTP не используется.
- Текст рассуждений возвращается в `content` перед `</think>`.

Качество: при подаче 64 собственных токенов llama.cpp на промпт путь GPU выбирает тот же лучший токен на 188 из 192 шагов.
Скорость — в [BENCHMARKS.md](BENCHMARKS.md).

## Hy4-flash (IQ2_S/IQ2_XXS, 85 ГБ)

```bash
M=Hy4-flash-AD-IQ2_S-IQ2_XXS-00001-of-00002.gguf
rustingstrata chat     --model $M
rustingstrata generate --model $M --prompt "The capital of France is" -n 64
rustingstrata serve    --model $M --addr 127.0.0.1:8080 [--api-key K]
```

Передавайте первый шард.

| Флаг или переменная | Назначение |
|---|---|
| `--backend vulkan`, `--backend cuda` | Выбирает GPU-бэкенд. По умолчанию: CUDA при наличии карты и драйвера NVIDIA, иначе Vulkan (AMD, Intel) |
| `--device 0,1` | Распределяет кэш экспертов по нескольким картам |
| `--fixed-experts` | Отправляет каждого эксперта на GPU. Здесь работает медленнее, но даёт одинаковый текст при каждом запуске |
| `STRATA_DS_GPU=0` | Запускает всё на CPU |
| `STRATA_PRELOAD=0` | Отключает фоновую предзагрузку файлов в кэш страниц |

Фоновое чтение запускается только в том случае, если файлы помещаются в RAM с запасом 4 ГиБ.

Ограничения:

- Декодирование жадное (greedy).
- Сумма промпта и ответа ограничена `--ctx`. По умолчанию используется контекст обучения модели или 32768, если он не указан в файле.
- Без `--fixed-experts` жадный текст может различаться от запуска к запуску в спорных точках.
- С этим квантом IQ2 жадный текст может расходиться с llama.cpp. Первый жадный токен совпадает.
- Не замерялись: карты AMD или Intel (путь Vulkan запускался только на RTX 3060), более одной карты и
  машина, в RAM которой помещается вся модель целиком.

Скорость на RTX 3060 12 ГБ с 30 ГБ RAM и Ryzen 5 7600X, `bench --pp 16,128,512 --tg 32 --reps 2`, тёплый кэш страниц:

| Бэкенд | Prefill 16 / 128 / 512 токенов (tok/s) | Decode (tok/s) |
|---|---|---|
| CUDA | 3.0 / 8.7 / 18.1 | 4.3 / 5.1 / 4.5 |
| Vulkan (та же карта) | 1.3 / 8.5 / 13.5 | 2.0 / 3.6 / 3.7 |
| Только CPU (`STRATA_DS_GPU=0`) | 2.5 / 3.0 / 4.1 | 2.4 / 2.2 / 1.7 |

- Промпт на 20 000 токенов (`bench --prompt-file F --pp 20000 --tg 64 --reps 1`, по одному прогону) прошёл prefill со скоростью 11.6 tok/s на
  CUDA и 10.6 tok/s на Vulkan. Последующие 64 токена декодировались со скоростью 3.3 и 1.9 tok/s.
- llama.cpp (CPU-сборка из pull request #32517) декодировала на 0.28 tok/s на той же машине, один прогон.

## Inkling 2 Mini (IQ4_NL, 17.6 ГБ)

```bash
M=Inkling-2-Mini-IQ4_NL.gguf
rustingstrata chat     --model $M
rustingstrata generate --model $M --prompt "The capital of France is" -n 64
rustingstrata serve    --model $M --addr 127.0.0.1:8080 [--api-key K]
```

Кванты от Unsloth из `unsloth/Inkling-2-Mini-GGUF` также загружаются:

- Файлы в каталоге `Mainline_Support` (`inkling2_loop`, эксперты NVFP4).
- Файлы в корне того репозитория (`inkling2`, раскладка тензоров из llama.cpp PR #32695).
- Если файл имеет расширение `.gguf_file`, переименуйте его в `.gguf`, чтобы страница чата отобразила его.

Опции бэкенда и экспертов такие же, как у [Hy4-flash](#hy4-flash-iq2_siq2_xxs-85-гб): `--backend`,
`STRATA_DS_GPU=0` и `--fixed-experts`.

Ограничения:

- Сумма промпта и ответа ограничена `--ctx`. По умолчанию используется контекст обучения модели.
- Ввод изображений через `--mmproj` на эталонной машине не проверялся.
- Без `--fixed-experts` жадный текст может различаться от запуска к запуску в спорных точках.
- Не замерялись: карты AMD или Intel (путь Vulkan запускался только на RTX 3060) и более одной карты.

Качество: совпадение лучшего токена с llama.cpp c622f62 на 24 из 24 шагов на коротком промпте. Отличается не более одного из 48 на
промпте из нескольких сотен токенов — на CPU, CUDA и Vulkan. Скорость приведена в [BENCHMARKS.md](BENCHMARKS.md).

## Переключатели тестирования и настройки

| Имя | Назначение |
|---|---|
| `STRATA_DS_CHUNK` | Чанк промпта в токенах: по умолчанию 1024 для Hy4-flash, Kolibri 1.1 и GigaChat 4, 512 для DeepSeek. Inkling 2: 2048 на одной карте, 512 на нескольких |
| `STRATA_GLM_CHUNK` | Чанк промпта для GLM, по умолчанию 512 |
| `STRATA_G4_CHUNK` | Чанк промпта для Gemma 4, по умолчанию 256. 1 — по одному токену |
| `STRATA_G4_PROF` | `1` выводит время prefill и decode для Gemma 4 |
| `STRATA_DS_PROF` | `1` выводит тайминги prefill |
| `STRATA_DS_CPU_SHARE` | Доля промахнувшихся мимо кэша экспертов, которую берёт на себя CPU. 0 отправляет всех экспертов на GPU |
| `STRATA_FIXED_EXPERTS` | То же, что `--fixed-experts` |
| `STRATA_DS_DEVICE` | `0` выполняет декодируемый токен Inkling 2 на хосте |
| `STRATA_DS_LFU`, `STRATA_DS_NOEVICT` | Политика кэша экспертов. На Hy4-flash измеримых отличий не дало |
| `STRATA_KOL_CPU_ATTN` | `1` оставляет внимание чанка промпта Kolibri 1.1 на CPU |
| `STRATA_GIGA_CPU_ATTN` | `1` выполняет внимание и индексатор GigaChat 4 на CPU |
| `STRATA_Q4K_X8` | `0` отключает 8-строчные CPU-кернелы для экспертов Q4_K и Q6_K |
| `STRATA_NO_PAGEOUT` | `1` сохраняет загруженные эксперты в кэше страниц |
| `STRATA_BENCH_LAYER` | Слой для игнорируемого теста `gemm_expert_throughput` в `tests/kernels.rs` |
| `STRATA_QWEN4_TOKENIZER`, `STRATA_HY4_MODEL`, `STRATA_INKLING2_MODEL` | Файлы для `tests/qwen4_tokenizer.rs`, `tests/hy4_forward.rs` и `tests/inkling2_forward.rs` |
