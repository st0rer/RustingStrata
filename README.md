# RustingStrata

[![Reviewed by Aletheore](https://img.shields.io/badge/Reviewed%20by-Aletheore-16140F)](https://aletheore.com)

RustingStrata — это движок инференса GGUF-моделей на чистом Rust, созданный для MoE-моделей, которые не помещаются в VRAM. Эксперты, не поместившиеся в видеопамять, выполняются на CPU одновременно с работой GPU. Работает на CUDA и Vulkan без этапа сборки C++ и без ggml, включает встроенный веб-чат и OpenAI/Anthropic-совместимый сервер.

Форк [`st0rer/RustingStrata`](https://github.com/st0rer/RustingStrata) дополнительно оптимизирован под NVIDIA CMP 50HX 20 ГБ (Turing `sm_75`, `turing_i8` INT8 Tensor Cores + `lop3.b32` + Marlin `f16x2` KV + разблокированный PCIe Gen2 x16), Intel Xeon E5-2696 v3 (18C/36T Haswell AVX2/FMA, 4-канальная DDR3-1866 4Rx4, планировщик `WorkLane`, `dot2_*`, `rows_x8` prefill, `FTZ/DAZ`), динамический solo-MTP под `--parallel`, `value`-вытеснение `--cache-ram` с `LockedBytes` и спекулятивный режим с `grammar`/`logit_bias`, CachyOS Linux (`MADV_POPULATE_READ`, 2 МБ THP, изоляция Core 0), а также модели **Qwen 4**, **Qwen Flash Next** и **Inkling 2**.

Поддерживаемые модели: Qwen3, Qwen3-Next, Qwen3.5/3.6, Qwen3.8-Flash-Next, Qwen4-35B-A3B, Recursive Flint, Gemma 4, DeepSeek-V4.1-Flash, GLM-5.3-Flash, Hy4-flash, Inkling 2 Mini, Kolibri 1.1, GigaChat 4 и Ternary Bonsai 2. Поддерживаемые типы GGUF и заметки по каждой модели описаны в [docs/MODELS.md](docs/MODELS.md).

Версия 1.7.0.

## Результаты производительности

Qwen3.6-35B-A3B на RTX 3060 12 ГБ (Ryzen 5 7600X, 32 ГБ RAM), CUDA, greedy, в сравнении с `llama.cpp`, настроенным под тот же файл. Ни один из файлов целиком не помещается в VRAM.

| | RustingStrata | llama.cpp |
|---|---|---|
| UD-Q5_K_M (25.2 GiB), генерация (decode) после 4K-промпта | **80.5 tok/s** | 64.4 |
| UD-Q5_K_M, обработка (prefill) 4K-промпта | **1530 tok/s** | 1118-1122 |
| UD-Q2_K_XL (11.7 GiB), генерация (decode) после 4K-промпта | **113.4 tok/s** | 66.5 |
| UD-Q2_K_XL, обработка (prefill) 4K-промпта | 2216 tok/s | ~2236 |

### Многопользовательский режим

`serve --parallel N` декодирует запросы одновременно в одном батчевом проходе (CUDA). В таблице показана суммарная скорость генерации (`tok/s`) на той же машине. Нагрузочный скрипт — `tools/loadtest.py`: N потоковых чатов одновременно, по 128 токенов ответа, greedy.

| Клиенты | Qwen3-4B, RustingStrata (Q4_K_M) | Qwen3-4B, vLLM 0.33 (bf16) | Qwen3.6-35B-A3B UD-Q5_K_M, RustingStrata |
|---:|---:|---:|---:|
| 1 | 91.3 | 36.7 | 49.0 |
| 4 | 228.1 | 139.9 | 88.9 |
| 16 | 799.0 | 520.1 | 100.7 |
| 64 | 1698 | 1688-1765 | 129.3 |

- vLLM использует веса `bf16`, а RustingStrata — `Q4_K_M`, поэтому столбцы для Qwen3-4B не являются прямым сравнением при равной квантизации.
- MoE-файл размером 27 ГБ не помещается на карту с 12 ГБ памяти, поэтому vLLM на нём не запускался.
- Показатели в столбце MoE колеблются примерно на 30% между запусками на этой машине.

Методика тестирования, результаты Vulkan, остальные модели и проверки качества приведены в [docs/BENCHMARKS.md](docs/BENCHMARKS.md).

## Установка

```powershell
# Windows: устанавливает в %LOCALAPPDATA%\Programs\RustingStrata, добавляет в PATH и создаёт ярлык в меню «Пуск»
irm https://raw.githubusercontent.com/RustingStudio/RustingStrata/main/install.ps1 | iex
```

```bash
# Linux x86_64: устанавливает в ~/.local/bin
curl -fsSL https://raw.githubusercontent.com/RustingStudio/RustingStrata/main/install.sh | sh

# Arch Linux / CachyOS (AUR)
yay -S rustingstrata-bin

# Сборка из исходников (Rust 2024 edition; на Windows сначала установите Visual Studio C++ Build Tools)
cargo build --release    # бинарник: target/release/rustingstrata
```

Готовые бинарные файлы также доступны на [странице релизов](https://github.com/RustingStudio/RustingStrata/releases).

`rustingstrata update` заменяет бинарник на новейший релиз. `rustingstrata update --check` только проверяет наличие обновления, а `serve` при старте выводит уведомление, если вышла новая версия. Бинарник из пакетного менеджера (пакет AUR) обновляется через тот же пакетный менеджер.

### Требования к GPU

Флаг `--gpu` выбирает CUDA, если она загружается, иначе Vulkan. Флаги `--backend cuda`, `--backend vulkan` и `--backend hip` задают бэкенд явно.

| Бэкенд | Требования |
|---|---|
| CUDA | Драйвер NVIDIA с библиотекой CUDA NVRTC. Volta (`sm_70`), Turing (`sm_75`), Ampere и новее (`sm_80+`). |
| Vulkan | Драйвер Vulkan 1.3 с `shaderFloat64`, `int8`/`16`/`64` и размером подгруппы 32 или фиксированным 64. |
| HIP | Среда ROCm с `hiprtc` (`libamdhip64.so`, `libhiprtc.so`). Экспериментально: см. [docs/HIP.md](docs/HIP.md). |

- Первый запуск CUDA компилирует ядра (~15 с) и кэширует их. HIP при первом запуске компилирует под целевую архитектуру `gfx` видеокарты.
- CUDA 13 прекратила поддержку Volta, поэтому для V100 нужен тулкит 12.x. Карты Pascal и старше работают через Vulkan.
- NVRTC ищется по имени: `libnvrtc.so`, либо `nvrtc64_130_0.dll` / `nvrtc64_120_0.dll` на Windows (в `PATH` или в `%CUDA_PATH%\bin`). `STRATA_NVRTC` задаёт путь к другому файлу. Без NVRTC движок переключается на Vulkan.
- Драйвер Vulkan без одной из требуемых возможностей отклоняется при запуске с перечнем недостающих расширений.
- Пользователи также запускают Inkling 2 Mini на Intel Arc B580 через Vulkan.

Полный список протестированных видеокарт находится в [docs/SUPPORTED_GPUS.md](docs/SUPPORTED_GPUS.md).

### Удаление

Удалите бинарник и каталоги данных. Каталог моделей может занимать много места — оставьте его, если файлы используют другие программы.

```bash
rm ~/.local/bin/rustingstrata           # AUR: yay -R rustingstrata-bin
rm -r ~/.cache/rusting_strata           # ядра, калибровка, профили экспертов
rm -r ~/.local/share/rusting_strata     # загруженные модели, статистика использования
```

Windows (PowerShell):

```powershell
Remove-Item -Recurse "$env:LOCALAPPDATA\Programs\RustingStrata", "$env:LOCALAPPDATA\rusting_strata"
Remove-Item "$([Environment]::GetFolderPath('Programs'))\RustingStrata.lnk"
$d = "$env:LOCALAPPDATA\Programs\RustingStrata"
[Environment]::SetEnvironmentVariable('Path', ((([Environment]::GetEnvironmentVariable('Path','User')) -split ';') -ne $d) -join ';', 'User')
```

`XDG_CACHE_HOME`, `XDG_DATA_HOME` и `--models-dir` меняют расположение этих папок: удаляйте их по указанным путям. Модели, найденные веб-чатом в кэше Hugging Face или `llama.cpp`, остаются там же.

## Быстрый старт

Запустите `rustingstrata` без аргументов или откройте `rustingstrata.exe` на Windows. Движок поднимет сервер на `http://127.0.0.1:8080` и откроет страницу чата. Веб-чат умеет скачивать модели с Hugging Face и переключаться между моделями в вашем каталоге.

Любое приложение с поддержкой OpenAI-совместимого API может подключаться к `http://127.0.0.1:8080/v1` (Open WebUI, Jan, SillyTavern, редакторы кода).

`rustingstrata interface` задаёт несколько вопросов в терминале, выводит собранную команду и запускает её.

Запуск с флагами:

```bash
M=path/to/model.gguf

rustingstrata serve --gpu --open               # страница чата; умеет загружать модели
rustingstrata calibrate --model $M --dry-run   # предпросмотр того, что будет замерять calibrate
rustingstrata calibrate --model $M             # один раз для модели и машины: подбор быстрейших настроек
rustingstrata chat --model $M --gpu            # --think false отключает размышления, --temp 0.7 задаёт сэмплирование
rustingstrata generate --model $M --gpu --prompt "Write a haiku about rivers." -n 128
rustingstrata serve --model $M --gpu --addr 127.0.0.1:8080
rustingstrata serve --model $M --gpu --pretty --graph --status-interval 250ms   # живые метрики и графики скорости
rustingstrata bench --model $M --gpu --pp 512,4096 --tg 128
```

Без `--gpu` модель работает на эталонном CPU-пути, который медленный и предназначен для проверки корректности. На машине без подходящего GPU используйте `--fast-cpu`. Модели DeepSeek, GLM, Hy4 и Inkling 2 открывают GPU автоматически.

## Документация

- [XEON_CMP50_QWEN_TUNING.md](docs/XEON_CMP50_QWEN_TUNING.md): подробный гайд по настройке под **Xeon E5-2696 v3 + 128 ГБ DDR3-1866 4Rx4 + CMP 50HX 20 ГБ (unlock + PCIe Gen2 x16)** и **CachyOS Linux** для Qwen 4 / Qwen Flash Next.
- [USAGE.md](docs/USAGE.md): все команды и флаги, страница чата, API сервера, кэширование промптов, несколько GPU.
- [MODELS.md](docs/MODELS.md): поддерживаемые модели, типы GGUF и заметки по каждой архитектуре.
- [HOSTING.md](docs/HOSTING.md): запуск сервера для нескольких пользователей (ключи, TLS, systemd, журнал использования).
- [CALIBRATION.md](docs/CALIBRATION.md): `rustingstrata calibrate` и формат файла калибровки.
- [BENCHMARKS.md](docs/BENCHMARKS.md): сравнение каждой модели с `llama.cpp`. Старые замеры — в [истории бенчмарков](docs/README.md#история-бенчмарков).
- [SUPPORTED_GPUS.md](docs/SUPPORTED_GPUS.md), [AMD.md](docs/AMD.md), [HIP.md](docs/HIP.md): проверенные GPU, заметки по AMD и бэкенд HIP.
- [VISION.md](docs/VISION.md): обработка изображений. [LORA.md](docs/LORA.md): адаптеры LoRA.
- [ROADMAP.md](ROADMAP.md): планы развития. Идеи от пользователей приветствуются.

## Разработка

```bash
cargo build --release
cargo test --release      # GPU-тестам нужна модель: STRATA_MODEL=path/to/model.gguf
python -I tools/parity.py $M --extra "--gpu" --tag gpu   # сверка с llama.cpp (нужен llama-server)
```

CI выполняет только сборку, поэтому запускайте тесты перед отправкой pull request.

CLI описан в `src/main.rs`, HTTP-сервер — в `src/serve.rs`, эталонный проход на CPU — в `src/model.rs`, а проход на GPU — в `src/gpu_model.rs`. GPU-бэкенды находятся в `src/cuda/`, `src/vulkan/` и `src/hip/`.

## Лицензия

RustingStrata распространяется под лицензией [RustingStrata License 1.0](LICENSE.md). Вы можете использовать, модифицировать и распространять движок, в том числе в коммерческих сервисах, при условии сохранения лицензии и указания Василия Трефилова (Vasyl Trefilov) как оригинального автора. Продавать сам RustingStrata запрещено.
