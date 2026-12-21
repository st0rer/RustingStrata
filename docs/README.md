# Документация

Установка, быстрый старт и ключевые результаты — в корневом [README](../README.md).

## Руководства

- [XEON_CMP50_QWEN_TUNING.md](XEON_CMP50_QWEN_TUNING.md): глубокая настройка под Intel Xeon E5-2696 v3 + 128 ГБ DDR3-1866 4Rx4 ECC + CMP 50HX 20 ГБ (Turing `sm_75` + PCIe Gen2 x16) под Linux для `Qwen3.8-Flash-Next` (`32K/128K/256K` 100% в VRAM) и `Qwen4-35B-A3B`.
- [INKLING2_DSPARK_TUNING.md](INKLING2_DSPARK_TUNING.md): настройка и тюнинг Inkling 2 / DSpark на GPU и CPU.
- [USAGE.md](USAGE.md): все команды и флаги, веб-чат, API сервера, кэширование промптов, работа с несколькими GPU.
- [MODELS.md](MODELS.md): поддерживаемые модели, типы GGUF и заметки по каждой модели.
- [HOSTING.md](HOSTING.md): запуск сервера для других пользователей (ключи доступа, TLS, systemd, журнал использования).
- [CALIBRATION.md](CALIBRATION.md): `rustingstrata calibrate` и формат файла калибровки.
- [VISION.md](VISION.md): ввод изображений.
- [LORA.md](LORA.md): адаптеры LoRA и аблитерации.
- [SUPPORTED_GPUS.md](SUPPORTED_GPUS.md): все видеокарты, проверенные на данный момент.
- [AMD.md](AMD.md): известные проблемы AMD и что прикладывать к баг-репорту.
- [HIP.md](HIP.md): бэкенд HIP (ROCm) для карт AMD.
- [DEEPSEEK_L40S.md](DEEPSEEK_L40S.md): настройки для DeepSeek-V4.1 на 2× L40S (на самой машине пока не измерялись).

## История бенчмарков

- [BENCHMARKS.md](BENCHMARKS.md): сравнение каждой модели с `llama.cpp` и другими движками там, где замерялось.

Сырые результаты отдельных прогонов:

- [baseline.md](baseline.md): базовый замер `llama.cpp` и перебор `--n-cpu-moe` на RTX 3060.
- [m2-results.md](m2-results.md): прямой проход на GPU и паритет.
- [m4-results.md](m4-results.md): чанковый prefill.
- [m6-results.md](m6-results.md): контрольный прогон v1.0 против `llama.cpp`.
- [V100-results.md](V100-results.md): паритет и бенчмарки на V100, сформированные скриптом `tools/bench_v100.sh`.
- [datacenter-nvidia-results.md](datacenter-nvidia-results.md): тестовые прогоны и бенчмарки на A100, A30, L40S и H100.
- [qwen4-long-context-results.md](qwen4-long-context-results.md): замер от сообщества — Qwen4-35B-A3B с tool calls и кодом от 64K до 512K контекста на RTX 4070 Ti 12 ГБ.
