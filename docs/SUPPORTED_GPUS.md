# Поддерживаемые GPU

Найдите свою видеокарту в первой таблице. «Протестировано» означает, что движок запускали на этой карте. «Компилируется» означает, что код собирается под данную архитектуру, но на реальном устройстве ещё не запускался.

Настройка AMD описана в [AMD.md](AMD.md). Экспериментальный бэкенд HIP (поднят на RX 9070 XT) описан в [HIP.md](HIP.md).

## Протестировано

| GPU | Архитектура | Бэкенд | Статус | Кем протестировано | Примечания |
| --- | --- | --- | --- | --- | --- |
| NVIDIA RTX 3060 12 GB | Ampere, sm_86 | CUDA | Эталон, проходят все тесты | мейнтейнер | INT8 tensor-core GEMM. |
| NVIDIA RTX 3060 12 GB | Ampere, sm_86 | Vulkan | Проходят все тесты | мейнтейнер | Prefill медленнее CUDA. |
| NVIDIA Tesla V100-SXM2 32 GB | Volta, sm_70 | CUDA | Работает, измерен паритет | TheBrutalX | Нужен CUDA 12.x NVRTC (CUDA 13 удалила sm_70). См. [V100-results.md](V100-results.md). |
| NVIDIA Tesla V100-SXM2 32 GB | Volta, sm_70 | Vulkan | Работает, измерен паритет | TheBrutalX | Нет кооперативных матриц. Тесты ядер запускать с `STRATA_VK_F16_TRUNC=1`. |
| AMD Radeon VII (Vega 20) | GCN5, wave64 | Vulkan | Работает | masanork (PR #5) | RADV Mesa 26.0.8. См. [AMD.md](AMD.md). |
| AMD Radeon RX 9070 XT | RDNA 4 | Vulkan | Работает, известные проблемы | отчёты пользователей | Linux (RADV) и Windows (драйвер AMD). Детали и что присылать — в [AMD.md](AMD.md). |
| NVIDIA Turing | Turing, sm_75 | CUDA | Работает | x-Pepsy (PR #6) | Конкретная модель GPU в PR не указана. |
| NVIDIA CMP 50HX 20 GB (`cmp50 unlock`) | Turing, sm_75 (TU102) | CUDA | Целевая конфигурация форка | st0rer | Разблокированный compute + PCIe Gen2 x16. См. [XEON_CMP50_QWEN_TUNING.md](XEON_CMP50_QWEN_TUNING.md) и [INKLING2_DSPARK_TUNING.md](INKLING2_DSPARK_TUNING.md). |
| NVIDIA GeForce GTX 1660 SUPER 6 GB | Turing, sm_75 (TU116, без тензорных ядер) | CUDA | Работает | PedroRossi | MTP 1-4 здесь медленнее, чем без них. |
| NVIDIA GeForce GTX 1660 SUPER 6 GB | Turing, sm_75 (TU116) | Vulkan | Работает | PedroRossi | Нет кооперативных матриц. |
| NVIDIA GeForce GTX 1650 Max-Q 4 GB | Turing, sm_75 (TU117, без тензорных ядер) | CUDA | Работает, измерен паритет | keylimesoda | |
| NVIDIA A100-SXM4 80 GB | Ampere, sm_80 | CUDA | Проходят все тесты | yugt | См. [datacenter-nvidia-results.md](datacenter-nvidia-results.md). |
| NVIDIA A100-SXM4 80 GB | Ampere, sm_80 | Vulkan | Проходят все тесты с `--test-threads=1`; при параллельном запуске возможен завис в `vkDestroyDevice` ([подробности](datacenter-nvidia-results.md#2026-11-10-зависание-параллельных-тестов-в-vkdestroydevice-на-этом-драйвере)) | yugt | |
| NVIDIA A30 24 GB | Ampere, sm_80 | CUDA | Проходят все тесты | yugt | |
| NVIDIA A30 24 GB | Ampere, sm_80 | Vulkan | Проходят все тесты с `--test-threads=1`; при параллельном запуске возможен завис в `vkDestroyDevice` ([подробности](datacenter-nvidia-results.md#2026-11-10-зависание-параллельных-тестов-в-vkdestroydevice-на-этом-драйвере)) | yugt | |
| NVIDIA L40S 48 GB | Ada, sm_89 | CUDA | Проходят все тесты | yugt | |
| NVIDIA L40S 48 GB | Ada, sm_89 | Vulkan | Проходят все тесты | yugt | |
| NVIDIA H100 NVL 94 GB, H100 80 GB | Hopper, sm_90 | CUDA | Проходят все тесты | yugt | |
| NVIDIA H100 NVL 94 GB, H100 80 GB | Hopper, sm_90 | Vulkan | Проходят все тесты | yugt | |

Протестированные карты Ampere, Ada и Hopper поддерживают кооперативные матрицы (`f16` и `int8`) на Vulkan.

## Измеренная скорость

`rustingstrata bench` на `Qwen3.6-35B-A3B-UD-Q2_K_XL.gguf`. Сравнивайте числа только внутри одной строки. Остальные таблицы — в [BENCHMARKS.md](BENCHMARKS.md).

| GPU | Бэкенд | Prefill, pp 4096 (tok/s) | Decode (tok/s) | После калибровки: decode (tok/s) | В том же замере `--mtp 0` |
| --- | --- | --- | --- | --- | --- |
| RTX 3060 12 GB | CUDA | ~1570 | ~108 | | |
| Tesla V100-SXM2 32 GB | CUDA | pp 512: 836 | 116 | | |
| Tesla V100-SXM2 32 GB | Vulkan | ~1400 | ~110 | | |
| A100-SXM4 80 GB | CUDA | 6203 | 174 | 280 с MTP 1 | 174 |
| A100-SXM4 80 GB | Vulkan | 5589 | 132 | 234 с MTP 2 | 118 |
| A30 24 GB | CUDA | 3544 | 132 | 193 с MTP 1 | 132 |
| A30 24 GB | Vulkan | 3326 | 104 | 162 с MTP 2 | 108 |
| L40S 48 GB | CUDA | 9030 | 213 | 407 с MTP 2 | 214 |
| L40S 48 GB | Vulkan | 8571 | 185 | 317 с MTP 2 | 197 |
| H100 NVL 94 GB | CUDA | 9131 | 246 | 498 с MTP 2 (H100 80 GB) | 265 |
| H100 NVL 94 GB | Vulkan | 6428 | 192 | 363 с MTP 2 (H100 80 GB) | 216 |

- RTX 3060: MTP включён, ~99% чтений экспертов попадают в кэш GPU.
- V100 CUDA: первичный замер запуска.
- A100 CUDA: MTP выключен, вся модель в VRAM.

### GTX 1660 SUPER 6 GB

`bench --prompt-file` на реальном тексте (проза и код), pp 4096 / 16384, частоты GPU зафиксированы на 1200 МГц. CUDA: MTP выключен, `--ctx 32768`, в видеопамяти 2 494 из 10 240 экспертов, драйвер 550.163.01, NVRTC 12.4.

| Бэкенд | Путь | Prefill | Decode |
| --- | --- | --- | --- |
| CUDA | `MMA_FMA` (по умолчанию) | 214 / 162 tok/s | 50.0 / 44.2 tok/s |
| CUDA | `m16n8k8` | 103 / 88 tok/s | 50.0 / 44.2 tok/s |
| Vulkan | `_dp` ядра | 274 / 188 tok/s | 38.0 / 33.6 tok/s |

### GTX 1650 Max-Q 4 GB

`Qwen3.6-35B-A3B-UD-Q4_K_XL.gguf`, `--ctx 131072 --kv q4 --mtp 0`, реальный промпт из кода и документации, CUDA. TDP 35 Вт, 29 из 10 240 экспертов в видеопамяти, драйвер 620.70.06, NVRTC 13.4.

| Путь | Prefill, pp 4096 / 16384 / 32768 |
| --- | --- |
| `MMA_FMA` с `__dp4a` int8 GEMM (по умолчанию) | 420.1 / 332.7 / 254.9 tok/s |
| f16 `MMA_FMA` | 191.5 / 149.1 / 115.4 tok/s |
| `m16n8k8` | 113.1 / 95.7 tok/s |

Decode: 17.9 / 17.4 / 16.3 tok/s.

## Компилируется, не запускалось

| Класс GPU | Архитектура | Бэкенд | Что проверено |
| --- | --- | --- | --- |
| Turing | sm_75 | CUDA | `cargo test` компилирует весь исходник через NVRTC для `sm_75`, с `MMA_FMA` и без него. |
| Volta | sm_70 | CUDA | То же через NVRTC 12.x. Пропускается на CUDA 13. |

## Не поддерживается

| GPU | Причина |
| --- | --- |
| Intel Arc | Драйвер Vulkan на ряде сборок не имеет `shaderFloat64`. |
| NVIDIA Pascal и старше (CUDA) | Нет тензорных ядер. Используйте `--backend vulkan`; не тестировалось. |
| GPU без Vulkan 1.3 и размера подгруппы 32 или 64 | Бэкенду Vulkan необходимы оба требования. |

## Уровни архитектур (CUDA)

| Архитектура | Матричное умножение | Int8 GEMM | Асинхронная копия | Shared memory на блок |
| --- | --- | --- | --- | --- |
| sm_80 и новее | `mma.m16n8k16` | да | `cp.async` | 100 КБ и более |
| sm_75 с тензорными ядрами | `mma.m16n8k8` (два шага на k16) | `m8n8k16` (`turing_i8`) | через регистры | 64 КБ |
| sm_75 без тензорных ядер (TU116/TU117) | `MMA_FMA`, + `fma.rn.f16x2` в prefill attention | `__dp4a` (включая IQ2_XS и IQ2_S) | через регистры | 64 КБ |
| sm_70 | `mma.m8n8k4` (`GEMM_TC`), либо FMA на CUDA-ядрах при `STRATA_GEMM_FMA=1` | нет | через регистры | 96 КБ opt-in |

Карты TU116/TU117: серия GTX 16, MX450/MX550, T400–T2000 и CMP 30HX.

| Переменная | Назначение |
| --- | --- |
| `STRATA_GEMM_FMA=1` | Выбирает путь `MMA_FMA` на любой карте `sm_75`. |
| `STRATA_NO_DP4A=1` | Оставляет `f16` GEMM вместо INT8/`dp4a`. |
| `STRATA_GEMM_TC=1` | Сохраняет `m16n8k8`. |

## Добавление вашей GPU

Откройте issue или PR со строкой в таблицу. Пожалуйста, приложите:

1. Первые строки вывода с `STRATA_VERBOSE=1` (`cuda device ...` или `vulkan: ...`) — они содержат имя GPU, драйвер и возможности.
2. Имя файла модели и вывод команды:

   ```bash
   rustingstrata bench --model <gguf> --gpu --pp 512,4096 --tg 128 --reps 3
   ```

3. Результат `cargo test --release` или список упавших тестов. Для Vulkan также: `rustingstrata check --backend vulkan --model <gguf>`.
4. Точный текст ошибки, если что-то завершилось сбоем.

Отмечайте статус «Протестировано» только для тех карт, на которых запускали движок лично.
