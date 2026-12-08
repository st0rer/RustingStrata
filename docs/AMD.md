# AMD GPU

Видеокарты AMD работают через Vulkan или HIP. Если флаг `--backend` не указан, на машине без CUDA по умолчанию используется Vulkan.

| Бэкенд | Флаги | Требования |
|---|---|---|
| Vulkan | `--gpu --backend vulkan` | Драйвер Vulkan 1.3, размер подгруппы 32 или фиксированный размер подгруппы 64 |
| HIP (экспериментальный) | `--gpu --backend hip` | ROCm и карта RDNA. См. [HIP.md](HIP.md). |

На встроенном GPU (Strix Halo) HIP с `STRATA_MAP_EXPERTS=1` выполняет prefill примерно на 25% быстрее, тогда как Vulkan декодирует быстрее (44 против 39 tok/s на Qwen4), но блокирует экспертов в RAM, чего HIP не делает. См. [Интегрированные GPU](HIP.md#интегрированные-gpu).

Работа Vulkan на AMD известна только по отчётам пользователей: RX 9070 XT в Linux с RADV и в Windows с драйвером AMD. Путь wave64 тестировался на Radeon VII (Vega 20) с RADV Mesa 26.0.8. Возможны проблемы. Протестированные карты перечислены в [SUPPORTED_GPUS.md](SUPPORTED_GPUS.md). Бенчмарки в README сняты на NVIDIA RTX 3060.

`--chunk 0` выполняет prefill по одному токену. Это медленнее, но в пограничных случаях при близких логитах результат ближе к эталонному расчёту на CPU.

## Что сообщает драйвер

`STRATA_VERBOSE=1` выводит одну строку с возможностями драйвера:

```
vulkan: AMD Radeon RX 9070 XT (radv Mesa 26.2.5), device-coherent memory yes, cooperative matrix f16 yes int8 no, conditional rendering yes
```

- `device-coherent memory` должен быть `yes`, если не все эксперты помещаются в VRAM.
- `cooperative matrix` ускоряет prefill. Значение `int8 no` нормально для RDNA.
- `conditional rendering`: при значении `no` медленный CPU-воркер экспертов приводит к ошибке.

Текущие сборки добавляют в эту строку `int8 dot product` и `maxComputeSharedMemorySize`.

## Известные проблемы

| Симптом | Что делать |
|---|---|
| Медленный decode с экспертами на CPU и сотни `worker stalls` в конце прогона | Проверьте наличие предупреждения `no VK_AMD_device_coherent_memory` при запуске. Несколько задержек на загруженном CPU — это нормально. |
| Сброс GPU во время длинного prefill | Уменьшите `STRATA_VK_ATTN_BUDGET` вдвое или снизьте `--chunk`. Драйвер amdgpu сбрасывает задачу, выполняющуюся дольше 10 s. |
| `the forward pass produced NaN or infinite logits` | Повторите запуск с `STRATA_NAN_TRACE=1` и приложите вывод. Встречалось один раз на Qwen3-Next 80B при промпте 15K. |
| Разделение между двумя картами (`--device 0,1`) работает медленнее ожидаемого | amdgpu сбрасывает частоты ожидающей карты. Команда ниже в одном из отчётов подняла скорость decode с 44 до 57 tok/s. |
| Ошибка загрузки из-за нехватки VRAM | Уменьшите `--ctx`, используйте `--kv q8` или уменьшите `--chunk`. |

```bash
# "device-coherent memory no": отправьте этот вывод
vulkaninfo | grep -i coherent
# две карты: от root, для каждой карты ("auto" возвращает настройку по умолчанию)
echo high > /sys/class/drm/cardN/device/power_dpm_force_performance_level
```

## Переключатели для тестирования

Переменные окружения. Если одна из них устраняет проблему, укажите в issue, какая именно.

| Переменная | Что делает |
|---|---|
| `STRATA_VK_NO_COOP` | Отключает cooperative matrices. |
| `STRATA_VK_ATTN_BUDGET=N` | Число пар query-key для внимания на этапе prefill за один submit. По умолчанию 268435456 с cooperative matrices и 33554432 без них. `0` отключает разбиение. |
| `STRATA_VK_DP_OLD` | Старый резервный путь prefill-внимания по одному query вместо тайлового. |
| `STRATA_VK_NO_COND` | Отключает conditional rendering. |
| `STRATA_VK_DP4=0` или `1` | Float GEMM (`0`) или int8 dot-product GEMM (`1`) на карте без int8 cooperative matrices. |
| `STRATA_VK_NO_TQ` | Отключает отдельную очередь передачи (transfer queue) для загрузки экспертов. |
| `STRATA_VK_PRIORITY=low` | Запускает очередь вычислений с низким приоритетом, чтобы рабочий стол на том же GPU оставался плавным (также работают `medium`, `high`). Требуется драйвер с поддержкой приоритетов очередей. |
| `STRATA_VK_SMEM_LIMIT=49152` | Задаёт для устройства указанный лимит разделяемой памяти рабочей группы. |
| `radv_device_coherent_memory=false` | Отменяет параметр RADV, выставляемый RustingStrata. Без него RADV скрывает device-coherent memory на RDNA4 (RX 9000). |

- Карта без cooperative matrices (RDNA2 и старше) выводит `prefill attention: tiled`.
- `STRATA_VK_DP4` по умолчанию использует int8, если карта аппаратно поддерживает int8 dot products, и всегда — на RADV. Vega 10 (gfx900) на проприетарном драйвере AMD выбирает float GEMM, который там примерно в 11x быстрее. На RADV карта Vega 64 зависала в длинных агентских запусках при использовании float GEMM.
- `STRATA_VK_SMEM_LIMIT`: проприетарный драйвер AMD сообщает 32768 на RX 9070 XT, хотя у карты 64 KB. RustingStrata сам поднимает это значение до 49152. Никогда не устанавливайте его выше реального объёма памяти карты.

## Что приложить к issue

- Модель GPU, ОС, драйвер и его версию (версию Mesa в Linux).
- Вывод команды `vulkaninfo --summary`.
- Полный вывод команды, завершившейся с ошибкой, включая первую строку `vulkan:`.
- Если decode работает медленно, вывод следующей команды на той же модели:

```bash
rustingstrata bench --model <file> --gpu --backend vulkan --pp 1024 --tg 128
```
