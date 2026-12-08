# Адаптеры LoRA

Флаг `--lora` применяет GGUF-адаптер LoRA при загрузке модели без изменения базового GGUF-файла. Основной сценарий применения — аблитерация (адаптер, убирающий направление отказа от ответа).

Функция добавлена участником [@jazir555](https://github.com/jazir555) в [#15](https://github.com/RustingStudio/RustingStrata/pull/15).

## Использование

```bash
rustingstrata generate --model MODEL.gguf --lora ADAPTER.gguf --prompt "..." -n 50
rustingstrata serve --model MODEL.gguf --lora ADAPTER.gguf:0.8 --ctx 32768
```

| Флаг | По умолчанию | Назначение |
|---|---|---|
| `--lora PATH[:SCALE]` | масштаб `1.0` | Путь к адаптеру и его сила. Можно указывать несколько — адаптеры суммируются. |

- Работает на CPU и GPU (CUDA и Vulkan) в командах `generate`, `chat`, `serve`, `bench`, `perplexity` и `score`. `calibrate` принимает флаг и игнорирует его.
- Windows-пути с буквой диска (`C:\adapters\a.gguf`) корректно работают как со scale, так и без него.
- Адаптеры поддерживаются только моделями семейства Qwen: `qwen3`, `qwen3moe`, `qwen3next`, `qwen35`, `qwen35moe`, `qwen4exp`. Для `deepseek41`, `glm5-next` и `gemma4` `--lora` не применяется.

## Формат адаптера

Формат скрипта `convert_lora_to_gguf.py` из `llama.cpp`: пары тензоров `NAME.lora_a` и `NAME.lora_b` для каждого целевого тензора `NAME`, а также опциональный `adapter.lora.alpha`. Адаптер должен быть собран строго для той же базовой модели.

```
W' = W + m * B * A      m = scale * alpha / rank, либо scale, если в адаптере нет alpha
```

Следующие строки в `stderr` означают, что целевой тензор был пропущен:

```
lora: target NAME not found, skipping
lora: target NAME is RxC, adapter is RxC; skipping
lora: target NAME has N experts, expected 1; skipping
```

Последняя строка относится к экспертным тензорам, отличным от `blk.N.ffn_down_exps.weight`, которые не поддерживаются; для `ffn_down_exps` один срез применяется ко всем экспертам.

## Стоимость и ограничения

- При `--fast-cpu` адаптер почти не снижает скорость: 8.7 tok/s против 8.5 tok/s без него (Ternary Bonsai 2B, адаптер rank-1 на 48 тензорах, i5-8365U).
- На CUDA часть по экспертам (`ffn_down_exps`) выполняется прямо на GPU, поэтому prefill и decode идут по стандартному быстрому пути. На Vulkan, а также на файлах с ротированными экспертами адаптер переводит prefill в по-токенный режим и замедляет decode (MTP-черновики при этом продолжают работать).
- Без `--fast-cpu` цели вроде `attn_output`, `ssm_out`, `ple_value` и `ffn_down_shexp` хранятся в F32 в host RAM и учитываются в `--max-ram`. При загрузке выводится число тензоров и объём в МБ; при нехватке памяти загрузка прерывается с ошибкой. Адаптер на все проекции плотной 27B-модели занимает около 100 ГБ.
- Вывод модели с адаптером отдельно не сверялся по паритету с `llama.cpp`.
