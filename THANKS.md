# Благодарности (Thanks)

RustingStrata работает на множестве конфигураций железа, на которых изначально не разрабатывался. Это стало возможным только благодаря людям, которые пробовали движок на своих машинах, сообщали о поломках, возвращались для проверки исправлений и часто сами писали фиксы. Спасибо всем!

Если вы помогали проекту, но вашего имени здесь нет — это наше упущение. Откройте issue, и мы добавим вас в список.

## Тестирование и отчёты

- [runningman84](https://github.com/runningman84): протестировал multi-GPU на двух видеокартах AMD (issue #1) и обнаружил, что карты AMD сбрасывают частоты в паузах между слоями при разделении модели.
- [charmoky](https://github.com/charmoky): RX 9070 XT на Vulkan/RADV, где decode поначалу шёл на 0.8 tok/s (issue #3). Возвращался с повторными замерами от сборки к сборке вплоть до v1.2.4.
- [ksergk](https://github.com/ksergk): довёл prefill на промптах до 128K–256K токенов и прислал три очень подробных отчёта: мусорные ID роутинга свыше 128K (issue #25), падение тайлового attention в районе 50K (issue #42) и сервер, продолжавший принимать запросы после отвала GPU (issue #43).
- [fujcam](https://github.com/fujcam): `CUDA_ERROR_ILLEGAL_ADDRESS` на RTX 5090 (issue #34). Прислал три прогона и отчёт `compute-sanitizer`, а в тот же день подтвердил исправление.
- [gitmylo](https://github.com/gitmylo): столкнулся с той же ошибкой на Windows на другой модели (issue #34), что показало воспроизводимость не только на одной машине, и подтвердил фикс на RTX 5070 Ti.
- [Saul5662](https://github.com/Saul5662): медленный decode на файле Orca IQ3_XXS (issue #44). Прошёл через серию тестов, затем нашёл причину и исправил её (см. раздел «Код»).
- [BrightCandle](https://github.com/BrightCandle): 9070 XT на Windows сообщала неверный размер shared memory и не могла загрузить модель (issue #20); протестировано на связке 9070 XT + 3080.
- [dezzezer](https://github.com/dezzezer): CUDA не запускалась на Windows из-за поиска NVRTC под Linux-именем (issue #35). Подтвердил фикс замерами на RTX 3060.
- [xDragon249](https://github.com/xDragon249): ошибка линковки при сборке под Windows (issue #22), предоставил все детали для исправления за один подход.
- [pberenyi](https://github.com/pberenyi): сбой калибровки на Swift-1.5-Qwen3.8-27B (issue #11).
- [hermeticvm](https://github.com/hermeticvm): отчёт по RX 6700 XT / RADV о медленном prefill на 30K Qwen3.6 (issue #10).
- [SugiKi1996](https://github.com/SugiKi1996): обнаружил отказ NVRTC 13.x на Turing (`sm_75`), предложил фикс и замеры RTX 2080 Ti (issue #17).
- [frederikhors](https://github.com/frederikhors): сравнение RTX 3090 с `llama.cpp` на Windows (issue #33) и вопросы по поддержке 3090 и 5090 (issue #21).
- [PericoPa](https://github.com/PericoPa): запросы с `Transfer-Encoding: chunked` получали ответ 400 (issue #48).
- [ShaggyDragon](https://github.com/ShaggyDragon): заметил, что контейнер молча теряет калибровку при выходе и в следующий раз работает медленнее (issue #52).
- [amaranus](https://github.com/amaranus): с `--mmproj` на GPU не загружался ни один эксперт (issue #39).
- [Fort-fog](https://github.com/Fort-fog): полный отчёт по Flint Q8_0 с draft-моделью DFlash2 на RX 7800 XT при контексте 122880 (issue #55).
- [luckydevil13](https://github.com/luckydevil13): бенчмарки на AMD и активное обсуждение поддержки новых моделей.
- [ike287](https://github.com/ike287): обратная связь и запросы новых функций.

## Код (сторонняя база)

- [Niko1221](https://github.com/Niko1221/Strata): the HIP backend's device-side compatibility layer (`src/hip/compat.h`)
  follows the structure and several implementations of Strata's `include/strata/hip_compat/intrinsics.hpp` (MIT).
- [warpfront/hipfire](https://github.com/warpfront/hipfire): the f16 WMMA QSA gather (`attn_prefill_gather_wmma`)
  follows the design of hipfire's `indexed_attention_gathered_wmma_f16_gfx1201` (Apache-2.0).

## Идеи

- [FredWalter](https://github.com/FredWalter): предложил multi-GPU и Qwen3.8-Flash-Next (issue #1), а позже — балансировку разделения модели по скорости каждой карты и ширине PCIe-линка (issues #40, #41). Теперь `calibrate` измеряет это разделение.
- [Darksecond](https://github.com/Darksecond): четыре запроса с двухкарточной машины, все реализованы: `calibrate` с несколькими устройствами (issue #23), тайминги для чтения из `llama-swap` (issue #31), раздельный `--vram-margin` для каждого устройства (issue #32) и MTP на разделённой модели (issue #38).
- [luckydevil13](https://github.com/luckydevil13): поддержка DeepSeek (issue #12).
- [beyondzvincent](https://github.com/beyondzvincent): Gemma 4 26B A4B (issue #19), и [Anc813](https://github.com/Anc813) за подсказку по QAT-файлу модели.
- [david-boles](https://github.com/david-boles): поддержка ввода изображений (issue #29).
- [JackieJK](https://github.com/JackieJK): поддержка файлов TQ1_0 и TQ2_0 (issue #30).
- [Gornist](https://github.com/Gornist): бюджет на размышления и штрафы сэмплирования при запуске coding-агентов через `serve` (issue #45).
- [OneOfOne](https://github.com/OneOfOne): предзагрузка модели в RAM при старте (issue #49), с замерами стоимости холодного старта.
- [ShaggyDragon](https://github.com/ShaggyDragon): удержание самых часто используемых экспертов на одной GPU с измеренным hit rate (issue #53).
- [rocktboy1982](https://github.com/rocktboy1982): подборка заметок об ускорении на одной видеокарте (issue #51).
- [Ocean572](https://github.com/Ocean572): настраиваемый список разрешённых хостов для доступа по локальной сети (issue #13).
- [Bush-cat](https://github.com/Bush-cat): Docker-образ (issue #58).
- [micahlt](https://github.com/micahlt): выгрузка модели при простое сервера (issue #59).
- [KotPrezesOfficial](https://github.com/KotPrezesOfficial): поддержка MCP и опции GUI (issue #18).
- [outbackdingo](https://github.com/outbackdingo): ядра `cuda-oxide` (issue #4).

## Код

- [TheBrutalX](https://github.com/TheBrutalX): весь порт под Tesla V100, более 90 коммитов: CUDA на Volta (`sm_70`), проверка shared memory на Vulkan и первая версия `SUPPORTED_GPUS.md`.
- [ybenyedder](https://github.com/ybenyedder): спекулятивное декодирование EAGLE3 и каскад N-gram (PR #36), фикс округления для AMD wave32-карт (PR #37), а также DFlash, FlashCascade, SenseNova-Loop, внешние draft-модели и q4/q2 KV-кэш (PR #50, слит как #56).
- [yugt](https://github.com/yugt): прогнал RustingStrata на кластере серверных карт и зафиксировал все результаты: A100, A30, L40S и H100 (PR #24, #26), ещё восемь карт (PR #27) и понятное сообщение об ошибке для карт старше Volta (PR #28).
- [bettercallcaleb](https://github.com/bettercallcaleb): загрузчик GGUF отклоняет повреждённые метаданные вместо паники (PR #2), скрывает неполные наборы GGUF-шардов из списка моделей (PR #8) и предварительно квантует гейт DeltaNet перед батчевым GEMM (PR #9).
- [jazir555](https://github.com/jazir555): runtime LoRA-аблитерация без модификации базовых весов (PR #15) и ограничение объёма host RAM (PR #16).
- [Saul5662](https://github.com/Saul5662): целочисленное скалярное произведение IQ4_NL для CPU-экспертов (PR #47), устранившее медленный decode.
- [dinukasal](https://github.com/dinukasal): `presence_penalty`, `frequency_penalty` и DRY, чтобы ответы не зацикливались (PR #54).
- [x-Pepsy](https://github.com/x-Pepsy): CUDA-путь для Turing (`sm_75`) (PR #6).
- [masanork](https://github.com/masanork): Vulkan wave64 для Radeon VII (PR #5).
- [pberenyi](https://github.com/pberenyi): улучшения сервера для `strata serve` (PR #14).
- [FFAX-max](https://github.com/FFAX-max): описал в документации, как сохранять результаты калибровки в контейнере (PR #57).

## Упаковка

- [Crandel](https://github.com/Crandel): создал и сопровождает AUR-пакет [rustingstrata-bin](https://aur.archlinux.org/packages/rustingstrata-bin) (issue #46).

## Reddit

- [gcavalcante8808](https://github.com/gcavalcante8808): самый первый помощник проекта. Провёл множество бенчмарков и написал отчёты по видеокартам AMD — огромный вклад!
