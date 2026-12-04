# Efficient attention comparison — расширенный исследовательский протокол

Новые эксперименты находятся в `attention_lab/`. Исходные скрипты, чекпойнты, архив MQAR и исторические результаты сохранены. Старые CSV не изменялись. Результаты новых запусков сохраняются отдельно в `results/lab/`.

## 1. Установка на RTX 3060, RTX 4090, A100

Рекомендуется Linux x86-64, Python 3.11, рабочий NVIDIA driver, CUDA-версия PyTorch с поддержкой SM80/86/89. На всех трёх машинах используйте одинаковые версии библиотек и параметры запуска. Системный CUDA toolkit не обязателен для PyTorch wheels и большинства Triton kernels; он может потребоваться для сборки дополнительных CUDA extensions.

```bash
cd attention-comparsion-main
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -U pip
python -m pip install torch==2.10.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements-gpu.txt
python -m pip check
python -c 'import torch; print(torch.__version__, torch.version.cuda, torch.cuda.get_device_name(), torch.cuda.get_device_capability())'
```

Если драйвер не поддерживает CUDA 12.8, подберите поддерживаемый официальный wheel PyTorch и используйте его одинаково на всех машинах. FLA закреплена на 0.6.1 (GDN, GDN-2, KDA); Triton устанавливается с совместимой версией PyTorch. Не устанавливайте CPU wheel вместо CUDA. Официальный Mamba-3 backend устанавливается дополнительно через `requirements-mamba-official.txt` и не является обязательным для трёх указанных GPU.

Оригинальный submodule отсутствовал в присланном ZIP. Для получения строго указанного коммита:

```bash
python setup_upstream.py
```

Скрипт загружает `30922c4100992a245a23103a790ad737ea8ede4c`, проверяет HEAD и не перезаписывает пользовательские файлы. Без сети новый runner использует включённый в исходный архив `datasets/mqar-v1.zip`: SHA-256 проверяется для всех 12 shards. Внешние Python-пакеты не включены в ZIP. Корневой requirements.txt включает PyYAML для upstream.

## 2. Запуск

На каждой GPU-машине достаточно одной команды после установки зависимостей:

```bash
# Машина с RTX 3060
CUDA_VISIBLE_DEVICES=0 python run_all.py --device cuda --label rtx3060 --resume
# Машина с RTX 4090
CUDA_VISIBLE_DEVICES=0 python run_all.py --device cuda --label rtx4090 --resume
# Машина с A100
CUDA_VISIBLE_DEVICES=0 python run_all.py --device cuda --label a100 --resume
```

Обычный запуск сначала выполняет `pytest tests`, затем компактный основной бенчмарк (`--profile full`). Все машины независимы, не нужен NCCL/multi-GPU. При отсутствии обязательной GPU-зависимости тесты завершаются ошибкой, а не помечают модель как успешно проверенную. Для запуска с оригинальными потоками upstream добавьте **на всех машинах** `--mqar-source upstream` после `setup_upstream.py`. По умолчанию используется архив, а для отсутствующих в нём комбинаций — локальный генератор, соответствующий описанию upstream, но не побитово идентичный его RNG.

Перед длительным прогоном:

```bash
python run_all.py --device cuda --profile smoke --label rtx3060
python run_all.py --device cuda --tests-only
```

### Основной профиль `full` (по умолчанию)

- Performance: 13 архитектур × контекст 512 × batch 16; 20 прогревов, 100 измеряемых повторов на каждую операцию forward, training step, prefill и decode. Измеряется также одно ядро Linear Product (head dim 32).
- Quality: только MQAR, по одной базовой конфигурации каждой архитектуры, 1200 шагов, три seed (73, 101, 137), hidden size 128, 4 головы, 2 слоя. Всего 39 обучений. Оценка на 512 токенах с 8, 32 и 128 ключами; отдельный validation split. Никакого state sweep и legacy replay по умолчанию.
- В общей сложности 53 экспериментальных cases на GPU (13 performance + 1 kernel + 39 quality), не считая unit-тестов. `--seeds 73` оставляет 13 обучений (27 cases).
- Общий batch size меняется одним параметром `--batch-size 8` (синоним `--batch 8`): training, evaluation, performance, kernel и измерение inference на обученных моделях используют batch 8. `--batches` — специальное переопределение только для performance/kernel. При сравнении разных GPU используйте одинаковый batch.
- Prefill и training benchmark получают ровно 512 входных токенов. Decode измеряется последовательно от префикса 512: 20 шагов прогрева, затем 100 измеряемых шагов (512 + 20 ... 512 + 119 предыдущих токенов), без затрат на пересоздание кеша между шагами. В CSV явно указаны границы длины, batch, число прогревов и повторений.

```bash
CUDA_VISIBLE_DEVICES=0 python -u run_all.py --device cuda --label rtx3060 --mqar-source upstream --batch-size 8 --resume
```

Сокращённый запуск на одном seed: добавьте `--seeds 73`. Дополнительные эксперименты не удалены: `--profile extended` включает прежнюю сетку длин, батчей, состояний и задач (5 повторений, 2 прогрева, если не переопределены); `--tasks`, `--state-sweep`, `--legacy`, `--long-eval`, `--lengths`, `--batches`, `--reps`, `--warmup` позволяют включать их независимо. `--no-state-sweep` и `--no-legacy` продолжают работать. С `--profile extended` явный `--batch-size` устанавливает один общий batch, если не указан `--batches`.

Не смешивайте smoke, full и extended в научных выводах. OOM — отдельный статус, не заменяется нулевой скоростью. Неожиданные ошибки фиксируются вместе с traceback и по умолчанию дают ненулевой exit code. `--resume` повторяет отсутствующие/неуспешные cases, успешные сохраняются. Каталог включает отпечаток протокола, версий, GPU и исходников. `--skip-tests` доступен для повторного прогона после успешной проверки; `--skip-quality` или `--skip-performance` разделяют этапы. Для CPU используется `--device cpu --profile smoke`, FLA GPU-only архитектуры исключены по умолчанию.

## 3. Архитектуры

| CLI | Реализация |
|---|---|
| `full` | MHA, causal SDPA + RoPE |
| `gqa` | Grouped Query Attention, меньше KV heads |
| `mqa` | Multi Query Attention, один KV head |
| `window` | Sliding window, causal |
| `linear`, `decay`, `sharp`, `product` | Positive feature maps и стабильный chunkwise scan |
| `dsa` | Проектный DSA top-16 с ограниченными по памяти exact top-k и teacher loss |
| `gdn` | FLA GatedDeltaNet (chunk training / fused recurrent inference) |
| `gdn2` | FLA GatedDeltaNet2 (раздельные erase/write gates) |
| `kda` | FLA KimiDeltaAttention (channel-wise decay) |
| `mamba3` | Mamba-3 SISO, portable PyTorch backend по умолчанию |

CUDA-бейзлайн по умолчанию **принудительно** `--sdpa-backend flash`; при неподдерживаемой форме это ошибка, а не незаметный переход на math. Можно отдельно исследовать `--sdpa-backend auto` или `math`. Это PyTorch Flash SDPA, а не независимо собранная библиотека FlashAttention-2/3/4.

Все новые архитектуры используют общий `Config`, `Model.forward(tokens, positions) -> logits, aux`, `Model.prefill(tokens, capacity) -> logits, cache`, `Model.step(token, cache, offset)`. Общие embedding, RMSNorm, residual, SwiGLU, tied output head; внутренние размеры и число параметров mixers различаются. Для Mamba-3 используются `expand=2`, один B/C group, частичная комплексная ротация, трапецеидальное обновление, SISO; `state_dim` обозначает SSM state dim, `heads` фактически выводится из внутренней размерности. У FLA `state_dim` задаёт value head width. У Linear Product feature dim = `(head_dim/2)^2`.

Официальная реализация Mamba-3 SISO v2.3.2.post1 использует TMA в forward, а документация step заявляет тестирование на H100. SM80/86/89 не имеют Hopper TMA. Поэтому реализован переносимый **математический** SISO backend на PyTorch с chunkwise вычислениями, FP32 recurrence и rotate(B,C). Это не официальный fused kernel и его скорость не должна приписываться официальной реализации. `--mamba-backend official` выбирает отдельный backend без скрытого fallback; нужен подходящий GPU и Mamba dependencies. MIMO не включён.

## 4. Задачи и подсказка MQAR

По умолчанию в новом `Model` специальная подсказка MQAR отключена: самостоятельные Q/K/V без сдвига ключей. Для явного ablation:

```bash
python run_all.py --device cuda --architectures full,linear,decay,sharp,product,dsa,window --tasks mqar --mqar-hint --no-legacy --label hint_on
python run_all.py --device cuda --architectures full,linear,decay,sharp,product,dsa,window --tasks mqar --no-mqar-hint --no-legacy --label hint_off
```

В режиме hint включается общая Q/K проекция и K из предыдущего токена; RoPE для dot attention в этом режиме не применяется, чтобы приблизиться к исходному MQAR дизайну. FLA, Mamba-3, GQA/MQA этот специальный режим не поддерживают; runner не включает его молча. Legacy-реплей включается явно (`--legacy` или `--profile extended`) и при включении по умолчанию сохраняет подсказку ради сопоставимости с прежними отчётами. Используйте `--no-legacy-hint` или `--no-legacy`, чтобы исключить её и из legacy. В старом `RecallModel(..., mqar_hint=False)` отключает подсказку, default True сохранён для совместимости со старыми чекпойнтами.

Задачи: `mqar` (архив и новые длины), `kv_overwrite` (последняя запись по ключу), `state_tracking` (композиция перестановок посредством swap), `selective_count` (счётчики заданных символов). Только answer positions supervised, фиксированные отдельные seeds для train/validation/test, одинаковые данные для моделей. У selective_count длина ограничена алфавитом ответов (до 767 счётных позиций). Исходный MQAR реплей использует размеры 128/4/2, нагрузки 8/32/128 ключей, seeds 73/101/137, 1200×16 train, исходные evaluation shapes. `--mqar-source upstream` использует `KVRetrievalTask` с закреплённого коммита и исходными потоками (включая длинные последовательности с фиксированным алфавитом). Архивный replay не тождественен исходному тестовому RNG на всех длинах; улучшения алгоритмов, разные версии CUDA и optimizer kernels также могут изменить численные результаты. Не заявляется воспроизведение опубликованных процентов без полного обучения.

## 5. Исправления и оптимизация

- `attention_lab/linear.py`: устранена Nchunks×Nchunks матрица carry; local causal attention + стабильный prefix scan по записям. Ограничены промежуточные экспоненты при decay, произвольные длины и FP32 state. Линейная сложность по N при фиксированном chunk и размерностях. Chunk states всё ещё имеют O(N) training memory.
- `attention_lab/product_kernel.py`: fused Triton decode для Linear Product, D=16/32/64; feature maps и внешнее произведение не записываются отдельно в global memory; FP32 state + нормализатор, value tiling. Предназначен для inference; training/prefill — общий стабильный torch scan. Отдельный kernel benchmark сравнивает его с torch на одинаковых входах, проверяет численную точность и фиксирует speedup. Ускорение не заявляется без GPU-замеров.
- `attention_lab/sparse.py`: query blocks вместо полной матрицы индексатора, checkpoint для backward, детерминированное разрешение равных top-k scores в пользу более поздних позиций, корректный all-invalid read. Учитель для DSA вычисляется блочно. Индексатор остаётся O(N²) по FLOPs. Это реализация проекта, не точная копия DeepSeek V3.
- `overnight/dsa_selector.py`: tiled partial buffer ограничен 256 query positions; вне диапазона 15-bit index упаковки используется torch fallback. `dsa_cached_selector.py`: fallback на длинных KV-cache, включая tensor position. Packed tiled selector округляет score до BF16; точный torch backend и BF16 tiled не обязаны давать одни индексы около границы top-k. Основной unified DSA использует exact torch backend для воспроизводимости; legacy Triton path сохранён.
- `sparse_read.py`, `overnight/dsa_grad.py`: корректные нулевые outputs/gradients при отсутствии валидных ключей.
- Новый MHA/GQA/MQA cache preallocated, в decode не копирует целую историю. Для window хранится только последнее окно; для рекуррентных слоёв — state. Размер учитывает реальный уникальный tensor storage.
- `run_experiments.py` централизованно задаёт рабочий каталог и `PYTHONPATH` для дочерних процессов. Исторические скрипты запускайте из корня репозитория с настроенным `PYTHONPATH` (см. [README_RUN_ALL.md](README_RUN_ALL.md)). Пользовательские абсолютные пути остаются допустимыми.

## 6. Результаты

`results/lab/<label>/<profile>-<fingerprint>/`:

- `metadata.json` — GPU/SM/VRAM, драйвер, PyTorch/CUDA/Triton/FLA, параметры протокола и fingerprint исходников;
- `cases/*.json` — атомарные результаты для каждой конфигурации, задачи, seed; OOM и errors сохраняются;
- `quality.csv` — accuracy, exact match, loss, параметры, число токенов, время обучения, VRAM, prefill/decode, cache bytes;
- `performance.csv` — forward, training (forward+backward+AdamW), prefill, decode p50/p95, tokens/s, peak memory;
- `kernel.csv` — отдельное сравнение Linear Product decode Torch/Triton;
- `quality_mean.csv` — среднее по всем запрошенным seed, неполные группы не попадают в агрегацию;
- `iso_state.csv` — все конфигурации в пределах заданных бюджетов 16–4096 KiB; `iso_state_matched_10pct.csv` — использующие от 90% до 100% бюджета;
- `pareto.csv` и `plots/` — недоминируемые конфигурации по accuracy (max), state bytes (min), decode latency (min), отдельно для каждой задачи, длины, сложности, hint и GPU;
- `failures.csv` — ошибки, включая OOM; пустая таблица означает отсутствие ошибок в завершённых cases.

Iso-state — сравнение при одинаковом верхнем лимите, а не искусственное дополнение состояния нулями. Точная геометрия может не позволить получить одинаковое число байт; отчёт показывает utilization и близкие к бюджету точки. Это не iso-parameter/iso-FLOP эксперимент. В стандартном профиле отчёт iso-state строится только по базовым точкам; для полноценного перебора используйте `--state-sweep`. State и decode latency относятся к указанному `inference_batch`, а не к batch=1. Измеряемый state включает convolution/SSM state и KV-cache; не включает weights, allocator overhead и рабочие buffers. Для памяти всего запроса используйте peak metrics. Inference latency измеряется после warm-up CUDA Events, без CUDA Graphs; измерения качества и скорости на CPU в smoke-профиле не являются GPU-бенчмарком.

Перенесите каталоги с трёх машин в один `results/lab/`; имена `--label` не должны совпадать. Сопоставляйте CSV только с одинаковым `protocol`, версиями пакетов и source SHA-256. Сравнение потребительских карт с A100 не заменяет многокарточный scaling experiment; он в этой поставке не реализован.

## 7. Проверки в поставке

```bash
python run_all.py --tests-only --device cpu
python run_all.py --tests-only --device cuda
python run_all.py --device cpu --profile smoke
```

Проверяются: выходы/градиенты/causality, decay и хвосты chunk, split-state parity, детерминированный DSA top-k, обучение индексатора, all-invalid mask, правильность генерации и меток, архивные SHA, реальная память состояния, подсказка MQAR, Pareto dominance, обучение на архивном MQAR. GPU tests дополнительно проверяют Triton Product, tiled DSA, sparse backward, FLA layers, Flash SDPA GQA/MQA, portable Mamba-3 и prefill/decode parity. Все CPU-тесты и CPU smoke run выполнены в окружении создания архива. CUDA GPU и Triton в нём отсутствуют, CUDA tests не запускались. Не выдаём это за проверку скорости или совместимости на целевых GPU. Оригинальный upstream доступен как код через web, но clone в окружении создания архива не выполнен (сетевое ограничение).

## 8. Источники и основания выбора

- [Закреплённый upstream, MQAR](https://github.com/On-Point-RND/transformer-architecture-generalization/tree/30922c4100992a245a23103a790ad737ea8ede4c)
- [Zoology: Measuring and Improving Recall in Efficient Language Models](https://arxiv.org/abs/2312.04927) — MQAR и recall capacity.
- [Gated Delta Networks: Improving Mamba2 with Delta Rule](https://arxiv.org/abs/2412.06464) — delta-rule state update.
- [Gated DeltaNet-2](https://arxiv.org/abs/2605.22791), [reference repository](https://github.com/NVlabs/GatedDeltaNet-2) — независимые erase/write gates.
- [Kimi Linear](https://arxiv.org/abs/2510.26692) — Kimi Delta Attention.
- [FLA v0.6.1](https://github.com/fla-org/flash-linear-attention/tree/v0.6.1) — официальные для библиотеки оптимизированные реализации GDN/GDN-2/KDA, включая cache API.
- [Mamba-3](https://arxiv.org/abs/2603.15569), [mamba3.py at v2.3.2.post1](https://github.com/state-spaces/mamba/blob/v2.3.2.post1/mamba_ssm/modules/mamba3.py) — SISO recurrence, complex rotation, trapezoidal rule и ограничения hardware.
- [PyTorch SDPA](https://pytorch.org/docs/stable/generated/torch.nn.functional.scaled_dot_product_attention.html) — Flash SDPA и GQA.
- [DeepSeek V3.2](https://github.com/deepseek-ai/DeepSeek-V3.2-Exp) — sparse indexer concept. Собственная DSA сохраняет архитектуру исходного проекта.

Полная оптимальность не установлена: необходимы Nsight, CUDA correctness, сравнение kernels и настоящие эксперименты на трёх целевых GPU. Исторические результаты исходного репозитория не пересчитывались.
