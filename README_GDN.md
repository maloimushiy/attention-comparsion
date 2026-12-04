# Issue #2 — Gated DeltaNet и полное внимание на MQAR

Отдельный компактный эксперимент. Не меняет стандартный `run_all.py`, существующие результаты или upstream. Требуется последняя компактная версия `attention_lab`.

## Реализация

- Используется **сам слой** `upstream/models/gated_deltanet.py` из коммита `30922c4100992a245a23103a790ad737ea8ede4c`, а не другой GDN с тем же названием. Ревизия и отсутствие изменений отслеживаемых upstream-файлов проверяются до запуска. Модуль загружается напрямую, без импорта общего registry моделей курса.
- `attention_lab/gdn_course.py` подключает курсовой mixer к `Model` и сохраняет его собственный обучающий `forward`: на CUDA `scan_kernel=fla` (chunkwise Triton/FLA), на CPU — последовательный курсовой scan. На CUDA отсутствует тихий fallback на CPU/PyTorch.
- Для инференса добавлен адаптер: prefill через FLA chunk с `output_final_state=True`, decode через `fused_recurrent_gated_delta_rule`. Причинные Q/K/V depthwise convolution используют последние `d_conv-1` сырых проекций. Кеш включает матричное состояние и три кеша свёрток. Никакой KV-истории или последовательного прогона всего префикса в decode нет.
- Контроль `full` использует Flash SDPA на CUDA, RoPE и предвыделенный MHA KV-cache. Обе модели используют одинаковый embedding, нормализации, SwiGLU FFN и выходную голову. Специальная MQAR-подсказка выключена у обеих. Это сравнение целых mixer-блоков, не только отдельных ядер. Общие веса инициализируются одинаково, embedding std=0.02. Число параметров записывается фактически. Для сопоставимых размерностей GDN `expand_k=expand_v=1` вместо курсовых 0.75/1.5; `chunk_size=64` вместо 16, `d_conv=4` сохраняется.

Источники:

- [Исходный README с протоколом](results/recall/README.md).
- [Курсовой слой](https://github.com/On-Point-RND/transformer-architecture-generalization/blob/30922c4100992a245a23103a790ad737ea8ede4c/models/gated_deltanet.py).
- [Gated Delta Networks, ICLR 2025](https://arxiv.org/abs/2412.06464).
- [FLA v0.6.1](https://github.com/fla-org/flash-linear-attention/tree/v0.6.1/fla/ops/gated_delta_rule).

## Протокол

| Параметр | Значение |
|---|---|
| Модели | MHA, курсовой GDN |
| Hidden / layers / heads / head_dim | 128 / 2 / 4 / 32 |
| FFN | SwiGLU, промежуточная ширина 256 |
| Словарь / контекст | 1024 / 512 |
| Нагрузки | 8, 32, 128 KV-пар, по кругу |
| Train steps / batch | 1200 / 16 |
| Seeds | 73, 101, 137 |
| Тест | 512 исходных примеров на каждую нагрузку |
| Оптимизатор | AdamW, weight decay 0.01 |
| LR | 0.0015, warmup 50, cosine до 25%, clip 1 |
| Precision | BF16 autocast CUDA, FP32 CPU |
| Performance | T=512, 20 прогревов, 100 повторов |

По умолчанию шесть обучений (две модели × три seed), 9 830 400 токенов на обучение при B=16. При B=8 бюджет обеих моделей одинаково уменьшается до 4 915 200 токенов. Увеличьте `--steps` до 2400 при B=8, только если нужен именно тот же объём токенов, что при B=16; число обновлений оптимизатора при этом будет отличаться.

Обучение по умолчанию использует генератор курса с исходными seed `100000 + seed + keys`. Обе модели получают одинаковый поток; сохраняются и сверяются SHA-256 всех батчей. Опция `--mqar-source archive` использует исходный архивный train split с детерминированным порядком (seed=73 — исходная последовательность, прочие seeds — перестановки). Она не имитирует новый оригинальный upstream RNG для других seed.

Тест всегда использует `datasets/mqar-v1.zip`: исходные 512 примеров из тестовых shards с seed `642017 + keys`. SHA-256 shards и ревизия генератора проверяются функцией `archived_mqar()`. Сохраняются SHA-256 фактически оценённых tokens/positions/targets. Loss и accuracy — только по query-позициям. Исторические результаты старых моделей с подсказкой MQAR не являются прямым контрольным сравнением: контроль MHA обучается заново.

## Запуск

Из корня репозитория в существующем окружении с PyTorch и FLA v0.6.1:

```bash
python setup_upstream.py
python -m pip install -r requirements-gpu.txt
python -m pip install -r upstream/requirements.txt
python -m pip check
CUDA_VISIBLE_DEVICES=0 python -m pytest tests/test_gdn_course.py -vv -s
CUDA_VISIBLE_DEVICES=0 python -u run_gdn.py --device cuda --label rtx3060 --batch-size 8
```

Для RTX 4090 и A100 измените `--label` на `rtx4090` и `a100`, на всех картах используйте одинаковый batch/steps/seeds. Перед обучением автоматически выполняются проверки FLA forward, backward и переноса состояния, а также сверка целого слоя с последовательной версией. Ошибка останавливает запуск. Первый запуск компилирует Triton kernels.

Проверочный короткий CUDA-прогон:

```bash
CUDA_VISIBLE_DEVICES=0 python -u run_gdn.py --device cuda --label smoke --batch-size 1 --steps 2 --eval-size 8 --seeds 73 --warmup 1 --reps 2 --mqar-source archive
```

Только CPU-контроль, если курсовой репозиторий не скачан:

```bash
python -u run_gdn.py --device cpu --architectures full --mqar-source archive --label cpu_smoke --batch-size 2 --steps 2 --eval-size 8 --seeds 73 --warmup 1 --reps 2
```

Полноценный CPU GDN также возможен при скачанном upstream, но это медленный последовательный эталон, а не измерение GPU-производительности.

## Метрики и результаты

В `results/gdn/<label>/<timestamp>/`:

- `config.json` — конфигурация, команда, GPU/версии зависимостей, хеш кода;
- `kernel_validation.json` — ошибки сверки ядра и целого курсового слоя;
- `by_seed.csv` — результаты каждого обучения, число параметров, token/exact-match accuracy, числители/знаменатели, хеши данных, p50/p95 задержки;
- `comparison.csv` — одна агрегированная строка на модель;
- `comparison.png` — accuracy по числу ключей, latency train/prefill/decode и память состояния;
- `REPORT.md` — готовая таблица для PR с командой воспроизведения;
- `full-s*.pt`, `gdn-s*.pt` — веса после исходного бюджета обучения, до дополнительных измерений train step.

Измеряется median latency и p95. Training step включает forward, CE, backward, clip, AdamW; отдельные 20+100 измерительных шагов выполняются **после** оценки качества и сохранения чекпойнта, не изменяя отчётное качество. `train_seconds` отдельно включает реальный процесс обучения с генерацией данных. Performance использует одинаковый фиксированный batch тестовых примеров с 32 ключами. Prefill создаёт кеш 512 токенов и возвращает логиты последнего токена. Каждый decode читает один и тот же префикс длиной 512 и обрабатывает один новый токен; prefill и JIT-прогрев не входят в median. Постоянная память состояния — уникальные storage bytes всех тензоров кеша ровно на 512 токенах, включая conv state. Peak memory — `torch.cuda.max_memory_allocated` (абсолютная выделенная CUDA память, не reserved); CPU peak не измеряется. Проверочный CPU-прогон не является результатом GPU-исследования.

## Что проверено и что нет

Независимый последовательный эталон, autograd gradcheck, перенос состояния/градиентов, причинная свёртка и размер её кеша, архивные тестовые данные, одинаковые train streams, CLI, MHA fixed-cache decode и адаптер на локальном тестовом слое покрыты CPU-тестами. Сам upstream-слой проверяется дополнительно при его наличии. В среде подготовки патча нет CUDA и сеть контейнера не позволяет клонировать upstream; исходник закреплённого слоя изучен через GitHub. CUDA-тесты и запуск настоящего upstream-слоя должны быть выполнены на целевой машине. Отчёт CPU smoke подтверждает только путь MHA и формирование результатов.
