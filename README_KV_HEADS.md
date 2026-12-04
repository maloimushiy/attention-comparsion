# Issue #5 — MHA, GQA и MQA

Отдельный эксперимент для сравнения 8 Q-голов с 8, 2 и 1 KV-головой. Использует существующие `attention_lab.model.Model`, `DotOrLinear`, PyTorch SDPA с `enable_gqa`; на CUDA принудительно выбирается Flash SDPA без скрытого math fallback. Основной `run_all.py` не меняется. Никаких дополнительных зависимостей или загрузки upstream не требуется: корпус Tiny Shakespeare уже включён в проект.

## Запуск

Из корня репозитория в установленном окружении:

```bash
CUDA_VISIBLE_DEVICES=0 python -m pytest tests/test_kv_heads.py -vv
CUDA_VISIBLE_DEVICES=0 python -u run_kv_heads.py --device cuda --label rtx3060 --batch-size 8
```

Для других машин замените `--label` на `rtx4090` или `a100`, сохранив остальные аргументы. По умолчанию batch 16; для сопоставимости всех GPU выбирайте одинаковый batch. Отдельный seed можно задать `--seed 101`. BF16 по умолчанию на CUDA, FP32 на CPU. `--dtype fp16` включает FP16 и GradScaler. Параметры `--steps`, `--train-length`, `--head-dim`, `--layers`, `--warmup`, `--reps` доступны для отдельных экспериментов; не смешивайте такие результаты с основным протоколом.

## Протокол

- 8 Q-голов, head dimension 32, hidden 256, 2 слоя, одинаковые embedding, RoPE, RMSNorm, SwiGLU и tied LM head. Меняются только число KV-голов и соответствующие K/V-проекции; размер модели не выравнивается дополнительными параметрами. Инициализация общих параметров идентична для каждого seed.
- Обучение с нуля на next-character prediction, 1200 шагов AdamW, lr 0.0008, контекст 512, seed 73. Один заранее сгенерированный поток окон одинаков для всех трёх вариантов; SHA-256 расписания сохраняется. Обучение использует первые 90% корпуса; последние 5% — test, средние 5% не используются. Perplexity посимвольная, не сравнивать напрямую с subword PPL.
- Test PPL считается при T=1024 и 2048 на одном и том же наборе неперекрывающихся целевых позиций (stride 128, контекст до T); первое окно привязано к максимальной длине. Тестовые данные не используются для обучения, подбора весов или гиперпараметров.
- Перед обучением сверяются causal forward, градиенты Q/K/V и decode native SDPA с явным `repeat_interleave` K/V. Повторение K/V используется исключительно в эталонной проверке, не в benchmark.
- Реально выделенный KV-cache проверяется по уникальным tensor storage, shape `[B, H_KV, T, D]` и dtype каждого слоя. Кеш на 2, 1 головы физически компактный. Замер latency использует готовый префикс длины T и заранее выделенный дополнительный слот T+1. Каждый вызов `step` перезаписывает этот последний слот; длина истории не растёт, prefill и выделение кеша вне таймера. Измеряется шаг всей модели, включая проекции, attention, FFN и LM head. 20 прогревов, 100 повторов, CUDA Events, p50/p95/mean и tokens/s. Байты кеша на T и реально выделенного буфера T+1 указаны отдельно. Это байты тензоров, а не вся VRAM процесса.
- Параметры модели записываются с учётом tied weights (без двойного подсчёта). Checkpoint каждой модели сохраняется. FP32 weight bytes не включают optimizer state.

## Выходные файлы

`results/kv_heads/<label>/<timestamp>/`:

- `REPORT.md` — таблица для PR и команда запуска;
- `comparison.csv` — шесть строк (три архитектуры × две длины), PPL, фактические байты кеша, latency, throughput, число параметров и время обучения;
- `metadata.json` — протокол, corpus/stream/code SHA-256, GPU, SM, PyTorch/CUDA, dtype, команда;
- `repeat_check.json` — максимальные ошибки forward, backward и decode;
- `full.pt`, `gqa.pt`, `mqa.pt` — финальные веса.

`--out-dir` задаёт новый каталог явно (существующий не перезаписывается). Относительные пути разрешаются от корня проекта.

## Проверки и источники

CPU smoke (другая конфигурация, не научный результат):

```bash
python -u run_kv_heads.py --device cpu --batch-size 1 --steps 2 --train-length 32 --head-dim 4 --layers 1 --warmup 1 --reps 2 --test-limit 2177 --label smoke
```

Все семь новых CPU-тестов проходят; ещё пять CUDA-тестов требуют реальной GPU. Smoke создаёт полную таблицу на длинах 1024 и 2048. Результаты CPU не подменяют GPU-эксперимент.

- Ainslie et al., GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints, EMNLP 2023: https://aclanthology.org/2023.emnlp-main.298/
- PyTorch SDPA (`enable_gqa` и ограничения backend): https://docs.pytorch.org/docs/stable/generated/torch.nn.functional.scaled_dot_product_attention.html

Данный эксперимент обучает маленькие модели с нуля, а не воспроизводит процедуру uptraining из статьи GQA.
