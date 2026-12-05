# Повтор на RTX A4000

Исходный код четырёх методов взят из [коммита Александра Кириллова](https://github.com/maloimushiy/attention-comparsion/commit/591307058f86411b017dc83a5f53e896dc62ec3e). Эксперименты выполнялись на Linux с Python 3.12.14, PyTorch 2.8.0+cu128 и RTX A4000. Команды запускаются из корня проекта. Для MQAR нужен [архив проекта](../../datasets/mqar-v1.zip). Для языковых экспериментов нужны корпуса, токенизатор и веса, перечисленные в [протоколе 27M](../scaling/REPRODUCE.md). Каталоги для новых прогонов должны быть свободны, особенно каталог QSA 27M.

## MQAR

Общая длина обучения и теста — 512 токенов. Каждый запуск получает 1200 обновлений по 16 примеров. Код проверяет контрольные суммы шардов. В четырёхтокенном стресс-тесте используются отдельные примеры, сгенерированные кодом Александра. Команды ниже сохраняют счётчики и время отдельно от опубликованных таблиц.

```bash
export PYTHONPATH="$PWD:$PWD/overnight"
export MPLBACKEND=Agg
mkdir -p runs/replay
python experiments/qsa/checks.py
for seed in 73 101 137; do
    python experiments/qsa/run.py qsa --seed "$seed" --block 4 --k 4 --index-dim 64
    python experiments/qsa/run.py full --seed "$seed"
    python experiments/qsa/run.py dsa --seed "$seed"
done
python experiments/qsa/bench_subset.py runs/replay/qsa-operator.csv
python experiments/attention_variants/diff_attention.py --seeds 73 101 137 --key-len 4 --out runs/replay/differential
python experiments/attention_variants/strided_mask.py --seeds 73 101 137 --mask-limit 2048 --out runs/replay/strided
```

`bench_subset.py` меряет оператор с 4 головами по 32, BF16, batch 1. Время включает выбор блоков и чтение значений. Для prefill кеш L2 сбрасывается перед повтором, для decode используются CUDA Graphs и готовые ключи. Для каждой длины выполнено два прохода в обратном друг к другу порядке. Запуски на общих GPU могут давать разные задержки.

## Языковая модель

Для переноса QSA нужен плотный чекпойнт **с оптимизатором** на шаге 3200 из протокола DSA. SHA-256 родителя указан в [конфигурации](qsa/lm/config.json). Для потокового кеша используется исходная плотная 27M на шаге 6400, SHA-256 указан в [метаданных прогона](streaming/runs.json). Тесты читают те же 16 книг PG-19. Для десяти QA-задач нужен фиксированный набор из 1252 вопросов в `runs/overnight/bench`; его контрольная сумма записана в [манифесте оценки](qsa/qa/qsa-base-run.json).

```bash
export PYTHONPATH="$PWD:$PWD/overnight"
export MPLBACKEND=Agg
mkdir -p results/qsa
parent=runs/overnight-scaling/full-base-s723-adam3200/last.pt
weights=runs/overnight-scaling/qsa-base-s723-r4k4d16/step-006400.pt
python experiments/qsa/lm.py --smoke --microbatch 5 --checkpoint-from-length 2048 --gpu-fraction .32
python experiments/qsa/lm.py --parent "$parent" --microbatch 5 --checkpoint-from-length 2048 --gpu-fraction .52
python experiments/qsa/lm_eval.py dense runs/overnight-scaling/full-base-s723-dsa-control/step-006400.pt
python experiments/qsa/lm_eval.py dsa runs/overnight-scaling/dsa-base-s723/step-006400.pt
python experiments/qsa/lm_eval.py qsa "$weights"
python experiments/qsa/lm_prefill.py dense runs/overnight-scaling/full-base-s723-dsa-control/step-006400.pt runs/replay/forward-dense.csv
python experiments/qsa/lm_prefill.py dsa runs/overnight-scaling/dsa-base-s723/step-006400.pt runs/replay/forward-dsa.csv
python experiments/qsa/lm_prefill.py qsa "$weights" runs/replay/forward-qsa.csv
python experiments/qsa/lm_qa.py --weights "$weights" --output runs/replay/qa
python overnight/scaling_tasks.py --weights runs/overnight-scaling/full-base-s723-dsa-control/step-006400.pt --name full-paired-control
python experiments/attention_variants/streaming.py --tokens 32768 --cache 256 --sinks 4 --out runs/replay/streaming
```

`lm_eval.py` добавляет строки в `results/qsa/lm-long.csv`; для независимой серии нужен новый рабочий каталог. Таблицы MQAR, дифференциального стресс-теста и QA можно пересобрать из опубликованных счётчиков командой `python experiments/attention_variants/replay_report.py`.
