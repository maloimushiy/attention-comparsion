# Повтор эксперимента на Beleriand

Рабочий каталог на сервере — `~/efficient-attention`. Окружение — `~/.conda/envs/effdl`, CUDA и RTX A4000 с 16 ГБ памяти. Имена размеров в CLI — `base` для 27 300 864 и `300m` для 306 407 424 параметров. Полные и гибридные модели обучены с нуля. DSA наследует первую половину обучения у своего плотного предка. Конфигурации и привязка версий датасетов сохранены в [curves](curves).

## Корпуса

Все шесть декодеров используют один byte-level BPE на 4096 элементов, ранее обученный на тренировочных рассказах TinyStories. В этой матрице рассказы не входят в обучение весов. Файлы `.bin` хранят little-endian uint16, а `.offsets.npy` — границы документов. Объём каталога исходных и подготовленных данных больше размера самой обучающей смеси.

```bash
export PATH="$HOME/.conda/envs/effdl/bin:$PATH"
mkdir -p runs/scaling-data/fineweb/raw
curl -fL --retry 3 'https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu/resolve/87f09149ef4734204d70ed1d046ddc9ca3f2b8f9/sample/10BT/000_00000.parquet' -o runs/scaling-data/fineweb/raw/000.parquet
RAYON_NUM_THREADS=6 python overnight/scaling_data.py
python overnight/scratch_pg19.py
python overnight/scratch_scaling_eval.py --prepare
python overnight/bench_data.py runs/overnight/bench
```

[Манифест FineWeb-Edu](data/fineweb.json) · [Манифест PG-19](../overnight/scratch/pg19_manifest.json) · [Токенизатор](../overnight/scratch/tokenizer.json)

## Предобучение

Физическую карту указывают через `CUDA_VISIBLE_DEVICES`. Ниже конфигурации двух плотных и двух гибридных запусков. Во всех случаях 10 240 целевых токенов на обновление. Деление на микробатчи сохраняет суммарный градиент. Через каждые 32 обновления загружается единый фрагмент PG-19 длиной 10 240.

```bash
python overnight/scratch_scaling.py full   --scale base --microbatch 10 --checkpoint-from-length 10240 --steps 6400
python overnight/scratch_scaling.py hybrid --scale base --microbatch 5  --checkpoint-from-length 10240 --steps 6400
python overnight/scratch_scaling.py full   --scale 300m --microbatch 5 --checkpoint-from-length 2048 --steps 6400
python overnight/scratch_scaling.py hybrid --scale 300m --microbatch 2 --checkpoint-from-length 2048 --steps 6400
```

Тренер пишет завершённые веса в `runs/overnight-scaling/{mode}-{scale}-s723/step-006400.pt`. Повтор той же команды восстанавливает состояние оптимизатора из `last.pt`. Протокол held-out проверяет отпечатки входов и датасетов.

### Переход на DSA

В каждом масштабе обучение индексаторов начинается с шага 3200 плотной модели. Для 306M параллельно с исходным обучением запустите сохранение промежуточного состояния Adam. Для 27M историческую ветку воспроизводит повтор первых 3200 шагов с тем же общим расписанием. Сначала проверьте наличие метрики шага 3200 и завершение записи родительского снимка.

```bash
export PYTHONPATH=".:overnight"
base=runs/overnight-scaling
python overnight/scratch_archive_optimizer.py "$base/full-300m-s723" --step 3200
python overnight/dsa_transfer.py --scale 300m --parent "$base/full-300m-s723/transfer-003200.pt" --microbatch 5 --checkpoint-from-length 2048

python overnight/scratch_scaling.py full --scale base --microbatch 10 --checkpoint-from-length 10240 --steps 3200 --tag=-adam3200
parent="$base/full-base-s723-adam3200/last.pt"
python overnight/scaling_control.py --source "$parent" --destination "$base/full-base-s723-dsa-control"
python overnight/dsa_transfer.py --scale base --parent "$parent" --microbatch 10 --checkpoint-from-length 10240
python overnight/scratch_scaling.py full --scale base --microbatch 10 --checkpoint-from-length 10240 --steps 6400 --tag=-dsa-control
```

[Параметры индексатора и протокол ветвления](DSA.md)

## Оценка

```bash
checkpoint=runs/overnight-scaling/full-300m-s723/step-006400.pt
bash overnight/scaling_checks.sh heldout full 300m "$checkpoint"
bash overnight/scaling_checks.sh tasks full 300m "$checkpoint"
bash overnight/scaling_checks.sh timing full 300m runs/overnight-scaling/full-300m-s723/step-000400.pt
bash overnight/scaling_checks.sh tasks full 300m runs/overnight/scaling-sft/full-300m/best.pt full-300m-sft
```

Замеры производительности используют изолированную карту, предварительный разогрев и CUDA-синхронизацию. Для повторов шага обучения создаётся отдельная копия модели. Prefill включает заполнение кеша, decode продолжает реальную greedy-генерацию на 32 измеряемых шага. Используются BF16-веса на инференсе, FP32-веса и BF16 autocast при обучении. Число токенов в секунду при batch 4 суммируется по всем четырём последовательностям.

На десяти заданиях сохранены три способа оценки. Первый выбирает букву следующего ответа. Второй вычисляет средний log-probability токенов всего варианта. Третий вычитает оценку этого же варианта без вопроса. По каждому протоколу доступны ответы на каждый пример. BLEU/совпадение слов не используются для оценки вызова функции. Вызов проверяется по имени и полному JSON аргументов.

[Методика десяти заданий](../overnight/bench/README.md) · [Протокол SFT](../overnight/scaling-sft/PLAN.md)

## Обучение на инструкциях

Сбор и разбиение Dolly/APIGen описаны в [протоколе SFT](../overnight/scaling-sft/PLAN.md). Когда данные и веса шага 6400 готовы, следующие команды обучают и оценивают выбранную модель. Поменяйте `dsa` на `full` или `hybrid` и `300m` на `base` для остальных конфигураций.

```bash
bash overnight/scaling_sft_run.sh dsa 300m train
bash overnight/scaling_sft_run.sh dsa 300m score
bash overnight/scaling_checks.sh tasks dsa 300m runs/overnight/scaling-sft/dsa-300m/best.pt dsa-300m-sft
```

## Пример вызова функции

Запрос и две схемы демонстрации зафиксированы до окончания SFT. На вход подаются обычный текст и локальные определения функций. CLI печатает сгенерированный ответ.

```bash
python overnight/chat.py --arch scratch \
  --weights runs/overnight/scaling-sft/full-300m/best.pt \
  --tools results/scaling/demo/functions.json \
  "Please look up the current weather in Bristol."
```

Эталон для этого запроса — `{"name":"get_weather","arguments":{"city":"Bristol"}}`. Произвольные пробелы и порядок ключей в JSON не влияют на проверку. Для обычной инструкции флаг `--tools` опускают.


## Сбор итоговых таблиц

После оценки всех шести моделей перечисленные команды связывают файлы с весами по SHA-256, объединяют результаты по чекпойнтам и строят графики. Для 27M в сравнении DSA с полным вниманием используется дополнительная парная плотная ветка.

```bash
python overnight/scratch_heldout_report.py --require-dsa
python overnight/scaling_sft_report.py
python overnight/scaling_weights.py
python overnight/scaling_report.py --run-root runs/overnight-scaling
python overnight/scaling_forecast.py
python overnight/scaling_demo.py
```
