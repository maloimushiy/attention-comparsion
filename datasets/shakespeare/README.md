# Tiny Shakespeare

Исходный текст — корпус Tiny Shakespeare из char-rnn Андрея Карпати. Пример shakespeare_char в nanoGPT использует тот же текст для предсказания следующего символа. Файл сохранён без преобразований. [Исходник на фиксированной ревизии](https://github.com/karpathy/char-rnn/blob/6f9487a6fe5b420b7ca9afb0d7c078e37c1d1b4e/data/tinyshakespeare/input.txt) · [Подготовка корпуса в nanoGPT](https://github.com/karpathy/nanoGPT/blob/master/data/shakespeare_char/prepare.py)

В корпусе 1 115 394 символа. Первые 1 003 854 идут на обучение, следующие 55 770 — на валидацию, последние 55 770 — на независимый тест. Границы считаются до нарезки окон. Алфавит из 65 символов строится по обучающей части. Контекст 2048 означает 2048 символов.

SHA-256 файла: `86c4e6aa9db7c042ec79f339dcb96d42b0075e16b8fc2e86bf0ca57e2dc565ed`.
