"""Defense slides for QSA, full attention, differential attention, strided mask and streaming cache.

Same layout as results/attention-regimes/demo/slides.pdf (960 × 540 pt): a dark title slide, then one
message per slide with a table. Writes results/presentation/kirillov.pdf and defense.pdf (team slides
followed by these).

    python experiments/slides/kirillov_slides.py
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.backends.backend_pdf import PdfPages  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results/presentation"
W, H = 960, 540                       # points, as the team slides
NAVY, MINT, PALE = "#10273a", "#7fd4b8", "#c9d4db"
INK, GREY, HEAD, ROW, LINE = "#16303b", "#5f6c73", "#174a52", "#eef4f4", "#d7e1e3"
plt.rcParams.update({"font.family": "Arial", "pdf.fonttype": 42})


def page():
    fig = plt.figure(figsize=(W / 72, H / 72))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W)
    ax.set_ylim(H, 0)
    ax.axis("off")
    return fig, ax


def title_slide(pdf, label, title, subtitle, date):
    fig, ax = page()
    ax.add_patch(Rectangle((0, 0), W, H, color=NAVY))
    ax.text(46, 58, label, color=MINT, fontsize=13, va="center")
    ax.text(46, 175, title, color="white", fontsize=40, fontweight="bold", va="top", linespacing=1.15)
    ax.text(46, 325, subtitle, color=PALE, fontsize=17, va="top", linespacing=1.3)
    ax.text(46, 470, date, color=MINT, fontsize=12, va="center")
    pdf.savefig(fig)
    plt.close(fig)


def table_slide(pdf, title, subtitle, header, rows, note, foot, widths):
    fig, ax = page()
    ax.add_patch(Rectangle((0, 0), W, H, color="white"))
    ax.text(38, 55, title, color=INK, fontsize=26, fontweight="bold", va="center")
    ax.text(38, 98, subtitle, color=GREY, fontsize=14, va="center")
    x0, y0, rh = 38, 128, 36
    total = W - 2 * x0
    xs = [x0]
    for w in widths:
        xs.append(xs[-1] + w * total / sum(widths))
    ax.add_patch(Rectangle((x0, y0), total, rh, color=HEAD))
    for i, h in enumerate(header):
        right = i > 0
        ax.text(xs[i + 1] - 10 if right else xs[i] + 10, y0 + rh / 2, h, color="white", fontsize=13,
                fontweight="bold", va="center", ha="right" if right else "left")
    for r, row in enumerate(rows):
        y = y0 + rh * (r + 1)
        ax.add_patch(Rectangle((x0, y), total, rh, color=ROW if r % 2 == 0 else "white"))
        ax.plot([x0, x0 + total], [y + rh, y + rh], color=LINE, lw=0.6)
        for i, cell in enumerate(row):
            right = i > 0
            bold = isinstance(cell, tuple)
            text = cell[0] if bold else cell
            ax.text(xs[i + 1] - 10 if right else xs[i] + 10, y + rh / 2, text, color=INK, fontsize=13,
                    va="center", ha="right" if right else "left", fontweight="bold" if bold else "normal")
    for x in xs[1:-1]:
        ax.plot([x, x], [y0, y0 + rh * (len(rows) + 1)], color=LINE, lw=0.6)
    ax.text(38, y0 + rh * (len(rows) + 1) + 34, note, color=INK, fontsize=14, va="top", linespacing=1.35)
    ax.text(38, 508, foot, color=GREY, fontsize=9.5, va="center")
    pdf.savefig(fig)
    plt.close(fig)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / "kirillov.pdf"
    with PdfPages(path) as pdf:
        title_slide(pdf, "Efficient NN", "Блочное разреженное\nвнимание и контроль",
                    "Выбор блоками, потоковый кеш, маски и проверка SDPA", "5 декабря 2026")
        table_slide(pdf, "Блоки по 4 токена дают 97,6% вместо 99,99%",
                    "Бюджет 16 токенов на запрос. Индексатор шириной 64",
                    ["Правильные ответы, %", "32 ключа", "128 ключей", "192 ключа"],
                    [["DSA, выбор токенов", "98,07", "99,99", "99,98"],
                     ["QSA, блоки по 4", "98,23", "97,63", "96,33"],
                     ["QSA, блоки по 8", "88,10", "66,29", "59,21"]],
                    "Среднее по блоку размывает нужный ключ: с плотным чтением те же веса дают 99,9%.",
                    "MQAR. Среднее по трём инициализациям. 192 ключа — тест длиной 768. QSA — arXiv 2608.30320.",
                    [3.0, 1.6, 1.6, 1.6])
        table_slide(pdf, "Индексатор QSA в 3,3 раза дешевле, чем у DSA",
                    "Контекст 32K, BF16, RTX 5080 Laptop. Только оператор внимания",
                    ["Замер", "DSA", "QSA, блоки по 4"],
                    [["Индексатор при prefill", "69,0 мс", "20,7 мс"],
                     ["Prefill, 16 голов × 64", "75 мс", "23 мс"],
                     ["Шаг decode, батч 16", "112 мкс", "71 мкс"],
                     ["Точность на 128 ключах", "99,99%", "97,63%"]],
                    "Полное внимание на том же prefill занимает 68 мс, шаг decode — 1726 мкс.",
                    "Индексатор и top-k на PyTorch. Выбранные ключи читает общее Triton-ядро.",
                    [3.2, 1.8, 1.8])
        table_slide(pdf, "В языковой модели QSA отстаёт на длинном контексте",
                    "27M, переход от плотной модели на шаге 3200. NLL, меньше — лучше",
                    ["NLL на PG-19", "Позиции до 1024", "Позиции 4096–10 240"],
                    [["Полное внимание", "2,31", "2,98"],
                     ["DSA, 8 последних + 8 выбранных", "2,43", "3,17"],
                     ["QSA, 4 блока по 4", "2,44", "3,81"]],
                    "Без окна последних токенов бюджета в 16 позиций QSA не хватает.",
                    "16 тестовых книг PG-19, первые 10 240 токенов. Все три модели продолжены с одного состояния.",
                    [3.2, 1.8, 2.0])
        table_slide(pdf, "Окна из 256 токенов хватает нашей 27M",
                    "Потоковый кеш, 16 книг PG-19 по 32K токенов",
                    ["NLL", "Полный кеш", "Окно 256", "4 первых + 252"],
                    [["Шаги 1024–2047", "2,68", "2,71", "2,71"],
                     ["Шаги 4096–8191", "2,97", "2,98", "2,98"],
                     ["Шаги 16 384–32 766", "3,96", "2,99", "2,99"]],
                    "Первые токены не нужны: модель отдаёт им 0,1% внимания.",
                    "Длина обучения 10 240. Шаг decode на 32K: 4,0 мс у окна против 14,6 мс у полного кеша.",
                    [3.0, 1.6, 1.6, 1.8])
        table_slide(pdf, "Маска с шагом видит лишь 8% запросов",
                    "Бюджет 47 позиций, 2 слоя. Расстояние до ключа — до 511 токенов",
                    ["Правильные ответы, %", "Все запросы", "Видимые маске"],
                    [["Полное внимание", "99,54", "99,54"],
                     ["Окно 47", "5,39", "99,88"],
                     ["Окно 15 + шаг 15", "8,06", "99,90"]],
                    "Модель находит значение, только если оно попало в маску напрямую.",
                    "MQAR. Среднее по трём инициализациям. FlexAttention с этой маской в 26–75 раз быстрее полного на 32K.",
                    [3.2, 1.8, 1.8])
        table_slide(pdf, "Дифференциальное внимание не дало выигрыша",
                    "Ключи из 4 токенов, помеха совпадает с ключом в трёх",
                    ["Правильные ответы, %", "Softmax", "Differential"],
                    [["8 помех на ключ", "99,97", "99,99"],
                     ["16 помех на ключ", "99,97", "99,96"],
                     ["24 помехи на ключ", "99,78", "99,83"]],
                    "Разница — единицы запросов на инициализацию, в пределах разброса.",
                    "В обучении до 8 помех на ключ. Среднее по трём инициализациям.",
                    [3.2, 1.8, 1.8])
        table_slide(pdf, "Flash даёт A4000 преимущество на 10 240 токенах",
                    "27M, полное внимание, BF16. Медиана, мс",
                    ["Замер", "RTX A4000", "RTX 5080 Laptop"],
                    [["Prefill 1024, батч 1", "6,9", "3,8"],
                     ["Prefill 10 240, батч 4", "160,8", "179,9"],
                     ["Шаг обучения, 10 240 токенов", "177,4", "207,6"]],
                    "В Windows-сборке PyTorch нет flash, а GQA уходит в ядро math и замедляется до 65 раз.",
                    "Все ядра SDPA в BF16 в пределах двух ошибок явного softmax.",
                    [3.2, 1.8, 1.8])
    from pypdf import PdfWriter
    merged = PdfWriter()
    for part in (ROOT / "results/attention-regimes/demo/slides.pdf", path):
        merged.append(str(part))
    with (OUT / "defense.pdf").open("wb") as f:
        merged.write(f)
    print(path, OUT / "defense.pdf")


if __name__ == "__main__":
    main()
