"""Графики для защиты по сохранённым журналам обучения"""

import csv
import json
from dataclasses import dataclass
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter

ROOT = Path(__file__).resolve().parents[2] / "reports/final"
OUT = ROOT / "Графики"
INK, MUTED, BLUE, ORANGE = "#162e40", "#43586a", "#006e9d", "#b54314"
TEXT = {
    "base": "Без добавок",
    "manual": "+ 180 отзывов Ozon",
    "little": "+ 180 синтетических отзывов",
    "all_joint": "+ 180 с Ozon и 20 000 синтетических",
    "all_synth": "+ 20 000 синтетических отзывов",
}
PHOTO = {
    "base": "Только 150 снимков KAIST",
    "manual": "+ 167 своих фотографий",
    "synthetic": "+ 167 искусственных сцен",
    "all_joint": "+ 167 своих фото и 3 200 сцен",
    "all_syn": "+ 3 200 искусственных сцен",
    "full_base": "Только 952 снимка KAIST",
    "joint": "+ 167 своих фото и 167 сцен",
    "full_synthetic": "952 снимка и 3 200 сцен",
    "full_repeat": "952 снимка с повторами",
}

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "text.color": INK,
        "font.size": 12,
        "axes.labelcolor": MUTED,
        "ytick.color": MUTED,
        "xtick.color": MUTED,
        "pdf.fonttype": 42,
        "axes.edgecolor": "#bac9d0",
    }
)


def num(x, n=3):
    return f"{x:.{n}f}".replace(".", ",")


def read_json(name):
    return json.loads((ROOT / f"{name}.json").read_text(encoding="utf-8"))


def read_csv(name):
    with (ROOT / "current" / f"{name}.csv").open(encoding="utf-8") as file:
        return list(csv.DictReader(file))


@dataclass
class Curve:
    name: str
    file: str
    train: np.ndarray
    val: np.ndarray
    scale: tuple
    f1: float | None = None

    @property
    def caption(self):
        y = self.val.mean(axis=0)
        if self.f1 is not None:
            return f"Log loss  {num(y[-1])}       Macro-F1  {num(self.f1, 4)}"
        return f"Минимум на проверке  {num(y.min())}  на {y.argmin()+1}-й эпохе"


def reviews(group, runs):
    small = group == "small"
    folder = "01_Отзывы/А" if small else "02_Отзывы_полная_база/Б"
    names = TEXT | (
        {"original": "Все 67 712 отзывов RuReviews"}
        if small
        else {"joint": "+ 180 с Ozon и 180 синтетических"}
    )
    losses = read_csv(f"losses_{group}")
    scores = {row["experiment"]: row for row in read_csv(f"scores_{group}")}
    assert [r["key"] for r in runs] == list(names)
    curves = []
    for n, run in enumerate(runs, 1):
        key = run["key"]
        score = scores[key]
        assert int(score["train"]) == run["train"] and int(score["test"]) == run["test"]
        assert abs(float(score["macro_f1"]) - run["clean"]) < 1e-7
        rows = sorted(
            (r for r in losses if r["experiment"] == key),
            key=lambda r: (int(r["fold"]), float(r["epoch"])),
        )
        assert [(int(r["fold"]), float(r["epoch"])) for r in rows] == [
            (fold, epoch) for fold in range(5) for epoch in range(1, 7)
        ]
        train, val = (
            np.array([float(r[k]) for r in rows]).reshape(5, 6)
            for k in ("train_loss", "val_loss")
        )
        # Для нижнего ряда первой серии нужна более широкая шкала
        scale = (0.54, 0.715, 0.04)
        if small:
            scale = (0.83, 1.105, 0.05) if n < 4 else (0.34, 0.965, 0.2)
        curves.append(
            Curve(names[key], f"{folder}{n}_{key}.png", train, val, scale, run["clean"])
        )
    return curves, scores


def photos():
    log = read_json("image_loss")
    assert log["fold"] == 1 and log["validation_rows"] == 238 and log["epochs"] == 24
    assert list(log["cases"]) == list(PHOTO)
    curves = {}
    counts = [150, 317, 317, 3517, 3350, 952, 484, 4152, 4152]
    for n, (key, name) in enumerate(PHOTO.items(), 1):
        case = log["cases"][key]
        assert case["train_rows"] == counts[n - 1]
        rows = case["curve"]
        assert [r["epoch"] for r in rows] == list(range(1, 25))
        train, val = (
            np.array([[r[k] for r in rows]]) for k in ("train_loss", "validation_loss")
        )
        file = f"03_Штрихкоды/Ф{n}" if n <= 6 else f"04_Сравнения/Д{n-6}"
        curves[key] = Curve(name, f"{file}_{key}.png", train, val, (0, 6.4, 2))
    return curves


def page(title, note, footer, lines=True):
    fig = plt.figure(figsize=(16, 9))
    fig.text(0.055, 0.91, title, size=23, weight="bold")
    fig.text(0.055, 0.848, note, size=14, color=MUTED)
    fig.text(0.055, 0.044, footer, size=13.5, color=INK)
    if lines:
        fig.legend(
            [
                Line2D([], [], lw=3, color=BLUE),
                Line2D([], [], lw=3, color=ORANGE, ls="--"),
            ],
            ["Обучение", "Проверка"],
            loc="center right",
            bbox_to_anchor=(0.97, 0.924),
            ncol=2,
            frameon=False,
            fontsize=14,
        )
    return fig


def grid(ax):
    ax.spines[["left", "right", "top"]].set_visible(False)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#dce5eb", lw=0.9)
    ax.tick_params(length=0, pad=5)
    ax.yaxis.set_major_formatter(FuncFormatter(lambda y, _: f"{y:g}".replace(".", ",")))


def draw_curve(ax, curve):
    grid(ax)
    image = curve.f1 is None
    x = np.arange(1, curve.val.shape[1] + 1)
    ax.set_xticks([1, 4, 8, 12, 16, 20, 24] if image else x)
    ax.set_xlim(x[0] - 0.03 * x[-1], x[-1] * 1.03)
    low, high, step = curve.scale
    first = np.ceil(low / step) * step
    ax.set_yticks(np.arange(first, high, step))
    ax.set_ylim(low, high)
    for arr, color, style in ((curve.train, BLUE, "-"), (curve.val, ORANGE, "--")):
        assert np.isfinite(arr).all() and low <= arr.min() <= arr.max() <= high
        if not image:
            ax.fill_between(x, arr.min(0), arr.max(0), color=color, alpha=0.14, lw=0)
        ax.plot(
            x,
            arr.mean(0),
            color=color,
            lw=2.4,
            ls=style,
            marker=None if image else "o",
            ms=5,
        )
    if image:
        y = curve.val[0]
        ax.scatter(
            x[y.argmin()], y.min(), s=64, facecolor=ORANGE, edgecolor="white", zorder=4
        )


def plot_group(pdf, records, title, note, footer, curves, control=None):
    rows = len(curves) // 3
    fig = page(title, note, footer)
    axes = fig.subplots(rows, 3)
    fig.subplots_adjust(
        left=0.06,
        right=0.97,
        top=0.699,
        bottom=0.154 if rows == 2 else 0.33,
        hspace=0.97,
        wspace=0.23,
    )
    for i, (curve, ax) in enumerate(zip(curves, axes.flat, strict=True)):
        draw_curve(ax, curve)
        ax.set_title(curve.name, loc="left", size=13.6, weight="bold", pad=31)
        ax.text(
            0,
            1.068 if rows == 2 else 1.03,
            curve.caption,
            transform=ax.transAxes,
            size=12,
            color=MUTED,
            va="bottom",
        )

        if control is not None:
            ax.text(
                0,
                -0.39,
                f"Средняя AP50     {num(control[i],4)}",
                color=BLUE,
                transform=ax.transAxes,
                weight="bold",
                size=15,
            )
        if control is not None:
            detail = f"Средняя AP50 по пяти разбиениям составила {num(control[i], 4)}. Каждую модель обучали 24 эпохи."
        elif curve.f1 is None:
            detail = "Потери учитывают ошибку выбора ячейки и ошибку границ рамки (перекрёстная энтропия + 4 × Smooth L1)."
        else:
            detail = "Log loss учитывает вероятность правильного ответа. Macro-F1 зависит от того, какой класс выбрала модель."
        heading = (
            "Тональность отзывов. Сравнение с полной базой"
            if curve.file.endswith("_original.png")
            else title
        )
        single = page(heading, note, detail)
        big = single.add_axes([0.085, 0.192, 0.855, 0.499])
        big.set_title(curve.name, loc="left", size=20, weight="bold", pad=20)
        big.set_title(curve.caption, loc="right", size=15, color=MUTED, pad=20)
        draw_curve(big, curve)
        big.set_xlabel("Эпоха", labelpad=8, size=15)
        big.set_ylabel(
            "Потери детектора" if curve.f1 is None else "Log loss", labelpad=9, size=15
        )
        save_single(single, records, curve.file)
    fig.text(
        0.51, 0.092 if rows == 2 else 0.254, "Эпоха", ha="center", color=MUTED, size=13
    )
    pdf.savefig(fig)
    plt.close(fig)


def save_single(fig, records, file):
    path = OUT / file
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=135)
    records.append(path)
    plt.close(fig)


def results(pdf, records, scores):
    keys = ("f1_negative", "f1_neutral", "f1_positive", "macro_f1")
    f1 = np.array(
        [[float(scores[case][k]) for k in keys] for case in ("base", "all_synth")]
    )
    data = read_json("images")["test"]
    assert data["full_base"]["n_eval"] == data["full_synthetic"]["n_eval"] == 2000
    variants = ("full_base", "full_synthetic")
    ap = np.array(
        [[data[k][case]["ap50"] for case in ("clean", "noisy")] for k in variants]
    )
    recall = [round(data[k]["noisy"]["recall50"] * 2000) for k in variants]
    charts = [
        (
            "F1 по тональности",
            "16 928 отзывов RuReviews",
            f1,
            ["Отрицательные", "Нейтральные", "Положительные", "Macro-F1"],
            ["67 712 исходных", "+ 20 000 синтетических"],
            f"У нейтральных отзывов F1 снизился на {num(100*(f1[0,1]-f1[1,1]),2)} п. п.",
            "Д4_f1.png",
        ),
        (
            "AP50 детектора",
            "2 000 снимков KAIST",
            ap,
            ["Исходные снимки", "После искажений"],
            ["1 190 снимков", "+ 3 200 сцен"],
            f"После искажений найдено {recall[0]} и {recall[1]} кодов из 2 000.",
            "Д5_ap50.png",
        ),
    ]
    title = "Что дала синтетика на реальных тестовых данных"
    note = "Для обеих метрик большее значение означает лучший результат."
    footer = "На снимках с искажениями одновременно добавили шум, уменьшили яркость и размыли изображение."
    fig = page(title, note, footer, lines=False)
    axes = fig.subplots(1, 2)
    fig.subplots_adjust(left=0.06, right=0.97, top=0.628, bottom=0.235, wspace=0.155)
    for ax, (name, sample, values, names, labels, finding, file) in zip(
        axes, charts, strict=True
    ):
        ax.set_title(name, loc="left", size=18, weight="bold", pad=62)
        ax.set_title(sample, loc="right", size=13, color=MUTED, pad=62)
        ax.text(0, -0.285, finding, transform=ax.transAxes, size=13.7)
        single = page(name, sample, finding, lines=False)
        big = single.add_axes([0.085, 0.192, 0.855, 0.527])
        for plot in (ax, big):
            grid(plot)
            for i, color in enumerate([BLUE, ORANGE]):
                x = np.arange(len(names)) + (i - 0.5) * 0.45
                bars = plot.bar(x, values[i], width=0.405, color=color, label=labels[i])
                plot.bar_label(
                    bars,
                    labels=[num(v, 4) for v in values[i]],
                    padding=5,
                    size=11 if plot is ax else 15,
                )
            plot.set_xticks(
                np.arange(len(names)), names, fontsize=11.5 if plot is ax else 15
            )
            plot.set_ylim(0, 1 if values is f1 else 0.6)
            plot.set_xlim(-0.54, len(names) - 0.46)
            plot.legend(
                loc="lower left",
                bbox_to_anchor=(-0.02, 1.025),
                ncol=2,
                frameon=False,
                fontsize=12.5,
            )
        save_single(single, records, f"04_Сравнения/{file}")
    pdf.savefig(fig)
    plt.close(fig)


def main():
    six = read_json("six")
    small, _ = reviews("small", six["reviews"])
    full, scores = reviews("full", six["reviews_full"])
    images = photos()
    control = read_json("image_control")
    ap = [np.mean(control["ap50"][k]) for k in ("base", "synthetic", "repeat")]
    assert all(len(v) == 5 for v in control["ap50"].values())
    records = []
    pdf_path = ROOT / "Графики.pdf"
    with PdfPages(
        pdf_path,
        metadata={
            "Title": "Обучение моделей и результаты на реальных данных",
            "CreationDate": None,
        },
    ) as pdf:
        for curves, title, size, footer in [
            (
                small,
                "Тональность отзывов. База из 300 примеров",
                "4 000",
                "При добавлении 180 отзывов Ozon Macro-F1 оказался выше, чем при добавлении 180 синтетических отзывов.",
            ),
            (
                full,
                "Тональность отзывов. База из 67 712 примеров",
                "16 928",
                "После добавления 20 000 синтетических отзывов ошибка обучения снизилась, а ошибка проверки выросла.",
            ),
        ]:
            plot_group(
                pdf,
                records,
                title,
                f"Log loss на проверке после 6 эпох усреднили по 5 разбиениям. Полосы отмечают разброс. Macro-F1 оценили на {size} отзывах.",
                footer,
                curves,
            )
        plot_group(
            pdf,
            records,
            "Обучение детектора на 150 снимках KAIST",
            "Потери детектора на первом разбиении. Для проверки отложили 238 снимков. Точка отмечает минимум ошибки на проверке.",
            "К концу обучения ошибка на знакомых снимках близка к нулю. На отложенных снимках она снова растёт.",
            [
                images[k]
                for k in (
                    "base",
                    "manual",
                    "synthetic",
                    "all_joint",
                    "all_syn",
                    "joint",
                )
            ],
        )
        plot_group(
            pdf,
            records,
            "Новые сцены или повтор тех же снимков",
            "Потери детектора на первом разбиении. На обучении 952 снимка, на проверке 238. AP50 усреднили по пяти разбиениям.",
            "С новыми сценами и с повторами модель видела по 4 152 примера за эпоху. Новые сцены дали более высокую AP50.",
            [images[k] for k in ("full_base", "full_synthetic", "full_repeat")],
            ap,
        )
        results(pdf, records, scores)
    assert len(records) == len(set(records)) == 23
    guide = OUT / "Как читать графики.md"
    guide.write_text(GUIDE, encoding="utf-8")
    with ZipFile(ROOT / "Графики.zip", "w", ZIP_DEFLATED) as archive:
        for path in [guide, *records]:
            archive.writestr(path.relative_to(OUT).as_posix(), path.read_bytes())
        archive.writestr(pdf_path.name, pdf_path.read_bytes())


GUIDE = """# Что показать на защите

В PDF пять страниц. На первой странице графики без уточнения размера базы относятся к набору из 300 отзывов. Если нужно рассмотреть одну кривую, откройте PNG из папки с соответствующей серией.

1. **300 отзывов.** Сравните два верхних графика справа. К 300 исходным отзывам добавили 180 отзывов с Ozon или 180 синтетических. На шестой эпохе у второго варианта ниже Log loss на проверке. При этом Macro-F1 на тесте выше у варианта с Ozon. Log loss учитывает вероятность правильного ответа, а F1 зависит от выбранного класса. Внизу справа для сравнения приведён результат обучения на всей базе из 67 712 отзывов. Масштаб одинаков внутри каждого ряда.
2. **67 712 отзывов.** Сравните графики без добавок и с 20 000 синтетических текстов. На обучении ошибка со смесью стала меньше, а на проверке выросла относительно базы. На тесте Macro-F1 снизился с 0,7412 до 0,7329. Малая добавка в 180 примеров почти не изменила результат. Итоговый тест включает 16 928 отзывов, в том числе 4 000 отзывов с предыдущей страницы.
3. **150 снимков.** У всех шести вариантов сначала снижается ошибка детектора. Затем потери на знакомых снимках приближаются к нулю, а на новых снова растут. Так может проявляться переобучение. Потери включают ошибку выбора ячейки и ошибку границ рамки (перекрёстная энтропия + 4 × Smooth L1).
4. **Контроль числа шагов.** Сравните два правых графика. В одном варианте добавили 3 200 искусственных сцен, в другом повторили реальные снимки до того же объёма. Средняя AP50 за пять разбиений составила 0,6053 и 0,4894 соответственно. Кривые показывают только первое разбиение. В нём минимум проверочных потерь у исходного набора и смеси со сценами пришёлся на третью эпоху. Для сравнения сохранили общий план из 24 эпох. По одному разбиению нельзя выбрать лучшую эпоху.
5. **Итоговый тест.** Слева видно, что сильнее всего упал F1 нейтрального класса. Справа видно, что добавка сцен повысила AP50 на обычных снимках. С шумом, размытием и затемнением детектор почти перестал находить штрихкоды. AP50 оценивает точность и полноту по мере изменения порога уверенности, учитывая рамки с IoU от 0,5. Число найденных кодов при таком перекрытии указано отдельно.

## Как получены числа

По горизонтали идут эпохи, по вертикали величина потерь. Меньше потерь означает меньшую ошибку. Для отзывов на каждой эпохе показаны средние по пяти разбиениям, полосами отмечен диапазон от минимума до максимума. При обучении учитывали веса классов, Log loss считали без весов. Для штрихкодов обучающие потери усредняли по пакетам за эпоху, проверочные считали после неё с зафиксированными весами. Тест в расчёт кривых не входит.

Объёмы текстовых выборок относятся к итоговому обучению. При проверке часть исходной базы откладывали. У детектора на четвёртой странице обучающих фотографий 952, поскольку из 1 190 отложили 238. На пятой странице результаты моделей, обученных на всех 1 190 снимках с добавкой сцен и без неё.

Команда сборки из корня проекта `python -m experiments.ru20.defense_plots`. Данные находятся в `reports/final/current/*.csv` и в файлах `six.json`, `image_loss.json`, `image_control.json`, `images.json` в папке `reports/final`.
"""


if __name__ == "__main__":
    main()
