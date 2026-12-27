"""Графики метрик и потерь по результатам каждого эксперимента"""

import json
from pathlib import Path
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from .refresh import OUT as SMALL, MAIN
from .full import OUT as LARGE, MAIN as FULL

DEST = Path("reports/final/current")
BLUE, RED = "#174775", "#ab4519"


def axis(ax):
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.tick_params(length=0, pad=5)
    ax.set_axisbelow(True)
    ax.grid(axis="y", lw=0.7, color="#d1dae1")


def curves(filename, stats, cases, names, title, per_row=3):
    fig, axes = plt.subplots(len(cases) // per_row, per_row, figsize=(12, 6.8))
    fig.subplots_adjust(
        left=0.06, right=0.98, top=0.79, bottom=0.16, wspace=0.25, hspace=0.55
    )
    fig.text(0.06, 0.92, title, weight="bold", size=17, color="#223d57")
    fig.text(
        0.06,
        0.856,
        "Средние по пяти разбиениям. Полоса от минимума до максимума. Масштаб по вертикали различается.",
        fontsize=11,
        color="#375771",
    )
    for ax, key, label in zip(axes.flat, cases, names, strict=True):
        for field, group, color in [
            ("train_loss", "Обучение", BLUE),
            ("val_loss", "Проверка", RED),
        ]:
            runs = stats["cv"][key]
            x = np.mean([[e["epoch"] for e in r["curve"]] for r in runs], axis=0)
            y = np.array([[e[field] for e in r["curve"]] for r in runs])
            ax.plot(x, y.mean(0), marker="o", lw=2, ms=4, label=group, color=color)
            ax.fill_between(x, y.min(0), y.max(0), color=color, alpha=0.12)
        ax.set_xticks(np.arange(1, int(x.max()) + 1, max(1, int(x.max() / 6))))
        ax.set_title(
            label, loc="left", fontsize=12, fontweight="bold", pad=8, color="#223d57"
        )
        axis(ax)
    fig.legend(
        *axes[0, 0].get_legend_handles_labels(),
        loc="lower left",
        bbox_to_anchor=(0.05, 0.01),
        ncol=2,
        fontsize=12,
        frameon=False,
    )
    fig.text(
        0.54,
        0.045,
        "По горизонтали указано число проходов по данным",
        fontsize=11,
        color="#375771",
    )
    fig.savefig(DEST / filename, dpi=190)
    plt.close(fig)


def scores(m):
    fig, ax = plt.subplots(figsize=(8.2, 3.45))
    fig.subplots_adjust(top=0.84, bottom=0.11, left=0.35, right=0.94)
    y = np.arange(6)[::-1]
    x = [m["test"][k]["macro_f1"] for k in MAIN]
    cv = np.array([[v["macro_f1"] for v in m["cv"][k]] for k in MAIN])
    ax.errorbar(
        cv.mean(1),
        y + 0.105,
        xerr=cv.std(1, ddof=1),
        ls="",
        ecolor="#7296b7",
        lw=1.9,
        fmt="o",
        ms=5,
        color=BLUE,
        label="Проверка, среднее ± σ",
    )
    ax.plot(x, y - 0.105, "D", ms=5.3, color=RED, label="Тест")
    ax.set_yticks(
        y,
        [
            "1   300 отзывов",
            "2   + 180 Ozon",
            "3   + 180 синтетических",
            "4   + Ozon и 20 тыс.",
            "5   + 20 тыс.",
            "6   Все 67 712 исходных",
        ],
        fontsize=11,
        ha="right",
    )
    ax.set_xticks(
        [0.55, 0.60, 0.65, 0.70, 0.75], ["0,55", "0,60", "0,65", "0,70", "0,75"]
    )
    ax.set_xlim(0.54, 0.773)
    ax.set_ylim(-0.5, 5.5)
    axis(ax)
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x", lw=0.7, color="#d1dae1")
    ax.legend(
        loc="lower right",
        bbox_to_anchor=(1.01, 1.01),
        frameon=False,
        ncol=2,
        fontsize=10,
    )
    fig.text(0.07, 0.89, "Macro-F1", weight="bold", size=13, color="#223d57")
    fig.savefig(DEST / "f1.png", dpi=215)
    plt.close(fig)


def effects(m):
    fig, ax = plt.subplots(figsize=(9.6, 3.65))
    fig.subplots_adjust(left=0.32, right=0.96, bottom=0.17, top=0.82)
    labels = [
        "Б2   180 Ozon",
        "Б3   180 синтетических",
        "Б4   180 Ozon и 20 000 синт.",
        "Б5   20 000 синтетических",
        "Б6   Обе добавки по 180",
    ]
    axis(ax)
    ax.axvline(0, ls="--", lw=1.35, color="#4b5963")
    for i, key in enumerate(FULL[1:]):
        row = next(
            item
            for item in m["paired"]
            if item["reference"] == "base" and item["treatment"] == key
        )
        d, lo, hi = [100 * row[k] for k in ("delta", "ci_95_low", "ci_95_high")]
        color = RED if hi < 0 else BLUE
        ax.errorbar(
            d,
            4 - i,
            xerr=[[d - lo], [hi - d]],
            fmt="o",
            capsize=4,
            color=color,
            lw=2,
            ms=6,
        )
        ax.text(
            0.22,
            4 - i,
            f"{d:+.2f}".replace(".", ","),
            fontsize=12,
            va="center",
            ha="left",
            color=color,
        )
    ax.set_yticks(np.arange(5)[::-1], labels, fontsize=11)
    ax.set_xlim(-1.36, 0.43)
    ax.set_ylim(-0.6, 4.6)
    ax.set_xticks(
        [-1.25, -1, -0.75, -0.5, -0.25, 0],
        ["−1,25", "−1,00", "−0,75", "−0,50", "−0,25", "0"],
    )
    fig.text(
        0.04,
        0.90,
        "Изменение Macro-F1 относительно 67 712 реальных отзывов",
        weight="bold",
        size=14,
        color="#223d57",
    )
    fig.text(
        0.04,
        0.02,
        "Процентные пункты. Отрезки показывают 95%-е интервалы парной разницы на 16 928 отзывах.",
        size=10.5,
        color="#375771",
    )
    fig.savefig(DEST / "effects.png", dpi=210)
    plt.close(fig)


def main():
    DEST.mkdir(parents=True, exist_ok=True)
    small = json.loads((SMALL / "metrics.json").read_text())["reduced"]
    full = json.loads((LARGE / "metrics.json").read_text())
    scores(small)
    effects(full)
    curves(
        "loss_full.png",
        full,
        FULL,
        [
            "Б1. 67 712 без добавок",
            "Б2. + 180 Ozon",
            "Б3. + 180 синтетических",
            "Б4. + Ozon и 20 000 синт.",
            "Б5. + 20 000 синтетических",
            "Б6. + две добавки по 180",
        ],
        "Полная база RuReviews · логарифмические потери",
    )
    joined = {"cv": dict(small["cv"], full_eq=full["cv"]["base_eq"])}
    curves(
        "loss_controls.png",
        joined,
        [
            "joint",
            "base_eq",
            "manual_eq",
            "little_eq",
            "real",
            "real_synth",
            "real_eq",
            "all_eq",
            "full_eq",
        ],
        [
            "300 + две добавки по 180",
            "300 · 3 960 шагов",
            "300 + Ozon · 3 960 шагов",
            "300 + синт. · 3 960 шагов",
            "16 000 реальных",
            "16 000 + 20 000 синт.",
            "16 000 · равный бюджет",
            "300 + 20 000 · равный бюджет",
            "67 712 · равный бюджет",
        ],
        "Дополнительные сравнения · логарифмические потери",
    )
    for series, folder in [("small", SMALL), ("full", LARGE)]:
        for file in ("scores", "losses", "comparisons"):
            (DEST / f"{file}_{series}.csv").write_bytes(
                (folder / f"{file}.csv").read_bytes()
            )
    for filename, path in [
        ("loss_small.png", SMALL / "loss.png"),
        ("balance.json", SMALL / "balance.json"),
    ]:
        (DEST / filename).write_bytes(path.read_bytes())


if __name__ == "__main__":
    main()
