"""Строим графики по данным экспериментов"""

import json
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator, PercentFormatter
from sklearn.manifold import TSNE
from threadpoolctl import threadpool_limits
from .generate import ROOT
from .angles import ART, BINS

BLUE = "#174a83"
RED = "#bc481a"
GREEN = "#007565"
GREY = "#52667c"
plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.spines.left": False,
        "axes.edgecolor": "#ccd7e0",
        "xtick.color": GREY,
        "ytick.color": GREY,
        "axes.titlecolor": "#102e47",
        "axes.labelcolor": GREY,
        "font.size": 10,
        "legend.frameon": False,
        "axes.axisbelow": True,
    }
)


def write(fig, name):
    ART.mkdir(exist_ok=True)
    fig.savefig(
        ART / name, dpi=156, facecolor="white", bbox_inches="tight", pad_inches=0.17
    )
    plt.close(fig)


def losses(metrics):
    names = ["base", "manual", "little", "all_joint", "all_synth", "original"]
    names_ru = [
        "1   База, 300",
        "2   База + 150 Ozon",
        "3   База + 150 синт.",
        "4   База + Ozon + вся синтетика",
        "5   База + вся синтетика",
        "6   Вся исходная база",
    ]
    fig, axes = plt.subplots(2, 3, figsize=(12, 6))
    fig.subplots_adjust(hspace=0.55, wspace=0.27, top=0.79, bottom=0.12)
    fig.text(
        0.09,
        0.954,
        "Как меняется ошибка классификатора отзывов",
        fontsize=18,
        color="#102e47",
        weight="bold",
    )
    fig.text(
        0.09,
        0.895,
        "Средние логарифмические потери на пяти разбиениях  ·  Меньше — лучше",
        fontsize=11,
        color=GREY,
    )
    for ax, key, label in zip(axes.flat, names, names_ru):
        runs = metrics["reduced"]["cv"][key]
        for field, c, txt in [
            ("train_loss", BLUE, "Обучение"),
            ("val_loss", RED, "Проверка"),
        ]:
            vals = np.array([[r[field] for r in x["curve"]] for x in runs])
            avg = vals.mean(axis=0)
            ax.plot(np.arange(1, 7), avg, marker="o", color=c, lw=2, ms=4, label=txt)
            ax.fill_between(
                np.arange(1, 7), vals.min(0), vals.max(0), color=c, alpha=0.09
            )
        ax.set_title(label, loc="left", weight="bold", fontsize=11, pad=9)
        ax.set_xticks(range(1, 7))
        ax.grid(axis="y", color="#e2e8ef")
        ax.yaxis.set_major_locator(MaxNLocator(4))
    fig.legend(
        *axes[0, 0].get_legend_handles_labels(),
        loc="upper right",
        bbox_to_anchor=(0.94, 1.0),
        ncol=2,
    )
    fig.text(
        0.09,
        0.013,
        "По горизонтали — эпоха. Светлая полоса показывает размах между разбиениями. Вертикальные шкалы различаются.",
        fontsize=10,
        color=GREY,
    )
    write(fig, "loss.png")


def angles():
    info = json.loads((ART / "angles.json").read_text())["0.5"]
    fig, (ax, bx) = plt.subplots(
        1, 2, figsize=(11.8, 4.5), gridspec_kw={"width_ratios": [1.2, 1]}
    )
    fig.subplots_adjust(top=0.76, bottom=0.19, wspace=0.28)
    fig.text(
        0.09,
        0.965,
        "Как полосы расположены в кадре",
        fontsize=17,
        color="#102e47",
        weight="bold",
    )
    labels = ["Вертикаль", "Наклон", "Горизонталь", "Неясно"]
    x = np.arange(4)
    for i, (k, title, c) in enumerate(
        [
            ("train", "KAIST, обучение", BLUE),
            ("synthetic", "Синтетика", GREEN),
            ("test", "KAIST, тест", RED),
        ]
    ):
        counts = [info[k][g]["n"] for g in BINS]
        ax.bar(
            x - 0.24 + i * 0.24,
            np.asarray(counts) / sum(counts),
            width=0.22,
            color=c,
            label=title,
        )
    ax.set_title(
        "Доля снимков в наборе", loc="left", fontsize=12, weight="bold", pad=26
    )
    for i, (k, title, c) in enumerate(
        [("full_base", "До добавки", BLUE), ("full_synthetic", "С добавкой", GREEN)]
    ):
        hits = [info["test"][g][k] / info["test"][g]["n"] for g in BINS]
        bx.bar(x - 0.17 + i * 0.34, hits, width=0.32, color=c, label=title)
    bx.set_title(
        "Доля попаданий на тесте при IoU ≥ 0,5",
        loc="left",
        fontsize=12,
        weight="bold",
        pad=26,
    )
    for a in (ax, bx):
        a.set_xticks(x, labels, fontsize=9)
        a.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        a.legend(
            loc="upper left",
            bbox_to_anchor=(-0.03, 1.12),
            ncol=3,
            fontsize=8.5,
            columnspacing=1,
            handlelength=1.4,
        )
        a.grid(axis="y", color="#e2e8ef")
        a.set_ylim(0, 1)
    fig.text(
        0.09,
        0.038,
        "Вертикаль — отклонение полос от вертикали менее 15°, горизонталь — от 75°. Неясно — слабое преобладание направления.",
        fontsize=9,
        color=GREY,
    )
    write(fig, "angles.png")


def projection():
    """Показываем t-SNE и частоту совпадения источника у ближайшего текста"""
    with np.load(ROOT / "projection.npz", allow_pickle=False) as data:
        vectors, groups = data["vectors"], data["groups"]
    assert vectors.shape == (450, 384) and np.allclose(
        np.linalg.norm(vectors, axis=1), 1
    )
    # Ищем ближайший отзыв до проекции, сам текст из сравнения исключаем
    sim = vectors @ vectors.T
    np.fill_diagonal(sim, -np.inf)
    same_source = groups == groups[sim.argmax(axis=1)]
    with threadpool_limits(limits=1):
        points = TSNE(
            n_components=2,
            perplexity=30,
            random_state=42,
            init="pca",
            learning_rate="auto",
            max_iter=1000,
        ).fit_transform(vectors)

    sources = [
        ("ru", "RuReviews", BLUE),
        ("ozon", "Ozon", RED),
        ("qwen", "Qwen", GREEN),
        ("synonym", "Синонимы", "#8062b7"),
        ("back_translation", "Обратный перевод", "#c48209"),
    ]
    fig = plt.figure(figsize=(14, 7))
    scatter = fig.add_axes([0.01, 0.12, 0.425, 0.705])
    bars = fig.add_axes([0.646, 0.14, 0.32, 0.665])
    ink = "#102e47"
    for x, title, note in [
        (
            0.215,
            "Отзывы в проекции t-SNE",
            "Каждая точка обозначает один из 450 отзывов",
        ),
        (0.717, "Как часто совпадал источник?", "По 90 отзывов в каждой группе"),
    ]:
        fig.text(
            x, 0.95, title, fontsize=21, color=ink, weight="bold", ha="center", va="top"
        )
        fig.text(x, 0.879, note, color=GREY, ha="center", va="top", fontsize=16)
    for i, (key, name, color) in enumerate(sources):
        mask = groups == key
        total = int(mask.sum())
        assert total == 90
        count = int(same_source[mask].sum())
        scatter.scatter(
            *points[mask].T,
            color=color,
            alpha=0.85,
            s=70,
            linewidths=0.55,
            edgecolors="white",
        )
        bars.barh(i, 1, height=0.54, color="#eaf0f4")
        bars.barh(i, count / total, height=0.54, color=color)
        bars.text(-0.035, i, name, ha="right", va="center", color=ink, fontsize=17)
        bars.text(
            0.977,
            i,
            f"{count}  ({count/total:.0%})",
            ha="right",
            va="center",
            color=ink,
            weight="bold",
            fontsize=17,
        )
    scatter.set_axis_off()
    bars.set_axis_off()
    bars.set_xlim(0, 1)
    bars.set_ylim(len(sources) - 0.5, -0.5)
    fig.text(
        0.5,
        0.057,
        "Для каждого отзыва нашли самый похожий среди 449 остальных по исходным векторам MiniLM.",
        color=GREY,
        fontsize=16,
        ha="center",
    )
    ART.mkdir(exist_ok=True)
    fig.savefig(ART / "projection.png", dpi=180, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    if (ART / "angles.json").exists():
        angles()
    if (ROOT / "projection.npz").exists():
        projection()
    if (ROOT / "results/metrics.json").exists():
        losses(json.loads((ROOT / "results/metrics.json").read_text()))
