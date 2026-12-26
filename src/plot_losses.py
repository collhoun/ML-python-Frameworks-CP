"""Draw the measured per-epoch loss for each reported composition."""
import json
from pathlib import Path
from statistics import mean

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, NullLocator

OUT = Path(__file__).resolve().parents[1] / "reports" / "final"
TEXT = ("small_base", "small_manual", "small_synthetic", "small_all_joint", "small_all_syn",
        "full_base", "small_joint", "full_manual", "full_synthetic", "full_joint")
IMAGE = ("base", "manual", "synthetic", "all_joint", "all_syn", "full_base", "joint", "full_synthetic")
TITLES = ("1. Малая база", "2. Малая + ручная", "3. Малая + малая синтетика",
          "4. Малая + ручная + вся синтетика", "5. Малая + вся синтетика", "6. Полная база",
          "Малая + две малые добавки")
TEAL, ORANGE, SLATE = "#006865", "#be4a0a", "#223749"


def read(name):
    return json.loads((OUT / (name + ".json")).read_text(encoding="utf8"))


def draw(filename, series, names, titles, ylabel, ticks, validation=False, log=False):
    cols = 3 if validation else 2
    rows = len(series) // cols
    fig, grid = plt.subplots(rows, cols, figsize=(9.6, 7.3 if validation else 1.86 * rows + .8))
    fig.subplots_adjust(top=.92, bottom=.072, left=.092, right=.977, wspace=.22, hspace=.56 if validation else .69)
    for ax, curves, title in zip(grid.flat, series, titles, strict=True):
        ax.set_title(title, loc="left", size=11.5 if validation else 12.2, weight="bold", color=SLATE)
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#d8dfe3", linewidth=.8)
        ax.spines[["right", "top"]].set_visible(False)
        ax.spines[["bottom", "left"]].set_color("#a4b3ba")
        ax.tick_params(labelsize=10.8, color="#91a5ab", labelcolor=SLATE, length=2)
        for vals, color, style, name in zip(curves, (TEAL, ORANGE), ("-", "--"), names):
            assert len(vals) == ticks[-1]
            ax.plot(range(1, len(vals)+1), vals, linestyle=style, color=color,
                    marker="o" if len(vals)==6 else None, ms=4, linewidth=2.05, label=name)
        if log:
            ax.set_yscale("log")
            ax.set_ylim(.007, 7)
            ax.set_yticks([.01, .1, 1, 5])
            ax.yaxis.set_minor_locator(NullLocator())
        elif validation:
            vals = curves[1]
            ax.scatter(vals.index(min(vals))+1, min(vals), marker="D", s=39, facecolor=ORANGE,
                       edgecolor="white", linewidth=.9, zorder=4, label="Минимум на проверке")
            ax.set_ylim(-.12, 6.2)
            ax.set_yticks([0, 2, 4, 6])
        elif max(curves[1]) > .9:
            ax.set_ylim(.78, 1.11)
            ax.set_yticks([.8, .9, 1, 1.1])
        else:
            ax.set_ylim(.55, .71)
            ax.set_yticks([.56, .60, .64, .68])
        ax.set_xticks(ticks)
        ax.set_xlim(.84, ticks[-1]+.16)
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}".replace(".", ",")))
    handles, labels = grid[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=len(labels), frameon=False, fontsize=12)
    fig.supxlabel("Эпоха", size=12, y=.009)
    fig.supylabel(ylabel, size=12, x=.005)
    fig.savefig(OUT/"figures"/(filename+".png"), dpi=205, facecolor="white")
    plt.close(fig)


def main():
    (OUT / "figures").mkdir(exist_ok=True)
    runs = read("text_loss")["test"]
    cv = read("reviews")["cv"] | read("extra_reviews")["cv"]
    text = []
    for key in TEXT:
        assert len(cv[key]) == 5 and all(len(x["curve"]) == 6 for x in cv[key])
        text.append(([p["train_loss"] for p in runs[key]["curve"]],
                     [mean(row["curve"][i]["loss"] for row in cv[key]) for i in range(6)]))
    draw("text_losses", text, ("Обучение итоговой модели", "Проверка, среднее по 5 разбиениям"),
         TITLES + ("Полная + ручная", "Полная + вся синтетика", "Полная + обе добавки"),
         "Логарифмическая потеря", range(1, 7))
    runs = read("images")["test"] | read("extra_images")["test"]
    fold = read("image_loss")
    assert fold["fold"] == 1 and fold["validation_rows"] == 238
    titles = TITLES + ("Полная + вся синтетика",)
    ticks = (1, 4, 8, 12, 16, 20, 24)
    draw("image_losses", [(runs[k]["train_loss"],) for k in IMAGE], ("Обучение итогового детектора",),
         titles, "Потери детектора, логарифмическая шкала", ticks, log=True)
    pairs = [tuple([row[field] for row in fold["cases"][k]["curve"]]
                   for field in ("train_loss", "validation_loss")) for k in (*IMAGE, "full_repeat")]
    titles = ("1. Малая база", "2. С ручной добавкой", "3. С малой синтетикой",
              "4. С обеими добавками", "5. Со всей синтетикой", "6. Полная база",
              "Две малые добавки", "Полная + синтетика", "Полная с повторами")
    draw("validation_losses", pairs, ("Обучение", "Проверка на 238 кадрах"), titles,
         "Потери детектора на первом разбиении", (1, 6, 12, 18, 24), validation=True)


if __name__ == "__main__":
    main()
