"""Архивы обеих серий с исходными отзывами, моделями и прогнозами"""

import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .refresh import MAIN, CLEAN, SHEET, CURRENT, OUT, ROOT, SOURCE, f
from .verify_current import verify
from .verify_full import verify as verify_full
from threadpoolctl import threadpool_limits

HERE = Path("experiments/ru20")


def plot():
    stats = json.loads((OUT / "metrics.json").read_text())["reduced"]
    n = stats["test"]["manual"]["train_rows"] - stats["test"]["base"]["train_rows"]
    names = [
        "База · 300",
        f"База + {n} Ozon",
        f"База + {n} синтетических",
        "База + Ozon + 20 000 синт.",
        "База + 20 000 синт.",
        "Все 67 712 исходных",
    ]
    fig, axes = plt.subplots(2, 3, figsize=(12, 6.6))
    fig.subplots_adjust(
        top=0.78, bottom=0.15, left=0.065, right=0.98, hspace=0.55, wspace=0.26
    )
    fig.text(
        0.065,
        0.92,
        "Тональность отзывов · логарифмические потери",
        fontsize=18,
        weight="bold",
        color="#162d45",
    )
    fig.text(
        0.065,
        0.855,
        "Средние по пяти разбиениям. Полоса показывает минимум и максимум между разбиениями.",
        fontsize=11,
        color="#375771",
    )
    epochs = np.arange(1, 7)
    for i, (ax, name, key) in enumerate(zip(axes.flat, names, MAIN), 1):
        for field, title, c in [
            ("train_loss", "Обучение", "#165c95"),
            ("val_loss", "Валидация", "#b04718"),
        ]:
            values = np.array(
                [[e[field] for e in r["curve"]] for r in stats["cv"][key]]
            )
            assert values.shape == (5, 6)
            ax.plot(
                epochs, values.mean(0), marker="o", ms=4, lw=2, color=c, label=title
            )
            ax.fill_between(
                epochs, values.min(0), values.max(0), color=c, alpha=0.10, lw=0
            )
        ax.set_xticks(epochs)
        ax.set_title(
            f"{i}. {name}",
            fontsize=11,
            loc="left",
            weight="bold",
            color="#162d45",
            pad=9,
        )
        ax.set_axisbelow(True)
        ax.spines[:].set_visible(False)
        ax.grid(axis="y", color="#dce5eb")
        ax.tick_params(colors="#375771", length=0, pad=5)
    fig.legend(
        *axes[0, 0].get_legend_handles_labels(),
        loc="lower left",
        bbox_to_anchor=(0.05, 0.015),
        ncol=2,
        frameon=False,
    )
    fig.text(
        0.46,
        0.046,
        "По горизонтали указаны эпохи. Масштаб по вертикали различается.",
        fontsize=10,
        color="#375771",
    )
    fig.savefig(OUT / "loss.png", dpi=160)
    plt.close(fig)


def bundle(name, files, flat):
    archive = CURRENT / name
    hashes = []
    with ZipFile(archive, "w", ZIP_DEFLATED, compresslevel=5) as z:
        for p in sorted(files):
            key = p.name if flat else str(p)
            assert p.is_file() and key not in z.namelist()
            hashes.append(f.data.file_hash(p) + "  " + key)
            z.write(p, key)
        z.writestr("SHA256SUMS", "\n".join(hashes) + "\n")
    with ZipFile(archive) as z:
        assert z.testzip() is None
    archive.with_suffix(".zip.sha256").write_text(
        f.data.file_hash(archive) + "  " + name + "\n"
    )
    print(archive, len(files), archive.stat().st_size)


def package():
    with threadpool_limits(limits=1):
        verify()
        verify_full()
    plot()
    inputs = [
        ROOT / "real_20k.jsonl",
        ROOT / "synthetic_20k.jsonl",
        CLEAN,
        CURRENT / "selection.json",
    ]
    bundle("RuReviews_data.zip", inputs, True)
    scripts = [
        HERE / (name + ".py")
        for name in (
            "decode",
            "full",
            "verify_full",
            "report_plots",
            "plots",
            "quality",
            "angles",
            "generate",
            "scenarios",
            "prepare",
            "assemble",
            "train",
            "refresh",
            "balance_check",
            "verify_current",
            "package_current",
            "semantic",
        )
    ]
    sources = [
        Path("src") / (name + ".py")
        for name in (
            "run_sources",
            "rureviews_data",
            "rureviews_experiment",
            "rureviews_synthetic",
            "rureviews_mix_experiment",
            "rureviews_low_data",
            "rureviews_generators",
            "review_generation",
            "final_reviews",
        )
    ]
    files = (
        inputs
        + scripts
        + sources
        + [
            Path("reports/final/sources.zip"),
            SHEET,
            CURRENT / "ozon_annotated.jsonl",
            SOURCE / "split.csv",
            SOURCE / "ozon_before_agreement.csv",
            ROOT / "real_ids.json",
            ROOT / "projection.npz",
            ROOT / "transformations.jsonl",
            ROOT / "semantic.json",
            ROOT / "similarity.json",
            ROOT / "screen_counts.json",
            ROOT / "audit_key.jsonl",
            ROOT / "audit_A.json",
            ROOT / "audit_B.json",
            ROOT / "results" / "machine_review.json",
            *(ROOT / "results").glob("reduced_predictions_*.csv"),
            HERE / "README.md",
            HERE / "Протокол.md",
            HERE / "Защита.md",
            HERE / "audit.xml",
            HERE / "analysis" / "projection.png",
            HERE / "analysis" / "quality.json",
            Path("requirements-final-text.txt"),
            HERE / "requirements-generation.txt",
            *(
                p
                for p in (CURRENT / "full").iterdir()
                if p.suffix in {".csv", ".json", ".joblib"}
            ),
            *(ROOT / "generation").glob("batch*.json"),
            *(
                p
                for p in OUT.iterdir()
                if p.suffix in {".csv", ".png", ".json", ".joblib"}
            ),
        ]
    )
    bundle("RuReviews_experiment.zip", files, False)


if __name__ == "__main__":
    package()
