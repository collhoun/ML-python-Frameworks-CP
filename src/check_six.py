"""Проверка прогнозов и сборка итоговых таблиц по шести вариантам в каждой серии"""

from pathlib import Path
import numpy as np
from threadpoolctl import threadpool_limits
from .run_sources import verify_input
from .verify_final import (
    OUT,
    TXT,
    IM,
    read,
    stats,
    file_hash,
    write_json,
    check_agreement,
    check_images,
)


def check_extra_images():
    image = read(OUT / "extra_images.json")
    verify_input(Path("src/extra_images.py"), image["script"])
    assert image["seed"] == 42 and image["epochs"] == 24
    assert all(len(v) == 5 for v in image["cv"].values())
    assert image["pretrained"] is False
    verify_input(Path("src/grid_detector.py"), image["detector"])
    assert image["splits"] == file_hash(IM / "splits.json")
    ip = read(IM / "extra_predictions.json")
    assert ip["ids"] == read(IM / "splits.json")["test"]["eval"]
    boxes = {r["id"]: r["box"] for r in read(IM / "manifest.json")["rows"]}
    y = np.array([boxes[i] for i in ip["ids"]], dtype="f")
    for key, n in [("all_joint", 3517), ("all_syn", 3350)]:
        assert (IM / (key + ".pt")).is_file()
        assert all(m["n_train"] == n for m in [*image["cv"][key], image["test"][key]])
        item = ip["predictions"][key]
        for field, p in [("clean", item), ("noisy", item["noisy"])]:
            b = np.array(p["box"], dtype="f")
            assert y.shape == b.shape == (2000, 4) and b.min() >= 0 and b.max() <= 1
            inter = (
                (np.minimum(y[:, 2:], b[:, 2:]) - np.maximum(y[:, :2], b[:, :2]))
                .clip(0)
                .prod(1)
            )
            union = sum((z[:, 2:] - z[:, :2]).prod(1) for z in [y, b]) - inter
            iou = inter / union
            np.testing.assert_allclose(iou, p["iou"], atol=1e-6)
            hits = np.cumsum(
                iou[np.argsort(-np.array(p["confidence"]), kind="stable")] >= 0.5
            )
            pr = hits / np.arange(1, len(hits) + 1)
            ap = np.mean(
                [
                    max(pr[hits / len(hits) >= t], default=0.0)
                    for t in np.linspace(0, 1, 101)
                ]
            )
            assert abs(ap - image["test"][key][field]["ap50"]) < 1e-7
    return image


def summarize_text(source, keys):
    result = []
    for name in keys:
        m = source["test"][name]
        result.append(
            dict(
                key=name,
                train=m["train_rows"],
                test=m["n_eval"],
                clean=m["macro_f1"],
                noisy=m["noisy_macro_f1"],
                cv=stats([v["macro_f1"] for v in source["cv"][name]]),
                fit_seconds=m["fit_seconds"],
            )
        )
    return result


def main():
    from experiments.ru20 import full, refresh, verify_current, verify_full

    if not __debug__:
        raise RuntimeError("Validation requires Python without -O")
    with threadpool_limits(limits=1):
        verify_current.verify()
        verify_full.verify()
    photo = check_images()
    extra = check_extra_images()
    raw = read(OUT / "images.json")
    agreement = check_agreement(
        TXT / "ozon_before_agreement.csv", [f"ozon-{i:03}" for i in range(1, 155)]
    )
    write_json(
        OUT / "checks.json",
        dict(
            images=photo,
            reviews=agreement,
            selection=read(refresh.CURRENT / "selection.json"),
        ),
    )
    images = []
    for k in ("base", "manual", "synthetic", "all_joint", "all_syn", "full_base"):
        m = (extra if k in extra["test"] else raw)["test"][k]
        if k in extra["test"]:
            cv = stats([x["clean"]["ap50"] for x in extra["cv"][k]])
        else:
            cv = photo["cv"].get(k, read(OUT / "image_control.json")["summary"]["base"])
        images.append(
            dict(
                key=k,
                train=m["n_train"],
                test=m["n_eval"],
                clean=m["clean"]["ap50"],
                noisy=m["noisy"]["ap50"],
                cv=cv,
                fit_seconds=m["fit_seconds"],
            )
        )
    small = read(refresh.OUT / "metrics.json")["reduced"]
    large = read(full.OUT / "metrics.json")
    results = dict(
        reviews=summarize_text(small, refresh.MAIN),
        reviews_full=summarize_text(large, full.MAIN),
        images=images,
    )
    write_json(OUT / "six.json", results)
    print(
        "Verified 6 + 6 review compositions and 6 detector compositions plus controls."
    )


if __name__ == "__main__":
    main()
