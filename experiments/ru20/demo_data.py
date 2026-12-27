"""Подготовка примеров для демонстрации по сохранённым прогнозам и весам"""

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import HashingVectorizer

ROOT = Path(__file__).resolve().parents[2]


def main():
    dataset = ROOT / "data/ru20_final/full"
    demo = ROOT / "reports/final/current/demo.npz"
    vectorizer, model = joblib.load(dataset / "base.joblib")
    expected = HashingVectorizer(
        analyzer="char", ngram_range=(3, 4), n_features=2**17, dtype=np.float32
    )
    assert vectorizer.get_params() == expected.get_params()
    test = pd.read_csv(dataset / "predictions_-1.csv")
    assert len(test) == 16928 and test.source_id.is_unique
    text = {
        key: test[key].to_numpy(dtype=str) for key in ["sentiment", "base", "all_synth"]
    }
    images = ROOT / "data/final/images"
    pred = json.loads((images / "predictions.json").read_text())
    manifest = json.loads((images / "manifest.json").read_text())["rows"]
    lookup = {row["id"]: i for i, row in enumerate(manifest) if row["part"] == "test"}
    assert len(lookup) == 2000 and set(pred["ids"]) == set(lookup)
    indices = [lookup[k] for k in pred["ids"]]
    image = {
        "actual": np.array([manifest[i]["box"] for i in indices], dtype=np.float32)
    }
    for case in ["full_base", "full_synthetic"]:
        for name in ["box", "confidence", "iou"]:
            image[case + "_" + name] = np.asarray(pred["predictions"][case][name])
    # Берём первые шесть кадров в том же порядке и разрешении, что и при оценке IoU
    image["examples"] = np.load(
        images / "pixels.npy", mmap_mode="r", allow_pickle=False
    )[indices[:6]]
    np.savez_compressed(
        demo,
        weights=model.coef_,
        intercept=model.intercept_,
        classes=model.classes_.astype(str),
        **text,
        **image,
    )
    with np.load(demo, allow_pickle=False) as data:
        x = expected.transform(
            ["Всё отлично, куплю ещё", "Не понравилось", "Ткань хлопок"]
        )
        logits = x @ data["weights"].T + data["intercept"]
        assert np.allclose(logits, model.decision_function(x))
        assert np.array_equal(data["classes"][logits.argmax(1)], model.predict(x))


if __name__ == "__main__":
    main()
