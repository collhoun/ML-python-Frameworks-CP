"""Итоги слепой проверки синтетики языковой моделью отдельно от оценок отзывов Ozon"""

import json
import hashlib
from .generate import ROOT, LABELS
from .angles import ART


def run():
    report = json.loads((ROOT / "results" / "machine_review.json").read_text())
    assert (
        report["hash"]
        == hashlib.sha256((ROOT / "audit_A.json").read_bytes()).hexdigest()
    )
    key = {
        x["audit_id"]: x
        for x in map(json.loads, (ROOT / "audit_key.jsonl").read_text().splitlines())
    }
    assert (
        len(key)
        == len(report["rows"])
        == len(set(x["audit_id"] for x in report["rows"]))
        == 120
    )
    summary = {}
    for method in ("qwen", "synonym", "back_translation"):
        bylabel = {}
        for sentiment in (*LABELS, "all"):
            matches = [
                x
                for x in report["rows"]
                if key[x["audit_id"]]["method"] == method
                and sentiment in ("all", key[x["audit_id"]]["sentiment"])
            ]
            bylabel[sentiment] = {
                "n": len(matches),
                "tone_matches": sum(
                    x["tone"] == key[x["audit_id"]]["sentiment"] for x in matches
                ),
                "natural": sum(x["natural"] for x in matches),
                "unclear": sum(x["tone"] == "unclear" for x in matches),
            }
        summary[method] = bylabel
    ART.mkdir(exist_ok=True)
    (ART / "quality.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(summary)


if __name__ == "__main__":
    run()
