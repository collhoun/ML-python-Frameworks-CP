"""Подготовка отдельных наборов заданий для Label Studio без подсказок и ответов"""

from pathlib import Path
import json
from xml.etree import ElementTree as ET
import zipfile
from .generate import ROOT

GUIDE = """Разметка Ozon, отзывы № 155–174

1. Создайте отдельный проект в Label Studio. На вкладке Labeling Setup переключитесь в Code и вставьте текст файла reviews_with_rating.xml.
2. На вкладке Data Import выберите файл JSON из этого архива. Нажмите Save. Проверьте, что появилось 20 заданий.
3. Нажмите Label All Tasks. Прочитайте весь отзыв о покупке, учтите доставку и обслуживание. Отвечайте самостоятельно. Во время длительных перерывов закройте задание.
4. В качестве исходной метки возьмите отрицательную для 1–2 звёзд, нейтральную для 3, положительную для 4–5. Если текст явно расходится с оценкой или в нём поровну плюсов и минусов, можно сдвинуться на один соседний класс. Небольшая претензия при явной похвале не отменяет положительную оценку. Для короткого описания свойства без оценки оставьте исходную метку по звёздам.
5. Если звёзд нет, ориентируйтесь на текст. Выберите отрицательную метку для жалобы, положительную для похвалы, нейтральную для описания или равновесия плюсов и минусов. Если смысл определить нельзя, выберите «Недостаточно смысла» и поясните причину.
6. Подтвердите каждое решение кнопкой Submit. Не подгоняйте распределение под квоты. Перед обсуждением сохраните полную выгрузку Export → JSON с длительностью работы над заданиями. Сохраните её под именем {p}.json.
"""


def make(audit=False):
    ROOT.mkdir(parents=True, exist_ok=True)
    source = Path("data/annotation/reviews/independent")
    xml = (
        Path("experiments/ru20/audit.xml")
        if audit
        else Path("docs/annotation/reviews_with_rating.xml")
    )
    ET.parse(xml)
    key = "audit_id" if audit else "review_id"
    allowed = {key, "review_text"} if audit else {key, "review_text", "rating_text"}
    name = "quality" if audit else "ozon"
    ids = set(range(1, 121)) if audit else set(range(155, 175))
    queues = []
    for p in "AB":
        path = ROOT / f"audit_{p}.json" if audit else source / f"extra_blind_{p}.json"
        tasks = json.loads(path.read_text())
        assert len(tasks) == len(ids) and all(
            set(t) == {"data"} and set(t["data"]) == allowed for t in tasks
        )
        queue = {t["data"][key]: t["data"] for t in tasks}
        assert set(queue) == ids
        queues.append(queue)
        dest = ROOT / f"{name}_{p}.zip"
        with zipfile.ZipFile(dest, "w", compression=zipfile.ZIP_DEFLATED) as z:
            z.write(path, path.name)
            z.write(xml, xml.name)
            if audit:
                guide = f"""Выборочная оценка качества текстов

Создайте отдельный проект Label Studio. В Labeling Setup → Code вставьте текст файла audit.xml. Загрузите audit_{p}.json. Проверьте, что появилось 120 заданий.
Для каждого отзыва независимо укажите впечатление по тексту и естественность. Если невозможно понять смысл, отметьте это. Если текст звучит как реальный покупательский отзыв, даже с опечатками, выберите «Да». Для обрывков, явных противоречий и бессмысленных сочетаний выберите «Нет». Смешанное впечатление без выраженного перевеса считайте нейтральным.
Сохраните результаты через Export → JSON в файл quality_{p}.json до обсуждения с другим участником.
"""
            else:
                guide = GUIDE.format(p=p)
            z.writestr("Инструкция.txt", guide)
        with zipfile.ZipFile(dest) as z:
            assert not z.testzip() and len(z.namelist()) == 3
        print(dest, len(queue))
    assert queues[0] == queues[1] and list(queues[0]) != list(queues[1])


if __name__ == "__main__":
    make()
    if (ROOT / "audit_A.json").exists():
        make(True)
