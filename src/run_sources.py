"""Проверка кода по снимку исходников на дату обучения"""

import ast
import hashlib
from pathlib import Path
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
SNAPSHOT = ROOT / "reports/final/sources.zip"


def calculation_tree(source: bytes) -> str:
    """Сравниваем структуру программы без комментариев, форматирования и документации"""
    tree = ast.parse(source)
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            if ast.get_docstring(node, clean=False) is not None:
                node.body.pop(0)
    return ast.dump(tree, include_attributes=False)


def verify_input(path: Path, expected: str) -> None:
    """Проверяем файлы данных побайтно, для переоформленных программ сверяем обе версии"""
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() == expected:
            return
    if path.suffix != ".py":
        raise ValueError(f"Изменились входные данные {path}")
    key = path.resolve().relative_to(ROOT).as_posix()
    with ZipFile(SNAPSHOT) as archive:
        original = archive.read(key)
    if hashlib.sha256(original).hexdigest() != expected:
        raise ValueError(f"Исходник {key} отличается от версии в журнале")
    if calculation_tree(original) != calculation_tree(path.read_bytes()):
        raise ValueError(f"Изменился расчётный код {key}")
