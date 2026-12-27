"""Сборка и проверка трёх архивов с путями от корня проекта"""
import argparse
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZIP_STORED, ZipFile, ZipInfo

BASE = Path(__file__).resolve().parents[1]
ROOT = BASE / 'data/final/archives'
TEXT = Path('data/final/text')
IMAGES = Path('data/final/images')
MANUAL = Path('data/annotation/barcodes')
SYNTHETIC = Path('data/synthetic/barcodes/full_3200')
REPORT = Path('reports/final')


def reviews():
    """Проверенная выгрузка и исходный CSV RuReviews"""
    archive = BASE / "data/ru20_final/RuReviews_experiment.zip"
    with ZipFile(archive) as bundle:
        for row in bundle.read("SHA256SUMS").decode().splitlines():
            digest, filename = row.split("  ", 1)
            path = Path(filename)
            if path.is_absolute() or ".." in path.parts:
                raise ValueError(f"Unexpected file name: {filename}")
            with (BASE / path).open("rb") as source:
                if hashlib.file_digest(source, "sha256").hexdigest() != digest:
                    raise ValueError(f"Run experiments.ru20.package_current again for {filename}")
            if path.parts[0] == "data":
                yield path
    yield Path("data/women-clothing-accessories.3-class.balanced.csv")


def barcodes():
    yield Path('data/sources/barcode_bb.zip')
    for person in (1, 2):
        yield MANUAL / f'exports/annotator_{person}/barcodes_annotator_{person}.json'
    # Нужны обе копии для сверки исходных номеров заданий
    for i in range(1, 173):
        options = [MANUAL / 'images' / f'new_barcode_{i}.{ext}' for ext in ('jpg', 'jpeg')]
        matches = [p for p in options if (BASE / p).is_file()]
        if len(matches) != 1:
            raise ValueError(f'Expected one JPEG for new_barcode_{i}, found {matches}')
        yield matches[0]
    for name in ('classes.txt', 'manifest.json', 'preview.png'):
        yield SYNTHETIC / name
    for i in range(1, 3201):
        yield SYNTHETIC / 'images' / f'synthetic_barcode_{i:05}.jpg'
        yield SYNTHETIC / 'labels' / f'synthetic_barcode_{i:05}.txt'
    for name in ('manifest.json', 'pixels.npy', 'splits.json', 'predictions.json', 'extra_predictions.json'):
        yield IMAGES / name
    for model in ('base', 'manual', 'synthetic', 'joint', 'full_base', 'full_synthetic', 'all_joint', 'all_syn'):
        yield IMAGES / f'{model}.pt'


def coursework(include_notes=False):
    if include_notes:
        yield REPORT / "Выступление.md"
        yield REPORT / "Защита.md"
        yield REPORT / "protocols/README.md"
        for path in sorted((BASE / REPORT / "protocols").glob("[0-9][0-9]_*.md")):
            yield path.relative_to(BASE)
    for name in (
        'README.md', 'pyproject.toml', 'uv.lock', 'requirements-coursework.txt', 'requirements-final-text.txt',
        'scripts/start_label_studio.sh', 'notebooks/01_rureviews_eda.ipynb', 'notebooks/02_barcodes_eda.ipynb',
        'docs/data_provenance.md', 'docs/eda_summary.md', 'reports/eda_metrics.json', 'reports/environment.txt',
    ):
        yield Path(name)
    for module in (
        'barcode_experiments', 'barcode_synthesis', 'blind_reviews', 'assemble_barcodes', 'source_features', 'image_loss', 'plot_losses', 'run_sources', 'check_six', 'corpus_quality',
        'extra_images', 'final_report', 'final_reviews', 'final_visuals',
        'grid_control', 'grid_detector', 'package_final', 'report_layout', 'review_experiments',
        'review_generation', 'review_language', 'review_synthesis', 'rureviews_data', 'rureviews_experiment',
        'rureviews_generators', 'rureviews_low_data', 'rureviews_mix_experiment', 'rureviews_synthetic', 'verify_final',
    ):
        yield Path('src') / f'{module}.py'
    for name in (
        'README.md', 'codebook.md', 'barcodes.md', 'barcodes.xml', 'reviews.xml', 'reviews_with_rating.xml',
        'kaist_bbox_examples.png', 'kaist_bbox_check.json',
    ):
        yield Path('docs/annotation') / name
    for name in ('README.md', 'data_provenance.md', 'environment.txt', 'eda_metrics.json'):
        yield Path('docs/eda_barcodes') / name
    for pattern in ('docs/eda_barcodes/tables/[a-z]*.tsv', 'docs/eda_barcodes/figures/[0-9][0-9]_*.png',
                    'reports/figures/[0-9][0-9]_*.png'):
        yield from (p.relative_to(BASE) for p in BASE.glob(pattern))
    for name in (
        'Курсовая работа.docx', 'Курсовая работа.pdf', 'Протокол.md',
        'README.md', 'sources.zip', 'checks.json', 'fid.json', 'image_control.json', 'source_features.json',
        'image_loss.json', 'figures/image_losses.png', 'figures/validation_losses.png',
        'extra_images.json', 'images.json', 'six.json', 'logs/control.log', 'logs/detector.log',
        'logs/extra_images.txt', 'figures/examples.png', 'figures/image_umap.png',
    ):
        yield REPORT / name
    for pattern in ('reports/final/current/*.csv', 'reports/final/current/*.png',
                    'reports/final/current/*.json', 'experiments/ru20/*.md',
                    'experiments/ru20/analysis/*.json', 'experiments/ru20/analysis/angles.png',
                    'experiments/ru20/analysis/projection.png'):
        yield from (p.relative_to(BASE) for p in BASE.glob(pattern))
    exp = Path('experiments/ru20')
    for module in ('full', 'verify_full', 'refresh', 'verify_current', 'package_current',
                   'plots', 'report_plots', 'balance_check', 'quality', 'angles', 'assemble', 'prepare',
                   'generate', 'semantic', 'scenarios', 'decode', 'train'):
        yield exp / (module + '.py')
    yield exp / 'requirements-generation.txt'
    yield exp / 'audit.xml'
    for i in (27, 2, 3):
        yield REPORT / 'figures' / f'scibox_{i}.jpg'
    yield exp / 'defense_plots.py'
    yield exp / 'demo_data.py'
    yield Path('notebooks/07_defense.ipynb')
    yield REPORT / 'current/demo.npz'
    yield REPORT / 'Графики.pdf'
    yield REPORT / 'Графики.zip'


def photo_for_archive(path):
    """Оставляем исходный JPEG и ориентацию кадра, убираем метаданные камеры"""
    from PIL import Image
    with Image.open(path) as image:
        if image.format != 'JPEG':
            raise ValueError(f'Unexpected photo format: {path}')
        orientation = image.getexif().get(274)
        markers = image.applist
    raw = path.read_bytes()
    for tag, payload in markers:
        if tag == 'APP0' or (tag == 'APP2' and payload.startswith(b'ICC_PROFILE')):
            continue
        code = 0xfe if tag == 'COM' else 0xe0 + int(tag[3:])
        block = bytes([0xff, code]) + (len(payload) + 2).to_bytes(2, 'big') + payload
        if block not in raw:
            raise ValueError(f'Unexpected metadata in {path}')
        raw = raw.replace(block, b'', 1)
    if orientation is not None:
        exif = Image.Exif()
        exif[274] = orientation
        payload = exif.tobytes()
        raw = raw[:2] + b'\xff\xe1' + (len(payload) + 2).to_bytes(2, 'big') + payload + raw[2:]
    return raw


def anonymous_export(path):
    """Результаты и время разметки без профилей пользователей и служебных полей"""
    tasks = json.loads(path.read_text(encoding='utf8'))
    for task in tasks:
        task['drafts'] = []
        task['comment_authors'] = []
        task['meta'] = {}
        for item in task['annotations']:
            person = item.get('completed_by')
            if isinstance(person, dict):
                item['completed_by'] = person['id']
    return json.dumps(tasks, ensure_ascii=False).encode('utf8')


def public_content(path):
    source = BASE / path
    if path.parent == MANUAL / 'images':
        return photo_for_archive(source)
    if MANUAL / 'exports' in path.parents:
        return anonymous_export(source)
    # Для воспроизведения анализа достаточно версий библиотек
    if path == Path('reports/eda_metrics.json'):
        metrics = json.loads(source.read_text(encoding='utf8'))
        metrics['environment'].pop('executable', None)
        return (json.dumps(metrics, indent=2, ensure_ascii=False) + '\n').encode('utf8')
    if path == Path('reports/environment.txt'):
        lines = source.read_bytes().splitlines(keepends=True)
        return b''.join(line for line in lines if not line.startswith(b'executable='))
    return None


def package(name, paths, output_dir):
    files = sorted(paths, key=Path.as_posix)
    for path in files:
        source = BASE / path
        if source.resolve(strict=True) != source or not source.is_file():
            raise ValueError(f'Not a regular project file: {path}')
    output_dir.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(dir=output_dir) as tmp:
        stage = Path(tmp) / f'{name}.zip'
        with ZipFile(stage, 'w', compression=ZIP_DEFLATED, compresslevel=4) as z:
            for path in files:
                source = BASE / path
                member = path.as_posix()
                store = path.suffix.lower() in {'.zip', '.jpg', '.jpeg', '.png', '.docx', '.pdf', '.joblib'}
                mode = ZIP_STORED if store else ZIP_DEFLATED
                payload = public_content(path)
                if payload is None:
                    z.write(source, member, compress_type=mode)
                else:
                    info = ZipInfo.from_file(source, member)
                    z.writestr(info, payload, compress_type=mode)
        with ZipFile(stage) as z:
            if z.namelist() != [p.as_posix() for p in files] or z.testzip() is not None:
                raise ValueError(f'Archive verification failed: {name}')
        with stage.open('rb') as f:
            digest = hashlib.file_digest(f, 'sha256').hexdigest()
        checksum = stage.with_suffix('.sha256')
        checksum.write_text(f'{digest}  {stage.name}\n', encoding='ascii')
        dest = output_dir / stage.name
        stage.replace(dest)
        checksum.replace(dest.with_suffix('.sha256'))
    print(dest, len(files), dest.stat().st_size, digest, flush=True)


def main():
    parts = {'reviews': reviews, 'barcodes': barcodes, 'project': coursework}
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('part', choices=[*parts, 'all'], default='all', nargs='?')
    parser.add_argument('--output-dir', type=Path, default=ROOT)
    parser.add_argument('--include-notes', action='store_true',
                        help='Включить локальный протокол диалогов и материалы выступления')
    args = parser.parse_args()
    for part, inputs in parts.items():
        if args.part in ('all', part):
            paths = coursework(args.include_notes) if inputs is coursework else inputs()
            package(inputs.__name__, paths, args.output_dir)


if __name__ == '__main__':
    main()
