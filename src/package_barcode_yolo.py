"""Упаковка кода и подготовленных данных для запуска YOLO в Google Colab"""

import argparse
import json
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

from barcode_yolo import digest


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, default=Path('data/barcode_yolo'))
    p.add_argument('--output', type=Path, default=Path('data/barcode_audit/barcodes_training_bundle.zip'))
    args = p.parse_args()
    manifest = json.loads((args.root / 'manifest.json').read_text(encoding='utf-8'))
    files = [Path('requirements-barcodes.txt'), Path('data/models/yolo11n.pt')]
    files += [Path('src')/name for name in ('barcode_yolo.py', 'barcode_experiments.py', 'barcode_synthesis.py')]
    files += [args.root/'manifest.json']
    files += sorted((args.root/'labels').rglob('*.txt'))
    files += [args.root/row['image'] for row in manifest['rows'].values()]
    for row in manifest['rows'].values():
        if digest(args.root/row['image']) != row['prepared_sha256']:
            raise ValueError(f"Changed prepared image {row['image']}")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    pending = args.output.with_suffix('.tmp')
    with ZipFile(pending, 'w', compression=ZIP_DEFLATED, compresslevel=1) as archive:
        for file in files:
            archive.write(file, file.as_posix())
        archive.writestr('bundle_manifest.json', json.dumps({
            'dataset_sha256': digest(args.root/'manifest.json'), 'files': len(files),
            'source_sha256': {str(f): digest(f) for f in files if f.suffix == '.py'},
            'usage': 'coursework training; real single_test images are evaluation only'}, indent=2))
    pending.replace(args.output)
    with ZipFile(args.output) as archive:
        bad = archive.testzip()
        if bad:
            raise ValueError(f'Corrupt archive member: {bad}')
    print(json.dumps({'archive': str(args.output), 'bytes': args.output.stat().st_size,
                      'sha256': digest(args.output), 'files': len(files)}, indent=2))


if __name__ == '__main__':
    main()
