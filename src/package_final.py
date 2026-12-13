"""Build local archives with relative paths. Never upload them automatically."""
from pathlib import Path
import argparse
import hashlib
import json
from zipfile import ZipFile, ZIP_DEFLATED, ZIP_STORED

ROOT = Path('data/final/archives')
TEXT = Path('data/final/text')
IMAGES = Path('data/final/images')
MANUAL = Path('data/annotation/barcodes')


def photo_for_archive(path):
    """Keep the original JPEG scan and its orientation, without camera metadata."""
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
    tasks = json.loads(path.read_text(encoding='utf8'))
    for task in tasks:
        for item in task['annotations']:
            person = item.get('completed_by')
            if isinstance(person, dict):
                item['completed_by'] = person['id']
    return json.dumps(tasks, ensure_ascii=False).encode('utf8')


def members(paths):
    for path in map(Path,paths):
        if not path.exists():
            raise FileNotFoundError(path)
        for p in sorted(path.rglob('*')) if path.is_dir() else [path]:
            if p.is_file() and not p.is_symlink() and not any(x.startswith('.') or x=='__pycache__' for x in p.parts):
                yield p


def package(name,paths):
    ROOT.mkdir(exist_ok=True,parents=True)
    dest=ROOT/(name+'.zip')
    stage=dest.with_suffix('.tmp')
    files=sorted(set(members(paths)))
    with ZipFile(stage,'w',compression=ZIP_DEFLATED,compresslevel=4) as z:
        for p in files:
            if p.parent == MANUAL/'images':
                z.writestr(p.as_posix(),photo_for_archive(p),compress_type=ZIP_STORED)
                continue
            if MANUAL/'exports' in p.parents:
                z.writestr(p.as_posix(),anonymous_export(p))
                continue
            store=p.suffix.lower() in {'.zip','.jpg','.jpeg','.png','.docx','.pdf','.joblib'}
            z.write(p,arcname=p.as_posix(),compress_type=ZIP_STORED if store else ZIP_DEFLATED)
    with ZipFile(stage) as z:
        if z.testzip() or z.namelist()!=[p.as_posix() for p in files]:
            raise ValueError('Archive verification failed')
    stage.replace(dest)
    with dest.open('rb') as f:
        digest=hashlib.file_digest(f,'sha256').hexdigest()
    dest.with_suffix('.sha256').write_text(digest+'  '+dest.name+'\n')
    print(dest,len(files),dest.stat().st_size,digest,flush=True)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('part',choices=['reviews','barcodes','project','all'],default='all',nargs='?')
    which=parser.parse_args().part
    if which in ['all','reviews']:
        package('reviews',['data/women-clothing-accessories.3-class.balanced.csv',
                'data/annotation/reviews/ozon_snapshot.json','data/annotation/reviews/independent/blind_A.json',
                'data/annotation/reviews/independent/blind_B.json',TEXT])
    if which in ['all','barcodes']:
        package('barcodes',['data/sources/barcode_bb.zip','data/synthetic/barcodes/full_3200',
                'data/annotation/barcodes/images','data/annotation/barcodes/exports/annotator_1/barcodes_annotator_1.json',
                'data/annotation/barcodes/exports/annotator_2/barcodes_annotator_2.json',IMAGES])
    if which in ['all','project']:
        scripts=['barcode_experiments','barcode_synthesis','blind_reviews','corpus_quality','final_report','final_reviews',
                 'final_visuals','grid_control','grid_detector','package_final','review_generation','rureviews_data',
                 'rureviews_experiment','rureviews_generators','rureviews_low_data','rureviews_mix_experiment',
                 'rureviews_synthetic','verify_final']
        package('coursework',['README.md','requirements-coursework.txt','requirements-final-text.txt',
            'materials/dataset_checks/kaist_bbox_examples.png','materials/dataset_checks/kaist_bbox_check.json',
            'docs/annotation','docs/eda_barcodes','docs/data_provenance.md','reports/figures','reports/final',
            'reports/rureviews_mix_20k/audit_labels.json','reports/rureviews_mix_20k/results.json',
            'reports/rureviews_mix_20k/audit_summary.json',
            *[Path('src')/(s+'.py') for s in scripts]])


if __name__=='__main__':
    main()
