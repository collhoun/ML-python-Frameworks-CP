"""Render the report in isolation, using real page starts for the contents."""
from datetime import datetime, timezone
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
from zipfile import ZipFile

from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_TAB_ALIGNMENT, WD_TAB_LEADER
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.opc.constants import RELATIONSHIP_TYPE as RT
from docx.shared import Cm, Pt
from lxml import etree as ET
from pypdf import PdfReader


def links(doc, items):
    line = doc.add_paragraph()
    fmt = line.paragraph_format
    fmt.first_line_indent = Cm(0)
    fmt.alignment = WD_ALIGN_PARAGRAPH.CENTER
    fmt.line_spacing = 1.15
    fmt.space_after = Pt(4)
    for i, (title, url) in enumerate(items):
        if i:
            line.add_run('     ')
        link = OxmlElement('w:hyperlink')
        link.set(qn('r:id'), line.part.relate_to(url, RT.HYPERLINK, is_external=True))
        run = line.add_run(title)
        run.underline = True
        run.font.size = Pt(12)
        link.append(run._r)
        line._p.append(link)


def contents_rows(report, anchor):
    rows = []
    for p in list(report.doc.paragraphs):
        if not p.style.name.startswith('Heading') or p.text in {
                'СОДЕРЖАНИЕ', 'СПИСОК ИСПОЛНИТЕЛЕЙ', 'РЕФЕРАТ'}:
            continue
        title = p.text
        if title.startswith('ПРИЛОЖЕНИЕ'):
            letter, name = title.split('\n', 1)
            title = f'Приложение {letter.split()[1]} (справочное). {name}'
        elif not title[0].isdigit():
            title = title.capitalize()
        line = report.doc.add_paragraph()
        fmt = line.paragraph_format
        fmt.first_line_indent = Cm(0.55 if p.style.name == 'Heading 2' else 0)
        fmt.space_after = Pt(1)
        fmt.alignment = WD_ALIGN_PARAGRAPH.LEFT
        fmt.line_spacing = 1.04
        fmt.tab_stops.add_tab_stop(Cm(16.35), WD_TAB_ALIGNMENT.RIGHT, WD_TAB_LEADER.DOTS)
        line.add_run(title + '\t')
        page = line.add_run('00')
        anchor._p.addnext(line._p)
        anchor = line
        rows.append((p.text, page))
    return rows


def _normalize(text):
    return re.sub(r'[^0-9а-яёa-z]', '', text.lower())


def _save(doc, path, pages, word_count):
    # Word's default template has stale extended properties.
    raw = path.with_suffix('.draft.docx')
    doc.save(raw)
    with ZipFile(raw) as src, ZipFile(path, 'w') as dst:
        for member in src.infolist():
            blob = src.read(member)
            if member.filename == 'docProps/app.xml':
                app = ET.fromstring(blob)
                for child in list(app):
                    tag = ET.QName(child).localname
                    if tag == 'Pages':
                        child.text = str(pages)
                    elif tag == 'Words':
                        child.text = str(word_count)
                    elif tag in {'Characters', 'CharactersWithSpaces', 'Lines', 'Paragraphs',
                                 'HeadingPairs', 'TitlesOfParts', 'TotalTime', 'AppVersion', 'Application'}:
                        app.remove(child)
                blob = ET.tostring(app, encoding='UTF-8', xml_declaration=True, standalone=True)
            dst.writestr(member, blob)


def render(report, output):
    office = os.environ.get('SOFFICE') or shutil.which('soffice') or shutil.which('libreoffice')
    if not office:
        raise RuntimeError('Укажите путь к LibreOffice в переменной SOFFICE.')
    doc = report.doc
    props = doc.core_properties
    props.comments = ''
    props.created = props.modified = datetime.now(timezone.utc)
    props.last_modified_by = ''
    rows = contents_rows(report, report.contents)
    with tempfile.TemporaryDirectory(prefix='coursework-') as tmp:
        path = Path(tmp) / 'report.docx'
        pdf = path.with_suffix('.pdf')
        env = os.environ.copy()
        fonts = Path("/System/Library/Fonts/Supplemental")
        if "FONTCONFIG_FILE" not in env and (fonts / "Times New Roman.ttf").is_file():
            config = path.parent / "fonts.conf"
            config.write_text(f'<fontconfig><dir>{fonts}</dir><cachedir>{path.parent}/cache</cachedir></fontconfig>')
            env["FONTCONFIG_FILE"] = str(config)
        words = pages = 0
        for _ in range(5):
            report.counts.text = (f'Объём отчёта — {pages} с., {report.figures} рис., '
                                  f'{report.tables} табл., 8 источников, 7 приложений.')
            _save(doc, path, pages, words)
            pdf.unlink(missing_ok=True)
            subprocess.run([office, '-env:UserInstallation=' + (path.parent / 'office').as_uri(),
                            '--headless', '--convert-to', 'pdf', '--outdir', tmp, str(path)],
                           check=True, timeout=150, stdout=subprocess.PIPE, env=env)
            reader = PdfReader(pdf)
            texts = [p.extract_text() for p in reader.pages]
            norm = [_normalize(t) for t in texts]
            nwords = sum(len(t.split()) for t in texts)
            stable = pages == len(texts) and nwords == words
            pages, words = len(texts), nwords
            pos = next(i for i, t in enumerate(norm) if t.lstrip('0123456789').startswith('содержание')) + 1
            for title, number in rows:
                key = _normalize(title)
                match = next((i for i in range(pos, pages) if key in norm[i]), None)
                if match is None:
                    raise ValueError(f'Не найден заголовок в PDF: {title}')
                pos = match
                stable &= number.text == str(pos+1)
                number.text = str(pos+1)
            if stable:
                for source in (path, pdf):
                    shutil.copyfile(source, output / ('Курсовая работа' + source.suffix))
                print(f'{pages} pages, {len(rows)} contents entries, {report.figures} figures, {report.tables} tables')
                return
        raise ValueError('Не удалось стабилизировать номера страниц.')
