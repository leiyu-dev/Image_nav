"""Collect the reproducible coursework files and verify the local ZIP."""
import hashlib
import json
from pathlib import Path
import re
from urllib.parse import unquote
from zipfile import ZipFile, ZIP_DEFLATED


ROOT = Path(__file__).resolve().parents[1]
PREFIX = 'go2_gs_image_nav/'
BATCHES = ('base', 'compare1', 'compare2', 'frozen', 'blind', 'slip', 'gain', 'extended', 'external2')


def contents():
    paths = set(ROOT.glob('*.py'))
    for name in ('README.md', 'requirements-repro.txt', 'pyproject.toml', 'run.sh', '任务要求与文档2.pdf'):
        paths.add(ROOT/name)
    for folder in ('assets', 'config', 'gsnav', 'scripts', 'tests', 'docs'):
        paths.update(p for p in (ROOT/folder).rglob('*')
                     if p.is_file() and '__pycache__' not in p.parts and p.suffix != '.pyc')
    for name in BATCHES:
        folder = ROOT/'runs'/'third'/name
        paths.add(folder/'results.jsonl')
        paths.update(folder.glob('*.json'))
    for file in tuple(paths):
        if file.suffix != '.md':
            continue
        for url in re.findall(r'\]\(([^)]+)\)', file.read_text()):
            if '://' in url or url.startswith('#'):
                continue
            target = (file.parent/unquote(url.split('#')[0])).resolve()
            if not target.is_relative_to(ROOT) or not target.exists():
                raise ValueError(f'Invalid link in {file.name}: {url}')
            if target.is_file() and target.is_relative_to(ROOT/'runs/repro'):
                paths.add(target)
            if target.is_file() and target not in paths:
                raise ValueError(f'Unpackaged link in {file.name}: {url}')
    return sorted(paths)


def main():
    output = ROOT/'runs/submission/Go2-ImageNav.zip'
    output.parent.mkdir(parents=True, exist_ok=True)
    paths = contents()
    results = [json.loads(line) for line in (ROOT/'docs/final/results.jsonl').read_text().splitlines()]
    traces = [p for p in paths if p.is_relative_to(ROOT/'runs/third') and p.suffix == '.json']
    if len(results) != 594 or len(traces) != len(results):
        raise ValueError('Run all batches and summarize the paired results first')
    checkpoints = {hashlib.sha256(p.read_bytes()).hexdigest() for p in (ROOT/'assets/gsnav').glob('*.pt')}
    if checkpoints != {r['policy'] for r in results}:
        raise ValueError('Archived benchmarks and checkpoints do not match')
    temp = output.with_suffix('.partial')
    with ZipFile(temp, 'w', ZIP_DEFLATED, compresslevel=2) as package:
        for path in paths:
            package.write(path, PREFIX + path.relative_to(ROOT).as_posix())
    with ZipFile(temp) as package:
        damaged = package.testzip()
        if damaged:
            raise ValueError(f'Corrupt entry {damaged}')
    temp.replace(output)
    print(output, len(paths), 'files,', output.stat().st_size, 'bytes')


if __name__ == '__main__':
    main()
