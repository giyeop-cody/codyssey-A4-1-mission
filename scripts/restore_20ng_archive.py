"""Restore sklearn's cache from the official, SHA-verified original archive."""
from pathlib import Path
import hashlib
import json
import sys
from urllib.request import urlopen
from sklearn.datasets import _twenty_newsgroups as ng

ROOT = Path(__file__).resolve().parents[1]
URL = 'https://people.csail.mit.edu/jrennie/20Newsgroups/20news-bydate.tar.gz'

def restore():
    archive = ROOT / 'data/20news-bydate.tar.gz'
    archive.parent.mkdir(parents=True, exist_ok=True)
    if archive.exists():
        content = archive.read_bytes()
    else:
        with urlopen(URL, timeout=60) as response:
            content = response.read()
    digest = hashlib.sha256(content).hexdigest()
    if digest != ng.ARCHIVE.checksum:
        raise ValueError('20 Newsgroups original archive SHA256 mismatch')
    if not archive.exists():
        archive.write_bytes(content)
    original = ng.ARCHIVE
    try:
        ng.ARCHIVE = original._replace(url=archive.resolve().as_uri())
        ng.fetch_20newsgroups(subset='all', data_home=str(ROOT / 'data/sklearn'))
    finally:
        ng.ARCHIVE = original
    report = dict(url=URL, sklearn_url=original.url, sha256=digest,
                  bytes=len(content), checksum_matches_sklearn=True,
                  scope='Original archive restored; corpus oracle is a separate execution.')
    (ROOT / 'reports/20ng-original-input.json').write_text(
        json.dumps(report, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(report), flush=True)

if __name__ == '__main__':
    restore()
