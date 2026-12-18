"""Model files: fetched once from Hugging Face at a pinned revision, SHA-256 checked, kept in ~/.cache/miskal (MISKAL_HOME moves it)."""
import hashlib
import os
from pathlib import Path
import sys
import tempfile
import urllib.request

REPO = 'freyavoice/miskal-en'
REVISION = '498b3147c4750e775a09d7de59778cbc600a9b82'
_LEGACY_REVISION = '44eed05c0b7c4917732d62558785f8f7bef21139'
SHA256 = {
    'miskal-en.fry': '4e33219daf775b16fc2ea7decd5d8c689e833d67d9ad525382e9876e75b1030e',
    'miskal-en-lm.tlm': 'f1fb40d83faffa30197b8da262674967e274bce09cd88d2cea32729e2ae0053f',
    'spm-en-1024-v1.model': '277660be595c3c99abecbcc7b5375507920cf76a6a6d7f765389cd3331f74d4f',
}
# Decoder options of each model are the settings behind its reported scores (lct_load_json of the engine). threads: the default; the
# LM decode spends several cores for little speed above one.
MODELS = {
    'miskal-en': dict(model='miskal-en.fry', tokenizer='spm-en-1024-v1.model', lm=None, size='5.9 MB', threads=3,
                      options=dict(preset='tr', blank_bias=-0.5, ctc_weight=0.5)),
    'miskal-en-lm': dict(model='miskal-en.fry', tokenizer='spm-en-1024-v1.model', lm='miskal-en-lm.tlm', size='7.7 MB', threads=1,
                         options=dict(preset='en')),
}
DEFAULT_MODEL = 'miskal-en'


def files(model):
    """The file names a model needs."""
    if model not in MODELS: raise ValueError(f'unknown model {model!r} (one of: {", ".join(MODELS)})')
    spec = MODELS[model]
    return [f for f in (spec['model'], spec['tokenizer'], spec['lm']) if f]


def cache_root(cache_dir=None):
    return Path(cache_dir or os.getenv('MISKAL_HOME') or Path.home() / '.cache' / 'miskal').expanduser()


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def fetch(name, target):
    """Download one file of the pinned revision to `target` (atomic; nothing is left behind when the hash does not match)."""
    url = f'https://huggingface.co/{REPO}/resolve/{REVISION}/{name}'
    target.parent.mkdir(parents=True, exist_ok=True)
    handle, temporary = tempfile.mkstemp(dir=target.parent, suffix='.part')
    try:
        with os.fdopen(handle, 'wb') as out, urllib.request.urlopen(urllib.request.Request(url, headers={'User-Agent': 'miskal'}),
                                                                   timeout=60) as response:
            while block := response.read(1 << 20): out.write(block)
        if sha256(temporary) != SHA256[name]: raise OSError(f'{name}: the download from {url} is incomplete or altered (SHA-256)')
        os.replace(temporary, target)
    finally:
        if os.path.exists(temporary): os.unlink(temporary)


def download(model=DEFAULT_MODEL, cache_dir=None, quiet=False):
    """Local folder with the model's files; missing or damaged ones are downloaded."""
    folder = cache_root(cache_dir) / REVISION
    missing = [f for f in files(model) if not (folder / f).is_file() or sha256(folder / f) != SHA256[f]]
    # Reuse verified v1 files offline without sharing writable files between revisions.
    legacy = folder.parent / _LEGACY_REVISION
    for name in missing.copy():
        source = legacy / name.replace('.fry', '.lct2')
        if not source.is_file(): continue
        data = source.read_bytes()
        if hashlib.sha256(data).hexdigest() != SHA256[name]: continue
        folder.mkdir(parents=True, exist_ok=True)
        handle, temporary = tempfile.mkstemp(dir=folder, suffix='.part')
        try:
            with os.fdopen(handle, 'wb') as out: out.write(data)
            os.replace(temporary, folder / name)
        finally:
            Path(temporary).unlink(missing_ok=True)
        missing.remove(name)
    if missing and not quiet:
        print(f'miskal: downloading {model} ({MODELS[model]["size"]}, once) from huggingface.co/{REPO} to {folder}', file=sys.stderr,
              flush=True)
    for name in missing: fetch(name, folder / name)
    return folder
