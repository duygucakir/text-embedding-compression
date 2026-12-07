from __future__ import annotations
import contextlib, hashlib, json, os, tempfile, time, gzip
from pathlib import Path

ROOT = Path(os.environ.get('DC_REV_ROOT', Path(__file__).resolve().parents[1])).resolve()
SCHEMA_VERSION = 1

def fingerprint(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(',', ':'), ensure_ascii=False).encode()).hexdigest()[:24]

def file_hash(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b''): h.update(block)
    return h.hexdigest()

def atomic_bytes(path, data):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    fd, temp = tempfile.mkstemp(prefix=path.name + '.', suffix='.partial', dir=path.parent)
    try:
        with os.fdopen(fd, 'wb') as f: f.write(data); f.flush(); os.fsync(f.fileno())
        os.replace(temp, path)
        with contextlib.suppress(OSError):
            dfd = os.open(path.parent, os.O_RDONLY); os.fsync(dfd); os.close(dfd)
    finally:
        with contextlib.suppress(FileNotFoundError): os.unlink(temp)

def write_json(path, obj): atomic_bytes(path, json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False).encode())
def read_json(path): return json.loads(Path(path).read_text())
def write_gzip_json(path, obj): atomic_bytes(path, gzip.compress(json.dumps(obj, ensure_ascii=False, separators=(',', ':')).encode(), mtime=0))
def read_gzip_json(path): return json.loads(gzip.decompress(Path(path).read_bytes()))
def atomic_npz(path, **arrays):
    import numpy as np
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, suffix='.partial', delete=False) as f:
        name=f.name
        try: np.savez_compressed(f, **arrays); f.flush(); os.fsync(f.fileno())
        except BaseException: os.unlink(name); raise
    os.replace(name,path)

def dataset_dir(dataset): return ROOT/'cache/datasets'/dataset

def actual_prefix(model, protocol, split):
    if protocol == 'raw': return ''
    family=model['family']
    if family=='e5': return 'passage: ' if split=='docs' else 'query: '
    if family in ('arctic','mxbai_large') and split=='queries': return 'Represent this sentence for searching relevant passages: '
    return ''

def embedding_spec(config, model, dataset, protocol, split):
    # Protocol LABEL deliberately excluded: equal inputs share equal artifacts.
    return dict(model=model['id'], revision=model['revision'], dataset=dataset['id'],
                dataset_fingerprint=fingerprint(dataset), split=split,
                prefix=actual_prefix(model,protocol,split), normalize=True, dtype='float32',
                max_seq_length=config['encoding']['max_seq_length'], batch_size=config['encoding']['batch_size'],
                device=config['encoding']['device'], implementation=config['implementation_version'], source_hash=config.get('source_fingerprint'),environment=config.get('runtime'))

def embedding_key(config,model,dataset,protocol,split): return fingerprint(embedding_spec(config,model,dataset,protocol,split))
def embedding_dir(key): return ROOT/'cache/embeddings'/key

def emit(progress_file, **state):
    if progress_file: write_json(progress_file, dict(timestamp=time.time(), **state))

class PauseRequested(Exception): pass

def pause_checkpoint():
    if (ROOT/'state/pause.request').exists():raise PauseRequested('Paused at a safe checkpoint')

def scientific_source_hash():
    source=Path(__file__).resolve().parent
    names=['common.py','data.py','encode.py','engine.py','metrics.py','plan.py','analysis.py','worker.py','state.py','runner.py']
    return fingerprint({name:hashlib.sha256((source/name).read_bytes()).hexdigest() for name in names})


def runtime_identity():
    import importlib.metadata,platform,sys
    names=['numpy','scipy','scikit-learn','torch','faiss-cpu','sentence-transformers','transformers','tokenizers']
    return dict(python=sys.version.split()[0],architecture=platform.machine(),packages={name:importlib.metadata.version(name) for name in names})
