"""Check authorized Kaggle input files against pinned Hub metadata."""
import hashlib
import json
from pathlib import Path
from design import MODELS

def manifest(name, revision):
    import urllib.request
    url = f'https://huggingface.co/api/models/{name}/revision/{revision}?blobs=true'
    with urllib.request.urlopen(url,timeout=60) as response:
        data = json.load(response)
    if data['sha'] != revision or data['id'] != name:
        raise ValueError('Hub revision or model mismatch')
    entries = {}
    for f in data['siblings']:
        filename = f['rfilename']
        if '/' in filename or not filename.endswith(('.json','.model','.safetensors')):
            continue
        if 'lfs' in f:
            entries[filename] = ('sha256', f['size'], f['lfs']['sha256'])
        else:
            entries[filename] = ('git', f['size'], f['blobId'])
    return entries

def fingerprint(entries):
    return hashlib.sha256(json.dumps(entries,sort_keys=True).encode()).hexdigest()

def check(root, entries):
    root = Path(root)
    if not root.is_dir():
        raise ValueError('Missing authorized input directory')
    files = {p.name for p in root.iterdir() if p.name.endswith(('.json','.model','.safetensors'))}
    if files != set(entries):
        raise ValueError(f'Unexpected model file set: {sorted(files ^ set(entries))}')
    for filename,(kind,size,expected) in sorted(entries.items()):
        path = root/filename
        if path.stat().st_size != size:
            raise ValueError('Size mismatch: '+filename)
        h = hashlib.sha256() if kind=='sha256' else hashlib.sha1(f'blob {size}\0'.encode())
        with path.open('rb') as src:
            for block in iter(lambda:src.read(8*1024*1024),b''):
                h.update(block)
        if h.hexdigest()!=expected:
            raise ValueError('Content mismatch: '+filename)
    return fingerprint(entries)

if __name__=='__main__':
    for name,rev in MODELS[2:]:
        entries = manifest(name,rev)
        print(name,len(entries),sum(e[1] for e in entries.values()))
