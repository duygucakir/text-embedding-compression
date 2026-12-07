from __future__ import annotations
import gc,os,time,contextlib
from .common import ROOT,embedding_dir,dataset_dir,read_json,write_json,fingerprint,file_hash,emit
from .data import guard_space,texts_batch
from .common import pause_checkpoint

def model_path(model,c,progress):
    from huggingface_hub import snapshot_download
    marker=ROOT/'cache/models'/f"{fingerprint([model['id'],model['revision']])}.json"
    if marker.exists():
        old=read_json(marker)
        if all((ROOT/p).exists() for p in old['weights']):return ROOT/old['path']
    guard_space(model['weight_bytes']*1.5,c['storage']);emit(progress,stage='download pinned model',model=model['id'])
    path=snapshot_download(model['id'],revision=model['revision'],cache_dir=ROOT/'cache/models/hub',
        allow_patterns=model['weight_files']+['*.json','*.txt','*.model','*.bpe','*.py','vocab.*','merges.*'],
        ignore_patterns=['onnx/*','openvino/*','*.onnx','*.h5','*.msgpack','*.ot'])
    from pathlib import Path
    write_json(marker,dict(path=str(Path(path).relative_to(ROOT)),weights=[str((Path(path)/p).relative_to(ROOT)) for p in model['weight_files']],revision=model['revision']))
    return path

def encode(payload,c,progress):
    import numpy as np
    if c.get('qa',{}).get('enabled'):
        manifest=read_json(dataset_dir(payload['dataset']['id'])/'manifest.json')
        return synthetic_encode(payload,c,manifest,progress)
    import torch
    from sentence_transformers import SentenceTransformer
    key,spec,m,d=payload['key'],payload['spec'],payload['model'],payload['dataset'];out=embedding_dir(key);out.mkdir(parents=True,exist_ok=True)
    manifest=read_json(dataset_dir(d['id'])/'manifest.json');n=manifest['n_docs' if spec['split']=='docs' else 'n_queries'];D=m['D'];chunk=c['encoding']['chunk_size']
    checkpoint=out/'checkpoint.json';partial=out/'embeddings.partial.npy';final=out/'embeddings.npy'
    signature=fingerprint(dict(spec=spec,manifest=manifest))
    old=read_json(checkpoint) if checkpoint.exists() else dict(signature=signature,completed={})
    if old['signature']!=signature:raise RuntimeError('Embedding checkpoint input changed; preserve old files and use a new run')
    guard_space(0 if partial.exists() else n*D*4+65536,c['storage'])
    if not partial.exists() and final.exists() and old['completed']:
        # Crash after atomic rename but before task acknowledgement.
        os.replace(final,partial)
    x=np.lib.format.open_memmap(partial,mode='r+' if partial.exists() else 'w+',dtype=np.float32,shape=(n,D))
    for name,digest in list(old['completed'].items()):
        start=int(name);end=min(n,start+chunk)
        import hashlib
        if hashlib.sha256(np.asarray(x[start:end]).tobytes()).hexdigest()!=digest:old['completed'].pop(name)
    path=model_path(m,c,progress);device=c['encoding']['device']
    if device=='auto':device='cuda' if torch.cuda.is_available() else ('mps' if torch.backends.mps.is_available() else 'cpu')
    model=SentenceTransformer(str(path),device=device,local_files_only=True,trust_remote_code=False)
    if c['encoding']['max_seq_length'] is not None:model.max_seq_length=c['encoding']['max_seq_length']
    actual_max=int(model.max_seq_length)
    if old.get('device') not in (None,device) or old.get('max_seq_length') not in (None,actual_max):raise RuntimeError('Encoder device or sequence length changed; refusing to mix embedding chunks')
    old.update(device=device,max_seq_length=actual_max);write_json(checkpoint,old)
    t0=time.perf_counter();encoded_now=0
    try:
        for start in range(0,n,chunk):
            pause_checkpoint()
            if str(start) in old['completed']:continue
            end=min(n,start+chunk);texts=texts_batch(d['id'],spec['split'],start,end)
            if spec['prefix']:texts=[spec['prefix']+s for s in texts]
            emit(progress,stage='encoding',model=m['id'],split=spec['split'],completed=start,total=n,device=device)
            a=model.encode(texts,prompt='',batch_size=c['encoding']['batch_size'],convert_to_numpy=True,normalize_embeddings=True,show_progress_bar=False).astype(np.float32)
            if a.shape!=(end-start,D) or not np.isfinite(a).all():raise ValueError('Invalid embedding shape/values')
            x[start:end]=a;x.flush()
            with partial.open('rb') as f:os.fsync(f.fileno())
            import hashlib
            old['completed'][str(start)]=hashlib.sha256(a.tobytes()).hexdigest();write_json(checkpoint,old);encoded_now+=end-start
            del a,texts
            # Encoding chunks are independently checkpointed measurement blocks.
        x.flush();del x;os.replace(partial,final)
        write_json(out/'complete.json',dict(spec=spec,input_signature=signature,n=n,D=D,device=device,max_seq_length=actual_max,encoded_this_attempt=encoded_now,encoding_s=time.perf_counter()-t0,chunk_rest_seconds=0,sha256=file_hash(final),norm='l2',dtype='float32'))
        return [final,out/'complete.json']
    finally:
        del model;gc.collect()
        if torch.cuda.is_available():torch.cuda.synchronize();torch.cuda.empty_cache()
        if hasattr(torch,'mps') and torch.backends.mps.is_available():
            with contextlib.suppress(Exception):torch.mps.synchronize();torch.mps.empty_cache()


def synthetic_encode(payload,c,manifest,progress):
    """QA only. Never selected by configs/complete.json."""
    import numpy as np
    out=embedding_dir(payload['key']);out.mkdir(parents=True,exist_ok=True)
    n=manifest['n_docs' if payload['spec']['split']=='docs' else 'n_queries'];D=payload['model']['D']
    # Query i has document i as a relevant nearest neighbour.
    rng=np.random.default_rng(c['seed']);all_docs=rng.normal(size=(manifest['n_docs'],D)).astype(np.float32)
    all_docs/=np.linalg.norm(all_docs,axis=1,keepdims=True)
    x=all_docs if payload['spec']['split']=='docs' else all_docs[:n]
    path=out/'embeddings.npy'
    with (out/'embeddings.npy.partial').open('wb') as f:np.save(f,x)
    os.replace(out/'embeddings.npy.partial',path)
    write_json(out/'complete.json',dict(n=n,D=D,sha256=file_hash(path),synthetic=True,spec=payload['spec']))
    return [path,out/'complete.json']
