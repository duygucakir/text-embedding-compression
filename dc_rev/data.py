from __future__ import annotations
import contextlib, gzip, hashlib, json, os, time, zipfile,itertools
from pathlib import Path
from .common import ROOT, dataset_dir, atomic_bytes, write_json, read_json, write_gzip_json, read_gzip_json, file_hash, emit, PauseRequested

class DiskSpaceError(RuntimeError): pass

def guard_space(extra_bytes, storage):
    import shutil
    u=shutil.disk_usage(ROOT);reserve=max(int(storage['reserve_gib']*1024**3),int(u.total*storage['reserve_volume_fraction']))
    if u.free < reserve + int(extra_bytes*storage['safety_factor']):raise DiskSpaceError('Insufficient disk space before artifact allocation')

def download(url,path,bound,storage,progress=None):
    """Resumable HTTP, stable URL/ETag checks, durable .partial; no external cache writes."""
    import requests
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    receipt=path.with_suffix(path.suffix+'.download.json');partial=path.with_suffix(path.suffix+'.partial');meta=path.with_suffix(path.suffix+'.partial.json')
    if path.exists() and receipt.exists():
        r=read_json(receipt)
        if r['url']==url and r['bytes']==path.stat().st_size and r['sha256']==file_hash(path):return path
    for attempt in range(3):
      try:
        n=partial.stat().st_size if partial.exists() else 0
        old=read_json(meta) if meta.exists() else {}
        if old and old.get('url')!=url:raise RuntimeError('Partial download belongs to another URL')
        headers={'Range':f'bytes={n}-'} if n else {}
        if n and old.get('etag'):headers['If-Range']=old['etag']
        with requests.get(url,headers=headers,stream=True,timeout=(20,120)) as r:
            if r.status_code==416:
                # Cannot infer completeness safely: restart THIS task-owned partial.
                n=0;partial.unlink(missing_ok=True);continue
            r.raise_for_status()
            if n and r.status_code!=206:n=0
            length=int(r.headers.get('Content-Length',0));total=n+length
            if total>bound:raise DiskSpaceError(f'Download exceeds declared byte bound: {url}')
            guard_space(max(length,1),storage)
            write_json(meta,dict(url=url,etag=r.headers.get('ETag'),total=total))
            with partial.open('ab' if n else 'wb') as f:
                since_check=0
                for block in r.iter_content(2*1024*1024):
                    from .common import pause_checkpoint
                    pause_checkpoint()
                    if block:
                        f.write(block);n+=len(block);since_check+=len(block)
                        if n>bound:raise DiskSpaceError('Streaming download exceeds disk bound')
                        if since_check>=64*1024*1024:
                            f.flush();os.fsync(f.fileno());guard_space(max(total-n,1),storage);since_check=0
                            emit(progress,stage='download',bytes=n,total_bytes=total)
                f.flush();os.fsync(f.fileno())
            if length and n!=total:raise IOError('Incomplete HTTP payload')
        os.replace(partial,path);write_json(receipt,dict(url=url,bytes=path.stat().st_size,sha256=file_hash(path)));meta.unlink(missing_ok=True);return path
      except (DiskSpaceError,PauseRequested):raise
      except Exception:
        if attempt==2:raise
        time.sleep(2**attempt)

def json_lines(path):
    opener=gzip.open if str(path).endswith('.gz') else open
    with opener(path,'rt',encoding='utf-8') as f:
        for line in f:
            if line.strip():yield json.loads(line)

def load_qrels(path,style,id_map):
    """Keep the source judgments, including relevant documents absent from its corpus.

    Negative IDs <= -2 represent unretrievable judged documents, never FAISS IDs or
    the -1 ranking padding. They stay in ideal DCG/recall/MAP denominators. Dropping
    them or their queries would inflate benchmark scores and alter the test set.
    """
    rels={};missing={};missing_rows=[];rows=0
    with path.open(encoding='utf-8') as f:
        for line in f:
            if not line.strip():continue
            fields=line.rstrip('\n').split() if style=='miracl' else line.rstrip('\n').split('\t')
            if fields[0] in ('query-id','query_id'):continue
            if style=='miracl':qid,_,cid,score=fields
            else:qid,cid,score=fields[:3]
            score=int(score);rows+=1
            if cid in id_map:index=id_map[cid]
            else:
                if cid not in missing:
                    index=-(len(missing)+2)
                    if index<-(2**31):raise ValueError('Missing qrels IDs exceed int32 range')
                    missing[cid]=index
                index=missing[cid];missing_rows.append(dict(query_id=qid,document_id=cid,relevance=score,virtual_index=index))
            rels.setdefault(qid,{})[str(index)]=score
    audit=dict(policy='preserve_source_judgments_with_unretrievable_negative_ids',qrels_rows=rows,missing_documents=len(missing),missing_judgment_rows=len(missing_rows),missing_positive_judgment_rows=sum(x['relevance']>0 for x in missing_rows),affected_queries=len({x['query_id'] for x in missing_rows}),queries_without_retrievable_positive=sum(any(v>0 for v in r.values()) and not any(int(k)>=0 and v>0 for k,v in r.items()) for r in rels.values()),padding_id=-1,missing_id_max=-2)
    return rels,audit,missing_rows

def prepare(dataset,c,progress):
    import numpy as np
    d=dataset;out=dataset_dir(d['id']);out.mkdir(parents=True,exist_ok=True);raw=out/'raw';raw.mkdir(exist_ok=True)
    bound=d['disk_bound_bytes'];guard_space(bound,c['storage']);sources=[]
    if d['kind']=='synthetic':
        return synthetic_prepare(d,c)
    if d['kind']=='beir':
        archive=download(d['source'],raw/'source.zip',bound,c['storage'],progress);sources.append(d['source'])
        extracted=raw/'beir';extracted.mkdir(exist_ok=True)
        with zipfile.ZipFile(archive) as z:
            names=z.namelist()
            for member in names:
                if Path(member).name in ('corpus.jsonl','queries.jsonl','test.tsv'):
                    dst=(extracted/member).resolve()
                    if extracted.resolve() not in dst.parents:raise ValueError('Unsafe archive path')
                    dst.parent.mkdir(parents=True,exist_ok=True)
                    tmp=dst.with_suffix(dst.suffix+'.partial')
                    with z.open(member) as src,tmp.open('wb') as f:
                        for block in iter(lambda:src.read(2*1024*1024),b''):f.write(block)
                        f.flush();os.fsync(f.fileno())
                    os.replace(tmp,dst)
        corp=next(extracted.rglob('corpus.jsonl'));queries=next(extracted.rglob('queries.jsonl'));qrels=next(extracted.rglob('test.tsv'));style='beir'
    elif d['kind']=='hf_beir':
        prefix=f"https://huggingface.co/datasets/{d['repo']}/resolve/{d['revision']}/"
        corp=download(prefix+'corpus.jsonl',raw/'corpus.jsonl',bound,c['storage'],progress)
        queries=download(prefix+'queries.jsonl',raw/'queries.jsonl',bound,c['storage'],progress)
        qrels=download(prefix+'qrels/test.tsv',raw/'test.tsv',bound,c['storage'],progress);sources=[prefix];style='beir'
    elif d['kind']=='miracl':
        lang=d['language'];cp=f"https://huggingface.co/datasets/miracl/miracl-corpus/resolve/{d['corpus_revision']}/miracl-corpus-v1.0-{lang}/"
        qp=f"https://huggingface.co/datasets/miracl/miracl/resolve/{d['qrels_revision']}/miracl-v1.0-{lang}/"
        parts=d['corpus_files'];corp=[download(cp+part,raw/part,bound,c['storage'],progress) for part in parts]
        queries=download(qp+f'topics/topics.miracl-v1.0-{lang}-dev.tsv',raw/'queries.tsv',bound,c['storage'],progress)
        qrels=download(qp+f'qrels/qrels.miracl-v1.0-{lang}-dev.tsv',raw/'qrels.tsv',bound,c['storage'],progress);sources=[cp+part for part in parts]+[qp];style='miracl'
    else:raise ValueError(d['kind'])
    ids=[];offsets=[];seen=set();target=out/'corpus.jsonl';temp=out/'corpus.jsonl.partial'
    with temp.open('wb') as f:
        for i,obj in enumerate(itertools.chain.from_iterable(json_lines(part) for part in (corp if isinstance(corp,list) else [corp]))):
            cid=str(obj.get('_id',obj.get('docid',obj.get('id'))))
            if cid in seen:raise ValueError('Duplicate corpus ID '+cid)
            seen.add(cid);ids.append(cid);offsets.append(f.tell())
            title=(obj.get('title') or '').strip();text=(obj.get('text') or '').strip();text=(title+' '+text).strip() if title else text
            f.write((json.dumps(dict(id=cid,text=text),ensure_ascii=False)+'\n').encode())
            if i%10000==0:
                from .common import pause_checkpoint
                pause_checkpoint();emit(progress,stage='prepare corpus',documents=i)
        offsets.append(f.tell());f.flush();os.fsync(f.fileno())
    os.replace(temp,target)
    if len(ids)!=d['n_docs']:raise ValueError(f"Corpus document count mismatch: expected {d['n_docs']}, got {len(ids)}")
    if len(ids)>=2**31:raise ValueError('Corpus exceeds int32 document-ID contract')
    id_map={cid:i for i,cid in enumerate(ids)}
    rels,qrels_audit,missing_judgments=load_qrels(qrels,style,id_map)
    if style=='beir':qdict={str(x.get('_id',x.get('id'))):x['text'] for x in json_lines(queries)}
    else:
        qdict={}
        with queries.open(encoding='utf-8') as f:
            for line in f:
                qid,text=line.rstrip('\n').split('\t',1);qdict[qid]=text
    qrows=[dict(id=qid,text=text,self_doc=id_map.get(qid,-1)) for qid,text in qdict.items() if qid in rels]
    if set(rels)-set(qdict):raise ValueError('Missing labelled query text')
    if not ids or not qrows:raise ValueError('Empty corpus or evaluation split')
    if len(qrows)!=d['n_queries']:raise ValueError(f"Evaluation query count mismatch: expected {d['n_queries']}, got {len(qrows)}")
    write_gzip_json(out/'doc_ids.json.gz',ids);write_gzip_json(out/'queries.json.gz',qrows);write_gzip_json(out/'qrels.json.gz',rels)
    with (out/'offsets.npy.partial').open('wb') as f:np.save(f,np.asarray(offsets,dtype=np.int64));f.flush();os.fsync(f.fileno())
    os.replace(out/'offsets.npy.partial',out/'offsets.npy')
    manifest=dict(dataset=d,n_docs=len(ids),n_queries=len(qrows),sources=sources,corpus_sha256=file_hash(target),qrels_sha256=file_hash(out/'qrels.json.gz'),query_sha256=file_hash(out/'queries.json.gz'),split=d['split'],qrels_integrity=qrels_audit,created_at=time.time())
    write_gzip_json(out/'missing_qrels_judgments.json.gz',missing_judgments)
    if missing_judgments:print('Source qrels/corpus mismatch preserved for evaluation: '+json.dumps(qrels_audit),flush=True)
    write_json(out/'manifest.json',manifest)
    return [out/x for x in ['manifest.json','corpus.jsonl','offsets.npy','doc_ids.json.gz','queries.json.gz','qrels.json.gz','missing_qrels_judgments.json.gz']]

def texts_batch(dataset,split,start,end):
    import numpy as np
    directory=dataset_dir(dataset)
    if split=='queries':return [x['text'] for x in read_gzip_json(directory/'queries.json.gz')[start:end]]
    offsets=np.load(directory/'offsets.npy',mmap_mode='r');rows=[]
    with (directory/'corpus.jsonl').open('rb') as f:
        f.seek(int(offsets[start]))
        for _ in range(start,end):rows.append(json.loads(f.readline())['text'])
    return rows

def evaluation_data(dataset):
    out=dataset_dir(dataset);q=read_gzip_json(out/'queries.json.gz');rels=read_gzip_json(out/'qrels.json.gz')
    return q,[{int(k):v for k,v in rels[x['id']].items()} for x in q]


def synthetic_prepare(d,c):
    import numpy as np
    out=dataset_dir(d['id']);out.mkdir(parents=True,exist_ok=True);offsets=[]
    with (out/'corpus.jsonl').open('wb') as f:
        for i in range(d['n_docs']):offsets.append(f.tell());f.write((json.dumps(dict(id=f'doc{i}',text=f'Synthetic QA document {i}'))+'\n').encode())
        offsets.append(f.tell())
    np.save(out/'offsets.npy',np.array(offsets,dtype=np.int64));write_gzip_json(out/'doc_ids.json.gz',[f'doc{i}' for i in range(d['n_docs'])])
    write_gzip_json(out/'queries.json.gz',[dict(id=f'q{i}',text=f'Query {i}',self_doc=-1) for i in range(d['n_queries'])])
    write_gzip_json(out/'qrels.json.gz',{f'q{i}':{str(i):1} for i in range(d['n_queries'])})
    write_json(out/'manifest.json',dict(n_docs=d['n_docs'],n_queries=d['n_queries'],dataset=d,synthetic=True,corpus_sha256=file_hash(out/'corpus.jsonl')))
    return [p for p in out.glob('*') if p.is_file()]
