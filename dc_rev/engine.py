from __future__ import annotations
import contextlib,gc,os,time,tempfile,shutil,platform
from pathlib import Path
import numpy as np
from .common import ROOT,embedding_dir,dataset_dir,read_json,write_json,read_gzip_json,atomic_npz,emit,file_hash,fingerprint
from .data import evaluation_data,guard_space
from .metrics import per_query_metrics,overlap,remove_self,legacy_ndcg

def normalize(x):
    x=np.asarray(x,dtype=np.float32);return np.ascontiguousarray(x/np.maximum(np.linalg.norm(x,axis=1,keepdims=True),1e-12))
def load_embedding(key):
    p=embedding_dir(key);meta=read_json(p/'complete.json');x=np.load(p/'embeddings.npy',mmap_mode='r',allow_pickle=False)
    if x.shape!=(meta['n'],meta['D']) or x.dtype!=np.float32:raise ValueError('Embedding manifest mismatch')
    return x

def geometry(x,seed):
    rng=np.random.default_rng(seed);n=min(len(x),5000);a=np.asarray(x[rng.choice(len(x),n,replace=False)] if len(x)>n else x,dtype=np.float64);a=a/np.maximum(np.linalg.norm(a,axis=1,keepdims=True),1e-15);mean=a.mean(0)
    pair=(float(np.square(a.sum(0)).sum())-float(np.square(a).sum()))/max(n*(n-1),1)
    p=(a>0).mean(0);h=-(p*np.log2(np.maximum(p,1e-15))+(1-p)*np.log2(np.maximum(1-p,1e-15)))
    return dict(sample_n=n,seed=seed,mean_pairwise_cosine=pair,mean_norm=float(np.linalg.norm(mean)),sign_entropy_mean=float(h.mean()),sign_balance_mean=float((2*np.minimum(p,1-p)).mean()))

def fit(payload,c,progress):
    from sklearn.decomposition import PCA
    key=payload['doc_key'];x=load_embedding(key);emit(progress,stage='fit full PCA',documents=len(x),dimensions=x.shape[1]);t=time.perf_counter()
    pca=PCA(n_components=None,svd_solver='full',whiten=False,random_state=c['seed']);pca.fit(x);elapsed=time.perf_counter()-t
    path=ROOT/'cache/pca'/f'{key}.npz';atomic_npz(path,components=pca.components_.astype(np.float32),mean=pca.mean_.astype(np.float32),variance=pca.explained_variance_ratio_.astype(np.float64),singular_values=pca.singular_values_.astype(np.float64))
    v=pca.explained_variance_ratio_.astype(float);effective=float(np.exp(-np.sum(v*np.log(np.maximum(v,1e-30)))))
    meta=path.with_suffix('.json');write_json(meta,dict(doc_key=key,fit_s=elapsed,geometry=geometry(x,c['seed']),effective_rank=effective,d95=int(np.searchsorted(np.cumsum(v),.95)+1),n_documents=len(x),D=x.shape[1],solver='full',mean_centered=True))
    return [path,meta]

def transform(payload,c,progress):
    p=payload;v=p['variant'];method=v['method'];docs=load_embedding(p['doc_key']);q=load_embedding(p['query_key']);t=time.perf_counter();aux={};meta={};n_original=len(docs)
    if p.get('experiment')=='drift':
        other=load_embedding(p['donor_doc_key']);n=max(1,int(len(other)*p['drift_fraction']));rng=np.random.default_rng(c['seed']);sel=rng.permutation(len(other))[:n]
        mapping_key=fingerprint([p['dataset']['id'],p['donor_dataset'],p['drift_fraction'],c['seed'],read_json(dataset_dir(p['dataset']['id'])/'manifest.json')['corpus_sha256'],read_json(dataset_dir(p['donor_dataset'])/'manifest.json')['corpus_sha256']]);mapping=ROOT/'cache/drift_mappings'/f'{mapping_key}.npz'
        if not mapping.exists():atomic_npz(mapping,donor_indices=sel.astype(np.int32),source_count=np.array([len(docs)],dtype=np.int32))
        meta['augmented_corpus_mapping']=str(mapping.relative_to(ROOT));docs=np.concatenate([docs,np.asarray(other[sel])],axis=0);meta.update(drift_added_documents=n,drift_fraction_of_donor=p['drift_fraction'],drift_donor=p['donor_dataset'],original_documents=n_original)
    pcamethod=method.startswith('pca') or method=='rotate_binary' or v.get('match_variance')
    if pcamethod:
        if p.get('drift_mode')=='refit':
            from sklearn.decomposition import PCA
            tfit=time.perf_counter();pca=PCA(n_components=None,svd_solver='full',random_state=c['seed']).fit(docs);components=pca.components_.astype(np.float32);mean=pca.mean_.astype(np.float32);variance=pca.explained_variance_ratio_;meta['refit_s']=time.perf_counter()-tfit
        else:
            key=p.get('source_doc_key',p['doc_key']);f=np.load(ROOT/'cache/pca'/f'{key}.npz');components=f['components'];mean=f['mean'];variance=f['variance']
        budget=v.get('variance',v.get('match_variance'));d=int(np.searchsorted(np.cumsum(variance),budget)+1) if budget else docs.shape[1];d=min(d,len(components))
        if v.get('match_variance'):
            docs=normalize(docs[:,:d]);q=normalize(q[:,:d]);meta['matched_pca_dimensions']=d
        else:
            projection=components[:d].T
            if method=='rotate_binary':docs=np.ascontiguousarray(docs@projection,dtype=np.float32);q=np.ascontiguousarray(q@projection,dtype=np.float32);aux=dict(matrix=projection)
            else:
                docs=normalize((docs-mean)@projection);tq=time.perf_counter();q_projected=(q-mean)@projection;meta['query_projection_s']=time.perf_counter()-tq;q=normalize(q_projected);aux=dict(matrix=projection,mean=mean)
            meta['variance_budget']=budget
    elif method in ('center','center_binary'):
        mean=docs.mean(axis=0,dtype=np.float64).astype(np.float32);docs=normalize(docs-mean);q=normalize(q-mean);aux=dict(mean=mean)
    elif method=='trunc':
        docs=np.ascontiguousarray(docs[:,:v['d']]);q=np.ascontiguousarray(q[:,:v['d']])
        if v.get('normalize'):docs=normalize(docs);q=normalize(q)
    elif method=='random_select':
        cols=np.random.default_rng(v['seed']).choice(docs.shape[1],v['d'],replace=False);docs=normalize(docs[:,cols]);q=normalize(q[:,cols]);aux=dict(columns=cols.astype(np.int32))
    elif method=='random_projection':
        rng=np.random.default_rng(v['seed']);proj=rng.normal(size=(docs.shape[1],v['d'])).astype(np.float32)/np.sqrt(v['d']);docs=normalize(docs@proj);q=normalize(q@proj);aux=dict(matrix=proj)
    if method=='trunc' and v.get('normalize') and docs.shape[1] in p['model'].get('documented_shortening_dims',[]):
        meta['documented_shortening_interface']='Prefix truncation followed by L2 normalization; equivalent to SentenceTransformers truncate_embeddings + normalization'
        meta['model_card_source']=p['model'].get('protocol_source')
    docs=np.ascontiguousarray(docs,dtype=np.float32);q=np.ascontiguousarray(q,dtype=np.float32)
    meta.update(transform_s=time.perf_counter()-t,n_documents=len(docs),n_queries=len(q),D=docs.shape[1]);return docs,q,aux,meta

def build_index(docs,variant,seed):
    import faiss
    name=variant['method'];D=docs.shape[1]
    binary=name in ('binary','pca_binary','center_binary','rotate_binary')
    if binary:
        if D%8:raise ValueError('Binary dimensionality must be divisible by 8; pad sign vectors first')
        idx=faiss.IndexBinaryFlat(D);idx.add(np.packbits(docs>0,axis=1));return idx,'binary'
    if name in ('int8','pca_int8','sq4','sq6','fp16'):
        qt={'sq4':faiss.ScalarQuantizer.QT_4bit,'sq6':faiss.ScalarQuantizer.QT_6bit,'fp16':faiss.ScalarQuantizer.QT_fp16}.get(name,faiss.ScalarQuantizer.QT_8bit)
        idx=faiss.IndexScalarQuantizer(D,qt,faiss.METRIC_INNER_PRODUCT);idx.train(docs)
    elif name in ('pq','opq'):
        pq=faiss.IndexPQ(D,variant['m'],variant['bits'],faiss.METRIC_INNER_PRODUCT);pq.pq.cp.seed=seed;pq.pq.cp.niter=25
        if name=='opq':
            rot=faiss.OPQMatrix(D,variant['m']);rot.niter=25
            # Share specified codebook size, including QA 4-bit configurations.
            codebook=faiss.ProductQuantizer(D,variant['m'],variant['bits']);codebook.cp.seed=seed;rot.pq=codebook
            idx=faiss.IndexPreTransform(rot,pq);idx._dc_references=(rot,pq,codebook)
        else:idx=pq
        if len(docs)<2**variant['bits']:raise ValueError('Insufficient documents to train PQ codebooks')
        train=docs if len(docs)<=65536 else docs[np.random.default_rng(seed).choice(len(docs),65536,replace=False)]
        idx.train(np.ascontiguousarray(train))
    elif name=='hnsw':
        idx=faiss.IndexHNSWFlat(D,variant['M'],faiss.METRIC_INNER_PRODUCT);idx.hnsw.efConstruction=variant['efConstruction'];idx.hnsw.efSearch=variant['efSearch'];idx.hnsw.rng=faiss.RandomGenerator(seed)
    else:idx=faiss.IndexFlatIP(D)
    idx.add(docs);return idx,'float'

def search(idx,q,k,backend):
    import faiss
    k=min(k,idx.ntotal)
    if backend=='binary':
        dist,ids=idx.search(np.ascontiguousarray(np.packbits(q>0,axis=1)),k);scores=q.shape[1]-2*dist.astype(np.float32)
    else:scores,ids=idx.search(q,k)
    return ids,scores

def search_all(idx,q,k,backend,qrows,progress):
    ids=[];values=[];own=np.array([x['self_doc'] for x in qrows]);batch=64
    for start in range(0,len(q),batch):
        from .common import pause_checkpoint
        pause_checkpoint()
        a,b=search(idx,q[start:start+batch],k+1,backend);a,b=remove_self(a,b,own[start:start+batch],k);ids.append(a);values.append(b)
        emit(progress,stage='quality search',completed=min(start+batch,len(q)),total=len(q))
    return np.concatenate(ids),np.concatenate(values)

def index_bytes(idx,backend,temp):
    import faiss
    temp.mkdir(parents=True,exist_ok=True);p=temp/'index.faiss'
    if backend=='binary':faiss.write_index_binary(idx,str(p))
    else:faiss.write_index(idx,str(p))
    n=p.stat().st_size;p.unlink();return n

def hnsw_build(payload,c,progress):
    """One deterministic, durable graph per document embedding/M/construction setting."""
    import faiss
    p=payload;faiss.omp_set_num_threads(p['build_threads']);docs=load_embedding(p['doc_key'])
    emit(progress,stage='build shared HNSW',documents=len(docs),M=p['M'],threads=p['build_threads'])
    guard_space(len(docs)*(docs.shape[1]*4+p['M']*12+128)+65536,c['storage'])
    t=time.perf_counter();idx,_=build_index(docs,dict(method='hnsw',M=p['M'],efConstruction=p['efConstruction'],efSearch=16),p['seed']);build_s=time.perf_counter()-t
    path=ROOT/'cache/hnsw'/f"{p['index_key']}.faiss";path.parent.mkdir(parents=True,exist_ok=True);tmp=path.with_suffix('.faiss.partial')
    faiss.write_index(idx,str(tmp))
    with tmp.open('rb') as f:os.fsync(f.fileno())
    os.replace(tmp,path)
    meta=path.with_suffix('.json');write_json(meta,dict(index_key=p['index_key'],doc_key=p['doc_key'],M=p['M'],efConstruction=p['efConstruction'],seed=p['seed'],build_threads=p['build_threads'],n_documents=len(docs),D=docs.shape[1],build_s=build_s,index_bytes=path.stat().st_size))
    return [path,meta]

def load_shared_hnsw(payload,n,D):
    import faiss
    p=payload;path=ROOT/'cache/hnsw'/f"{p['index_key']}.faiss";meta=read_json(path.with_suffix('.json'))
    expected=dict(doc_key=p['doc_key'],M=p['variant']['M'],efConstruction=p['variant']['efConstruction'],n_documents=n,D=D,index_key=p['index_key'])
    if any(meta[k]!=v for k,v in expected.items()):raise ValueError('Shared HNSW metadata mismatch')
    t=time.perf_counter();idx=faiss.read_index(str(path));elapsed=time.perf_counter()-t
    if idx.ntotal!=n or idx.d!=D:raise ValueError('Shared HNSW index shape mismatch')
    idx.hnsw.efSearch=p['variant']['efSearch']
    return idx,meta,elapsed

def timing(idx,q,backend,threads,batch,k,c,progress,full=False):
    import faiss
    from threadpoolctl import threadpool_limits
    threads=min(threads,os.cpu_count() or 1);faiss.omp_set_num_threads(threads)
    count=c['timing'].get('single_query_sample',c['timing']['query_sample']) if batch==1 else c['timing']['query_sample']
    sample=q if full else q[np.random.default_rng(c['seed']).choice(len(q),min(len(q),count),replace=False)]
    if full:batch=len(sample)
    durations=[];passes=[]
    with threadpool_limits(limits=threads):
        for _ in range(c['timing']['warmups']):
            for start in range(0,len(sample),batch):search(idx,sample[start:start+batch],k,backend)
        for repeat in range(c['timing']['repeats']):
            from .common import pause_checkpoint
            pause_checkpoint();total=0
            for start in range(0,len(sample),batch):
                t=time.perf_counter();search(idx,sample[start:start+batch],k,backend);dt=time.perf_counter()-t;durations.append((dt,min(batch,len(sample)-start)));total+=dt
            passes.append(total);emit(progress,stage='timing',repeat=repeat+1,repeats=c['timing']['repeats'],queries=len(sample),threads=threads,batch_size=batch)
    batch_ms=np.array([x[0]*1000 for x in durations]);amortized=np.array([x[0]*1000/x[1] for x in durations])
    return dict(threads=threads,batch_size=batch,n_queries=len(sample),top_k=k,warmups=c['timing']['warmups'],repeats=c['timing']['repeats'],mode='legacy_full_batch' if full else ('single_query' if batch==1 else 'batched_throughput'),batch_s_median=float(np.median(passes)),per_query_s_median=float(np.median(passes)/len(sample)),queries_per_second=float(len(sample)/np.median(passes)),batch_latency_ms={n:float(np.percentile(batch_ms,p)) for n,p in [('median',50),('p95',95),('p99',99)]},amortized_query_ms={n:float(np.percentile(amortized,p)) for n,p in [('median',50),('p95',95),('p99',99)]},raw_batch_seconds=[float(x[0]) for x in durations],batch_query_counts=[x[1] for x in durations])

def find_reference(job):
    for dep in reversed(job['deps']):
        f=ROOT/'results'/dep/'result.json'
        if f.exists():
            r=read_json(f)
            if r.get('variant',{}).get('method')=='float32':return dep
    return None

def evaluate(job,c,progress):
    import faiss
    p=job['payload'];out=ROOT/'results'/job['id'];out.mkdir(parents=True,exist_ok=True);temp=ROOT/'cache/tmp'/job['id'];temp.mkdir(parents=True,exist_ok=True)
    threads=c['execution']['quality_threads'] if job['kind']=='evaluate' else p['threads']
    faiss.omp_set_num_threads(threads);t0=time.perf_counter()
    try:
        docs,q,aux,meta=transform(p,c,progress)
        # PCA dimensions need not be byte-aligned: zero-pad for sign packing; padding bits identical.
        if p['variant']['method']=='pca_binary' and docs.shape[1]%8:
            pad=(-docs.shape[1])%8;docs=np.pad(docs,((0,0),(0,pad)));q=np.pad(q,((0,0),(0,pad)));meta['binary_padding_dimensions']=pad
        meta['document_geometry']=geometry(docs[:,:meta['D']],c['seed']);meta['query_geometry']=geometry(q[:,:meta['D']],c['seed'])
        if p['variant']['method']=='hnsw':
            emit(progress,stage='load shared HNSW',index_key=p['index_key'])
            idx,shared,load_s=load_shared_hnsw(p,len(docs),docs.shape[1]);backend='float';build_s=shared['build_s'];nbytes=shared['index_bytes']
            meta.update(shared_index_key=p['index_key'],shared_index_build=True,index_load_s=load_s,index_build_performed_this_task=False,hnsw_build_threads=shared['build_threads'])
        else:
            emit(progress,stage='build index',documents=len(docs),dimensions=docs.shape[1]);t=time.perf_counter();idx,backend=build_index(docs,p['variant'],c['seed']);build_s=time.perf_counter()-t
            guard_space(len(docs)*(docs.shape[1]*4+512),c['storage']);nbytes=index_bytes(idx,backend,temp)
            meta['index_build_performed_this_task']=True
        auxbytes=0
        if aux:
            np.savez(temp/'deployment_transform.npz',**aux);auxbytes=(temp/'deployment_transform.npz').stat().st_size
        result=dict(source_dataset=p.get('source_dataset'),drift_mode=p.get('drift_mode'),doc_key=p['doc_key'],query_key=p['query_key'],task_id=job['id'],model=p['model']['id'],model_revision=p['model']['revision'],dataset=p['dataset']['id'],labels=job.get('labels',[]),variant=p['variant'],experiment=p.get('experiment','within_corpus'),**meta,build_s=build_s,index_bytes=nbytes,auxiliary_transform_bytes=auxbytes,deployment_bytes=nbytes+auxbytes,bytes_per_vector=nbytes/len(docs),query_projection_included_in_search=False,completed_at=time.time())
        if job['kind']=='timing':
            result['timing']=timing(idx,q,backend,p['threads'],p['batch_size'],c['timing'].get('top_k',1000),c,progress)
        else:
            result['quality_threads']=threads
            qrows,rels=evaluation_data(p['dataset']['id']);k=c['storage']['reference_k'] if p['variant']['method']=='float32' else c['storage']['rank_k']
            t=time.perf_counter();ids,scores=search_all(idx,q,k,backend,qrows,progress);result['quality_search_s']=time.perf_counter()-t
            arrays=per_query_metrics(ids,rels);ref=find_reference(job)
            if ref:
                rpath=ROOT/'results'/ref/'ranking.npz'
                with np.load(rpath) as r:arrays.update(overlap(ids,r['ids']))
                result['baseline_id']=ref
            # Frozen historical NDCG reconstruction is separate from corrected top-k metrics.
            if p['dataset']['original'] and 'raw' in job.get('labels',[]) and p.get('experiment','within_corpus')=='within_corpus':
                old_ids=[];old_scores=[]
                for start in range(0,len(q),64):
                    a,b=search(idx,q[start:start+64],10,backend);old_ids.append(a);old_scores.append(b)
                docids=read_gzip_json(dataset_dir(p['dataset']['id'])/'doc_ids.json.gz');arrays['legacy_ndcg@10']=legacy_ndcg(np.concatenate(old_ids),np.concatenate(old_scores),qrows,rels,docids)
                if p['variant']['method'] in ('float32','pca','trunc'):
                    tn=time.perf_counter();ni,ns=numpy_top10(q,docs);result['legacy_numpy_search_s']=time.perf_counter()-tn;arrays['legacy_numpy_ndcg@10']=legacy_ndcg(ni,ns,qrows,rels,docids)
                if p['variant']['method'] in ('float32','int8','binary') and c['timing']['legacy_full_query_timing']:
                    result['legacy_timing']=timing(idx,q,backend,1,len(q),10,c,progress,full=True)
            result['metrics']={name:float(values.mean()) for name,values in arrays.items()};result['retained_k']=k;result['tie_policy']='FAISS boundary selection; descending score then ascending int32 ID within returned candidates; self removed before final cutoff'
            atomic_npz(out/'ranking.npz',ids=ids.astype(np.int32),scores=scores.astype(np.float32))
            atomic_npz(out/'query_metrics.npz',**arrays)
        result['elapsed_s']=time.perf_counter()-t0;write_json(out/'result.json',result)
        paths=[out/'result.json']
        if job['kind']=='evaluate':paths.extend([out/'ranking.npz',out/'query_metrics.npz'])
        if meta.get('augmented_corpus_mapping'):paths.append(ROOT/meta['augmented_corpus_mapping'])
        return paths
    finally:
        # Only THIS task-owned temporary directory; persisted results/other tasks untouched.
        shutil.rmtree(temp,ignore_errors=True);gc.collect()


def numpy_top10(q,docs):
    """Original NumPy argpartition operator, query-batched to bound RAM."""
    indices=[];values=[];k=min(10,len(docs))
    for start in range(0,len(q),64):
        from .common import pause_checkpoint
        pause_checkpoint();scores=q[start:start+64]@docs.T
        idx=np.argpartition(-scores,kth=min(k,len(docs)-1),axis=1)[:,:k]
        val=np.take_along_axis(scores,idx,axis=1);order=np.argsort(-val,axis=1)
        indices.append(np.take_along_axis(idx,order,axis=1));values.append(np.take_along_axis(val,order,axis=1))
    return np.concatenate(indices),np.concatenate(values)
