from __future__ import annotations
import json, math, shutil
from collections import Counter
from .common import ROOT, fingerprint, embedding_spec, embedding_key, embedding_dir, dataset_dir, read_json, write_json, scientific_source_hash, runtime_identity

def load_config(path=None):
    c=read_json(path or ROOT/'configs/complete.json')
    if c.get('schema_version')!=1: raise ValueError('Unsupported configuration schema')
    if c['storage']['rank_k']!=1000 or c['storage']['reference_k']!=1000: raise ValueError('Retention contract: top-1000 for every quality configuration')
    if c['cooldown_seconds']<0: raise ValueError('Negative cooldown')
    if c.get('cooldown_scope')!='phase_model_corpus':raise ValueError('Cooldown must be grouped by phase/model/corpus')
    if c['execution']['quality_threads']<1 or c['execution']['hnsw_build_threads']!=1:raise ValueError('Quality threads must be positive and HNSW construction deterministic (1 thread)')
    for m in c['models']:
        if not m['revision'] or m['D']%8: raise ValueError('Pinned revision and byte-aligned dimensions required')
    current=scientific_source_hash()
    if c.get('source_fingerprint') and c['source_fingerprint']!=current:raise RuntimeError('Scientific source changed since this config was frozen; preserve the old run and create a separate run.')
    c['source_fingerprint']=current
    runtime=runtime_identity()
    if c.get('runtime') and c['runtime']!=runtime:raise RuntimeError('Runtime versions changed; refusing to mix measurements across environments')
    c['runtime']=runtime
    return c

def build_plan(c):
    jobs={}; byid={d['id']:d for d in c['datasets']}; evals=[]; indexes={}
    def add(kind,payload,deps=(),reviewers=(),labels=()):
        identity={k:v for k,v in payload.items() if k not in ('labels',)}
        key=kind+'-'+fingerprint(identity)
        if key in jobs:
            jobs[key]['labels']=sorted(set(jobs[key]['labels'])|set(labels));return key
        jobs[key]=dict(id=key,kind=kind,payload=payload,deps=list(dict.fromkeys(deps)),reviewers=list(reviewers),labels=list(labels),priority=99,phase='preparation',cooldown_group=None);return key
    prep={d['id']:add('prepare',dict(dataset=d),reviewers=['R1.2'] if not d['original'] else []) for d in c['datasets']}
    enc={}; fits={}; refs={}
    def inputs(m,d,protocol):
        keys=[]
        for split in ['docs','queries']:
            spec=embedding_spec(c,m,d,protocol,split);key=embedding_key(c,m,d,protocol,split)
            enc[key]=add('encode',dict(spec=spec,key=key,model=m,dataset=d),[prep[d['id']]],['R1.1'],[protocol])
            keys.append(key)
        return keys
    def fit(m,d,dk):
        if dk not in fits: fits[dk]=add('fit',dict(model=m,dataset=d,doc_key=dk),[enc[dk]])
        return fits[dk]
    def shared_index(m,d,dk,v):
        # efSearch, query prefix, query batch and search threads do not change the graph.
        spec=dict(doc_key=dk,M=v['M'],efConstruction=v['efConstruction'],seed=c['seed'],build_threads=c['execution']['hnsw_build_threads'])
        key=fingerprint(spec)
        if key not in indexes:indexes[key]=add('hnsw_build',dict(model=m,dataset=d,index_key=key,**spec),[enc[dk]],['R1.3'])
        return key,indexes[key]
    def schedule(job,m,d,v,extra=None,kind='evaluate'):
        method=v['method']
        core=not extra and (method in ('float32','pca','int8','binary') or (method=='trunc' and not v.get('normalize') and 'd' in v))
        if kind=='timing':priority,phase=70,'timing'
        elif core:priority,phase=(10,'core_original') if d['original'] else (20,'core_additional')
        elif extra:priority,phase=30,'transfer_drift'
        elif method in ('pq','opq'):priority,phase=50,'pq_opq'
        elif method=='hnsw':priority,phase=60,'ann_quality'
        else:priority,phase=40,'ablations'
        j=jobs[job];j.update(priority=min(j['priority'],priority),phase=phase,cooldown_group=f"{'core' if core and kind!='timing' else 'extended'}:{m['id']}:{d['id']}")
    def evaluation(m,d,dk,qk,v,protocol,extra=None,deps=()):
        payload=dict(model=m,dataset=d,doc_key=dk,query_key=qk,variant=v,**(extra or {}))
        dep=[enc[dk],enc[qk],*deps]
        if v['method'].startswith('pca') or v['method'] in ('center','rotate_binary'):dep.append(fit(m,d,dk))
        if v['method']!='float32' and not extra:dep.append(refs[(dk,qk)])
        if v['method']=='hnsw':payload['index_key'],index_job=shared_index(m,d,dk,v);dep.append(index_job)
        job=add('evaluate',payload,dep,['R1.4','R1.6'] + (['R1.2'] if not d['original'] else []),[protocol]);schedule(job,m,d,v,extra);evals.append(job);return job
    for d in c['datasets']:
      for m in c['models']:
        for protocol in (['raw','recommended'] if d['original'] else ['recommended']):
            dk,qk=inputs(m,d,protocol)
            base=evaluation(m,d,dk,qk,dict(method='float32'),protocol)
            refs[(dk,qk)]=base
            variants=[]
            for v in c['compression']['pca_variance']:variants.append(dict(method='pca',variance=v))
            for n in c['compression']['dimensions']:
                if n<m['D']:
                    variants.append(dict(method='trunc',d=n,normalize=False))
                    if protocol=='recommended':variants.append(dict(method='trunc',d=n,normalize=True))
            variants.extend([dict(method='int8'),dict(method='binary')])
            if protocol=='recommended':
                variants.extend([dict(method='center'),dict(method='pca_full'),dict(method='center_binary'),dict(method='rotate_binary'),dict(method='sq4'),dict(method='sq6'),dict(method='fp16')])
                for v in c['compression']['pca_variance']:
                    variants.extend([dict(method='pca_int8',variance=v),dict(method='pca_binary',variance=v),dict(method='trunc',match_variance=v,normalize=True)])
                for n in [64,128,256]:
                    if n<m['D']:
                      for seed in c['compression']['random_seeds']:
                        variants.extend([dict(method='random_select',d=n,seed=seed),dict(method='random_projection',d=n,seed=seed)])
                for n in c['compression']['pq_m']:
                    if m['D']%n==0:variants.extend([dict(method='pq',m=n,bits=c['compression']['pq_bits']),dict(method='opq',m=n,bits=c['compression']['pq_bits'])])
            for v in variants:
                j=evaluation(m,d,dk,qk,v,protocol)
                if v.get('match_variance'):jobs[j]['deps'].append(fit(m,d,dk))
            if protocol=='recommended' and d['id'] in c['ann']['datasets']:
                for M in c['ann']['M']:
                  for ef in c['ann']['efSearch']:
                    evaluation(m,d,dk,qk,dict(method='hnsw',M=M,efSearch=ef,efConstruction=c['ann']['efConstruction']),protocol)
                timing_variants=[dict(method=x) for x in ['float32','int8','binary']]+[dict(method='hnsw',M=M,efSearch=ef,efConstruction=c['ann']['efConstruction']) for M in c['ann']['M'] for ef in c['ann']['efSearch']]
                for v in timing_variants:
                  for threads in c['timing']['threads']:
                    for batch in c['timing']['batch_sizes']:
                      payload=dict(model=m,dataset=d,doc_key=dk,query_key=qk,variant=v,threads=threads,batch_size=batch);deps=[enc[dk],enc[qk],base]
                      if v['method']=='hnsw':payload['index_key'],ij=shared_index(m,d,dk,v);deps.append(ij)
                      j=add('timing',payload,deps,['R1.3'],[protocol]);schedule(j,m,d,v,kind='timing')
    for m in c['models']:
      for srcname in c['transfer']['sources']:
        if srcname not in byid:continue
        sd=byid[srcname];sk,_=inputs(m,sd,'recommended');sf=fit(m,sd,sk)
        for target in c['transfer']['targets']:
          if target==srcname or target not in byid:continue
          td=byid[target];dk,qk=inputs(m,td,'recommended')
          for v in c['transfer']['variance']:
            j=evaluation(m,td,dk,qk,dict(method='pca',variance=v),'recommended',dict(source_doc_key=sk,source_dataset=srcname,experiment='transfer'),[sf,refs[(dk,qk)]])
            jobs[j]['reviewers'].append('R1.5')
      for srcname in c['drift']['sources']:
        donor=c['drift']['donor']
        if srcname not in byid or donor not in byid or srcname==donor:continue
        sd,dd=byid[srcname],byid[donor];dk,qk=inputs(m,sd,'recommended');donor_key,_=inputs(m,dd,'recommended');sf=fit(m,sd,dk)
        for fraction in c['drift']['fractions']:
          common=dict(donor_doc_key=donor_key,donor_dataset=donor,drift_fraction=fraction,experiment='drift')
          b=evaluation(m,sd,dk,qk,dict(method='float32'),'recommended',common,[enc[donor_key]])
          for v in c['drift']['variance']:
            for mode in ['fixed','refit']:
              j=evaluation(m,sd,dk,qk,dict(method='pca',variance=v),'recommended',dict(**common,drift_mode=mode),[enc[donor_key],sf,b]);jobs[j]['reviewers'].append('R1.5')
    # Shared environment and analysis tasks. Missing jobs cannot silently become coverage success.
    analysis=add('analyse',dict(config_hash=fingerprint(c)),[j for j in jobs if jobs[j]['kind'] in ('evaluate','timing')],['R1.6','R2.0','R2.1','R2.2','R2.3','R2.4','R2.5'])
    jobs[analysis].update(priority=90,phase='analysis')
    # A helper inherits its earliest consumer's priority. Stable ordering preserves the DAG.
    for j in reversed(list(jobs.values())):
        for dep in j['deps']:jobs[dep]['priority']=min(jobs[dep]['priority'],j['priority'])
    return sorted(jobs.values(),key=lambda j:j['priority'])

def artifact_paths(job):
    p=job['payload'];kind=job['kind']
    if kind=='prepare':return [dataset_dir(p['dataset']['id'])/'manifest.json']
    if kind=='encode':return [embedding_dir(p['key'])/'embeddings.npy',embedding_dir(p['key'])/'complete.json']
    if kind=='fit':return [ROOT/'cache/pca'/f"{p['doc_key']}.npz",ROOT/'cache/pca'/f"{p['doc_key']}.json"]
    if kind=='hnsw_build':return [ROOT/'cache/hnsw'/f"{p['index_key']}{suffix}" for suffix in ('.faiss','.json')]
    if kind=='analyse':return [ROOT/'reports/analysis.json']
    out=[ROOT/'results'/job['id']/'result.json']
    if kind=='evaluate':out.extend([ROOT/'results'/job['id']/'ranking.npz',ROOT/'results'/job['id']/'query_metrics.npz'])
    return out

def disk_estimate(c,jobs,completed=()):
    """Conservative uncompressed upper bounds; no credit for deflate savings."""
    complete=set(completed); categories=Counter();peak_temp=0
    for job in jobs:
        if job['id'] in complete:continue
        p=job['payload'];kind=job['kind'];d=p.get('dataset',{});n=d.get('n_docs',0);q=d.get('n_queries',0)
        manifest=dataset_dir(d.get('id','_'))/'manifest.json'
        if manifest.exists():
            actual=read_json(manifest);n=max(n,actual['n_docs']);q=max(q,actual['n_queries'])
        if kind=='prepare':categories['datasets']+=d['disk_bound_bytes']
        elif kind=='encode':
            rows=n if p['spec']['split']=='docs' else q
            # queries are test/qrels-filtered, corpus no subsampling in complete.
            categories['embeddings']+=rows*p['model']['D']*4+65536
            peak_temp=max(peak_temp,c['encoding']['chunk_size']*p['model']['D']*8)
        elif kind=='fit':categories['pca']+=p['model']['D']**2*8+65536
        elif kind=='hnsw_build':
            # Float vectors, graph slots, levels/offsets and conservative graph overhead.
            categories['shared_hnsw_indexes']+=n*(p['model']['D']*4+p['M']*12+128)+65536
            peak_temp=max(peak_temp,n*(p['model']['D']*4+p['M']*12+128)+65536)
        elif kind=='evaluate':
            k=c['storage']['reference_k'] if p['variant']['method']=='float32' else c['storage']['rank_k']
            categories['rankings_and_metrics']+=q*(k*8+2048)+65536
            extra=n*max(1,p.get('drift_fraction',0)) if p.get('experiment')=='drift' else 0
            peak_temp=max(peak_temp,int((n+extra)*(p['model']['D']*4+512)*2))
        elif kind=='timing':categories['timing']+=65536;peak_temp=max(peak_temp,n*(p['model']['D']*4+512)*2)
    for m in c['models']:
        model_marker=ROOT/'cache/models'/f"{fingerprint([m['id'],m['revision']])}.json"
        if not model_marker.exists():categories['models']+=int(m['weight_bytes']*1.5)
    categories['reports_logs_environment']=2*1024**3
    categories['peak_temporary_files']=peak_temp
    usage=shutil.disk_usage(ROOT);estimated=sum(categories.values());reserve=max(int(c['storage']['reserve_gib']*1024**3),int(usage.total*c['storage']['reserve_volume_fraction']));required=math.ceil(c['storage']['safety_factor']*estimated)+reserve
    return dict(free_bytes=usage.free,total_bytes=usage.total,remaining_peak_bytes=estimated,reserve_bytes=reserve,required_free_bytes=required,shortfall_bytes=max(0,required-usage.free),ok=usage.free>=required,categories=dict(categories),formula='free >= 1.25 * remaining_peak + max(10 GiB, 5% volume)',compression_savings_assumed=False)

def overview(c,jobs):
    counts=Counter(j['kind'] for j in jobs)
    groups={j['cooldown_group'] for j in jobs if j['cooldown_group']}
    return dict(config_hash=fingerprint(c),tasks=len(jobs),by_kind=dict(counts),by_phase=dict(Counter(j['phase'] for j in jobs)),quality_threads=c['execution']['quality_threads'],hnsw_build_threads=c['execution']['hnsw_build_threads'],cooldown_seconds=c['cooldown_seconds'],cooldown_scope=c['cooldown_scope'],cooldown_groups=len(groups),minimum_cooldown_hours=len(groups)*c['cooldown_seconds']/3600,disk=disk_estimate(c,jobs))
