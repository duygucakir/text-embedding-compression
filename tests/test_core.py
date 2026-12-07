import copy,json,os,time
from pathlib import Path
import numpy as np
import pytest
from dc_rev.plan import load_config,build_plan,disk_estimate
from dc_rev.common import embedding_key,actual_prefix,ROOT,write_json
from dc_rev.state import State
from dc_rev.metrics import per_query_metrics,remove_self
from dc_rev.analysis import bootstrap_pair,holm

@pytest.fixture(autouse=True)
def isolate_test_checkpoints(tmp_path,monkeypatch):
    # Unit tests must not observe a real experiment's pause flag or write its cache.
    import dc_rev.common as common
    monkeypatch.setattr(common,'ROOT',tmp_path)

def test_prompt_deduplication():
    c=load_config();d=c['datasets'][0]
    for m in c['models']:
        raw=embedding_key(c,m,d,'raw','docs');rec=embedding_key(c,m,d,'recommended','docs')
        assert (raw!=rec)==(m['family']=='e5')
        raw=embedding_key(c,m,d,'raw','queries');rec=embedding_key(c,m,d,'recommended','queries')
        assert (raw!=rec)==(m['family']!='plain')

def test_plan_dependencies_and_coverage():
    c=load_config();jobs=build_plan(c);ids={j['id'] for j in jobs};assert len(ids)==len(jobs)
    seen=set()
    for j in jobs:
        assert set(j['deps'])<=ids
        # A task graph must be acyclic. Insertion order is topological.
        assert set(j['deps'])<=seen
        seen.add(j['id'])
    assert {f'R1.{i}' for i in range(1,7)}|{f'R2.{i}' for i in range(6)} <= {r for j in jobs for r in j['reviewers']}
    enc=[j for j in jobs if j['kind']=='encode'];docs=[j for j in enc if j['payload']['spec']['split']=='docs'];queries=[j for j in enc if j['payload']['spec']['split']=='queries']
    assert len(docs)==8*15+3*12
    assert len(queries)==8*18+3*12

def test_linear_gain_and_zero_relevance():
    rank=np.array([[0,1,2,3,4,5,6,7,8,9],[0,1,2,3,4,5,6,7,8,9]],dtype=np.int32)
    m=per_query_metrics(rank,[{0:1,1:2},{}])
    expected=(1+2/np.log2(3))/(2+1/np.log2(3))
    assert m['ndcg@10'][0]==pytest.approx(expected)
    assert m['ndcg@10'][1]==0
    assert m['recall@10'][0]==1

def test_self_exclusion_refills_and_ties():
    ids,s=remove_self(np.array([[2,0,1,3]]),np.array([[1,.9,.9,.8]]),[2],3)
    assert ids.tolist()==[[0,1,3]]
    assert ids.dtype==np.int32

def test_state_interruption_and_receipt_invalidation(tmp_path):
    s=State(tmp_path/'run.sqlite');job=dict(id='a',kind='fit',payload={},deps=[],reviewers=[],labels=[]);child=dict(job,id='b',deps=['a'])
    s.initialize({'a':1},[job,child]);s.start('a');s.recover(30)
    assert s.next_job(3)['id']=='a';assert s.get('cooldown_until',0)==0
    s.finish('a',[dict(path=str(tmp_path/'missing'),bytes=1,sha256='bad')]);s.finish('b',[])
    assert set(s.validate_done())=={'a','b'}
    s.start('a')
    with pytest.raises(RuntimeError):s.initialize({'a':2},[job])
    s.close()

def test_disk_threshold_never_assumes_compression():
    c=load_config();r=disk_estimate(c,build_plan(c));reserve=max(10*1024**3,int(r['total_bytes']*.05))
    assert r['reserve_bytes']==reserve
    assert r['required_free_bytes']==__import__('math').ceil(r['remaining_peak_bytes']*1.25)+reserve
    assert not r['compression_savings_assumed']

def test_paired_bootstrap_and_holm():
    a=np.array([.2,.4,.7,.9]);b=a.copy();r=bootstrap_pair(a,b,100,13)
    assert r['delta_ci95']==[0,0];assert r['retention']==1
    assert holm([.01,.04,.5])==pytest.approx([.03,.08,.5])

@pytest.mark.parametrize('variant',[{'method':'float32'},{'method':'int8'},{'method':'binary'},{'method':'sq4'},{'method':'sq6'},{'method':'fp16'},{'method':'pq','m':4,'bits':4},{'method':'opq','m':4,'bits':4},{'method':'hnsw','M':16,'efSearch':64,'efConstruction':80}])
def test_real_faiss_indexes(variant):
    import faiss
    from dc_rev.engine import build_index,search,normalize
    faiss.omp_set_num_threads(1);x=normalize(np.random.default_rng(13).normal(size=(640,32)));idx,backend=build_index(x,variant,13);ids,scores=search(idx,x[:8],11,backend)
    assert ids.shape==(8,11);assert np.isfinite(scores).all()
    if variant['method']=='float32':assert np.array_equal(ids[:,0],np.arange(8))

def test_chunked_encoding_survives_interruption(tmp_path,monkeypatch):
    import sys,types
    import dc_rev.encode as e
    out=tmp_path/'embedding';data=tmp_path/'dataset';data.mkdir();write_json(data/'manifest.json',dict(n_docs=7,n_queries=2,corpus_sha256='fixture'))
    calls=[];fail=[True]
    class FakeModel:
        max_seq_length=512
        def __init__(self,*args,**kwargs):pass
        def encode(self,texts,**kwargs):
            calls.append(list(texts))
            if texts[0]=='3' and fail[0]:raise RuntimeError('simulated interruption')
            x=np.ones((len(texts),32),dtype=np.float32);x[:,0]=np.array([int(t)+1 for t in texts]);return x/np.linalg.norm(x,axis=1,keepdims=True)
    monkeypatch.setitem(sys.modules,'torch',types.SimpleNamespace(cuda=types.SimpleNamespace(is_available=lambda:False),backends=types.SimpleNamespace(mps=types.SimpleNamespace(is_available=lambda:False))))
    monkeypatch.setitem(sys.modules,'sentence_transformers',types.SimpleNamespace(SentenceTransformer=FakeModel))
    monkeypatch.setattr(e,'embedding_dir',lambda _:out);monkeypatch.setattr(e,'dataset_dir',lambda _:data);monkeypatch.setattr(e,'model_path',lambda *a:tmp_path);monkeypatch.setattr(e,'texts_batch',lambda d,s,a,b:[str(i) for i in range(a,b)])
    c=load_config();c['encoding'].update(chunk_size=3,batch_size=2,device='cpu');c['storage'].update(reserve_gib=0,reserve_volume_fraction=0);c['cooldown_seconds']=0
    payload=dict(key='fixture',spec=dict(split='docs',prefix=''),model=dict(D=32,id='fake'),dataset=dict(id='fixture'))
    with pytest.raises(RuntimeError,match='simulated interruption'):e.encode(payload,c,None)
    assert list(json.loads((out/'checkpoint.json').read_text())['completed'])==['0']
    calls.clear();fail[0]=False;e.encode(payload,c,None)
    assert calls[0][0]=='3';assert np.load(out/'embeddings.npy').shape==(7,32)
    assert read_json_fixture(out/'complete.json')['encoded_this_attempt']==4

def read_json_fixture(p):return json.loads(p.read_text())

def test_resumable_download_range_and_receipt(tmp_path,monkeypatch):
    import requests
    import dc_rev.data as d
    c=load_config();c['storage'].update(reserve_gib=0,reserve_volume_fraction=0)
    attempts=[]
    class Response:
        def __init__(self,partial):self.partial=partial;self.status_code=206 if partial else 200;self.headers={'Content-Length':'3' if partial else '6','ETag':'stable'}
        def __enter__(self):return self
        def __exit__(self,*args):pass
        def raise_for_status(self):pass
        def iter_content(self,n):
            if self.partial:yield b'def'
            else:yield b'abc';raise requests.ConnectionError('cut')
    def get(url,headers,**kwargs):attempts.append(headers);return Response(bool(headers.get('Range')))
    monkeypatch.setattr(requests,'get',get);monkeypatch.setattr(d.time,'sleep',lambda _:None)
    path=d.download('https://example.invalid/fixture',tmp_path/'file',20,c['storage'])
    assert path.read_bytes()==b'abcdef';assert attempts[1]['Range']=='bytes=3-'
    assert json.loads((tmp_path/'file.download.json').read_text())['bytes']==6

def test_map_cut_uses_all_relevant_documents():
    rank=np.arange(10,dtype=np.int32)[None,:]
    m=per_query_metrics(rank,[{i:1 for i in range(20)}])
    assert m['map@10'][0]==pytest.approx(.5)
    assert m['recall@10'][0]==pytest.approx(.5)

def test_ann_recall_denominator_for_small_corpus():
    from dc_rev.metrics import overlap
    rank=np.full((1,1000),-1,dtype=np.int32);rank[0,:20]=np.arange(20)
    assert overlap(rank,rank)['exact_overlap@1000'][0]==1

def test_core_barrier_and_one_shared_hnsw_per_graph():
    c=load_config();jobs=build_plan(c);byid={j['id']:j for j in jobs}
    assert [j['priority'] for j in jobs]==sorted(j['priority'] for j in jobs)
    core=[j for j in jobs if j['phase']=='core_original']
    assert {j['payload']['dataset']['id'] for j in core}=={d['id'] for d in c['datasets'] if d['original']}
    assert all(j['priority']==10 for j in core)
    for d in c['datasets'][:8]:
        for m in c['models']:
            selected=[j for j in core if j['payload']['model']['id']==m['id'] and j['payload']['dataset']['id']==d['id']]
            for protocol in ('raw','recommended'):
                assert {'float32','pca','trunc','int8','binary'} <= {j['payload']['variant']['method'] for j in selected if protocol in j['labels']}
    graphs=[j for j in jobs if j['kind']=='hnsw_build'];assert len(graphs)==96
    for graph in graphs:
        consumers=[j for j in jobs if j['payload'].get('index_key')==graph['payload']['index_key'] and j['kind']!='hnsw_build']
        assert len(consumers)==30 # 3 quality + 3 efSearch × 3 threads × 3 batches
        assert all(graph['id'] in j['deps'] for j in consumers)
        assert graph['payload']['build_threads']==1
    assert not c['timing']['legacy_full_query_timing'];assert c['execution']['quality_threads']>1

def test_priority_failure_blocks_later_stage(tmp_path):
    s=State(tmp_path/'state.sqlite');base=dict(kind='evaluate',payload={},deps=[],reviewers=[],labels=[])
    s.initialize({},[dict(base,id='later',priority=70),dict(base,id='core',priority=10)])
    assert s.next_job(3)['id']=='core';s.start('core');s.fail('core','failure',3,3)
    assert s.next_job(3) is None
    s.retry_failed();s.start('core');s.finish('core',[]);assert s.next_job(3)['id']=='later';s.close()

def test_group_rest_persists_once_across_resume(tmp_path):
    path=tmp_path/'state.sqlite';s=State(path);base=dict(kind='evaluate',payload={},deps=[],reviewers=[],labels=[],cooldown_group='core:model:corpus')
    s.initialize({},[dict(base,id='raw'),dict(base,id='recommended')])
    s.finish('raw',[]);assert s.schedule_group_cooldown(30)==[]
    s.finish('recommended',[]);assert s.schedule_group_cooldown(30)==['core:model:corpus'];deadline=s.get('cooldown_until');assert deadline>time.time()
    s.close();s=State(path);s.recover(30);assert s.schedule_group_cooldown(30)==[];assert s.get('cooldown_until')==deadline;s.close()

def test_shared_hnsw_reuses_readonly_graph_across_search_settings(tmp_path,monkeypatch):
    import faiss
    import dc_rev.engine as e
    from dc_rev.common import file_hash
    c=load_config();x=e.normalize(np.random.default_rng(19).normal(size=(64,32)))
    monkeypatch.setattr(e,'ROOT',tmp_path);monkeypatch.setattr(e,'load_embedding',lambda _:x);monkeypatch.setattr(e,'guard_space',lambda *a:None)
    p=dict(index_key='test',doc_key='docs',M=16,efConstruction=80,seed=13,build_threads=1)
    paths=e.hnsw_build(p,c,None);digest=file_hash(paths[0])
    monkeypatch.setattr(e,'build_index',lambda *a:pytest.fail('Search rebuilt a shared graph'))
    p['variant']=dict(method='hnsw',M=16,efConstruction=80,efSearch=64)
    idx,meta,_=e.load_shared_hnsw(p,len(x),32);faiss.omp_set_num_threads(1);a=e.search(idx,x[:8],10,'float')[0]
    p['variant']['efSearch']=128;idx,other,_=e.load_shared_hnsw(p,len(x),32);faiss.omp_set_num_threads(4);b=e.search(idx,x[:8],10,'float')[0]
    assert np.array_equal(a,b);assert file_hash(paths[0])==digest;assert meta['build_s']==other['build_s'];assert idx.hnsw.efSearch==128

def test_miracl_multipart_loader_requires_full_corpus(tmp_path,monkeypatch):
    import gzip
    import dc_rev.data as d
    c=load_config();indonesian=next(x for x in c['datasets'] if x['id']=='miracl-id')
    assert indonesian['n_docs']==1446315 and len(indonesian['corpus_files'])==3
    fixture=dict(indonesian,n_docs=3,n_queries=1);calls=[]
    monkeypatch.setattr(d,'dataset_dir',lambda _:tmp_path);monkeypatch.setattr(d,'guard_space',lambda *a:None)
    def local_download(url,path,*args):
        calls.append(url)
        if path.name.startswith('docs-'):
            i=int(path.name[5]);path.write_bytes(gzip.compress((json.dumps(dict(docid=f'd{i}',text=f'content{i}'))+'\n').encode()))
        elif path.name=='queries.tsv':path.write_text('q1\tquestion\n')
        else:path.write_text('q1 Q0 d2 1\n')
        return path
    monkeypatch.setattr(d,'download',local_download);d.prepare(fixture,c,None)
    assert read_json_fixture(tmp_path/'manifest.json')['n_docs']==3
    assert all(any(url.endswith(name) for url in calls) for name in indonesian['corpus_files'])
    with pytest.raises(ValueError,match='document count mismatch'):d.prepare(dict(fixture,n_docs=4),c,None)

def test_quality_search_uses_configured_threads(tmp_path,monkeypatch):
    import faiss
    import dc_rev.engine as e
    import dc_rev.common as common
    c=load_config();c['execution']['quality_threads']=4
    x=e.normalize(np.random.default_rng(3).normal(size=(40,32)));q=x[:2].copy()
    monkeypatch.setattr(e,'ROOT',tmp_path);monkeypatch.setattr(e,'load_embedding',lambda key:x if key=='docs' else q)
    monkeypatch.setattr(e,'guard_space',lambda *a:None);monkeypatch.setattr(common,'pause_checkpoint',lambda:None)
    monkeypatch.setattr(e,'evaluation_data',lambda _ :([dict(self_doc=-1),dict(self_doc=-1)],[{0:1},{1:1}]))
    job=dict(id='unit',kind='evaluate',deps=[],labels=['recommended'],payload=dict(doc_key='docs',query_key='query',model=dict(id='unit',revision='unit'),dataset=dict(id='unit',original=False),variant=dict(method='float32')))
    paths=e.evaluate(job,c,None);result=read_json_fixture(paths[0]);assert result['quality_threads']==4
    assert faiss.omp_get_max_threads()==4;assert result['metrics']['recall@100']==1
    assert not (tmp_path/'cache/tmp/unit').exists()

def test_absent_qrels_documents_preserve_denominators_and_queries(tmp_path):
    from dc_rev.data import load_qrels
    path=tmp_path/'test.tsv'
    path.write_text('query-id\tcorpus-id\tscore\nq1\tpresent\t1\nq1\tmissing-a\t1\nq2\tmissing-a\t2\nq2\tmissing-b\t1\n')
    rels,audit,missing=load_qrels(path,'beir',{'present':0})
    assert set(rels)=={'q1','q2'}
    assert rels['q1']=={'0':1,'-2':1} and rels['q2']=={'-2':2,'-3':1}
    assert '-1' not in rels['q1'] and '-1' not in rels['q2']
    assert audit['missing_documents']==2 and audit['missing_judgment_rows']==3
    assert audit['queries_without_retrievable_positive']==1 and audit['affected_queries']==2
    rankings=np.full((2,1000),-1,dtype=np.int32);rankings[:,0]=0
    scores=per_query_metrics(rankings,[{int(k):v for k,v in r.items()} for r in rels.values()])
    assert scores['recall@100'].tolist()==[.5,0.]
    assert scores['map@10'].tolist()==[.5,0.]
    assert scores['ndcg@10'][0]==pytest.approx(1/(1+1/np.log2(3)))
    assert scores['ndcg@10'][1]==0

def test_miracl_absent_qrels_documents_keep_grades(tmp_path):
    from dc_rev.data import load_qrels
    path=tmp_path/'qrels.tsv';path.write_text('q1 Q0 present 2\nq1 Q0 missing 1\n')
    rels,audit,_=load_qrels(path,'miracl',{'present':3})
    assert rels=={'q1':{'3':2,'-2':1}};assert audit['qrels_rows']==2
