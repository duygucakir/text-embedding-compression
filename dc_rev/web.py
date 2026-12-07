from __future__ import annotations
import contextlib,json,os,re,secrets,subprocess,sys,time,urllib.parse,gzip
from http.server import ThreadingHTTPServer,BaseHTTPRequestHandler
from .common import ROOT,read_json,write_json,fingerprint
from .plan import build_plan,disk_estimate
from .state import State
from .runner import request

STAGE_NAMES={10:'Çekirdek · 8 özgün corpus',20:'Çekirdek · ek corpus’lar',30:'PCA aktarımı / drift',40:'Ablation kontrolleri',50:'PQ / OPQ',60:'ANN kalitesi',70:'Zamanlama',90:'İstatistik ve raporlar'}
METHOD_NAMES={'float32':'Float32 baz çizgi','pca':'PCA','trunc':'Koordinat kırpma','int8':'Int8 (SQ8)','binary':'Binary','center':'Merkezleme','pca_full':'Tam boyut PCA','center_binary':'Merkezlenmiş binary','rotate_binary':'Yalnız rotasyon + binary','sq4':'SQ4','sq6':'SQ6','fp16':'Float16','pca_int8':'PCA + int8','pca_binary':'PCA + binary','random_select':'Rastgele koordinat seçimi','random_projection':'Rastgele projeksiyon','pq':'PQ','opq':'OPQ','hnsw':'HNSW'}

def experiment_catalog(state,c):
    """Read-only presentation of every task in the scheduler's priority/row order."""
    rows=state.db.execute('SELECT id,kind,payload,labels,priority,phase FROM tasks ORDER BY priority,rowid').fetchall()
    decoded=[(r,json.loads(r['payload']),json.loads(r['labels'])) for r in rows]
    encodings={p['key']:(p,labels) for r,p,labels in decoded if r['kind']=='encode'}
    catalog=[]
    for number,(r,p,labels) in enumerate(decoded,1):
        kind=r['kind'];model=p.get('model',{});dataset=p.get('dataset',{});v=p.get('variant',{})
        model_id=model.get('id','');dataset_id=dataset.get('id','');params=[]
        if not labels and p.get('doc_key') in encodings:labels=encodings[p['doc_key']][1]
        protocol=' + '.join(labels) if labels else ('Tümü' if kind in ('prepare','analyse') else 'Ortak')
        if kind=='prepare':
            title='Corpus ve sorgu hazırlama';params=[f"{dataset['n_docs']:,} doküman",f"{dataset['n_queries']:,} sorgu",f"split={dataset['split']}"]
        elif kind=='encode':
            spec=p['spec'];title='Doküman encoding' if spec['split']=='docs' else 'Sorgu encoding'
            params=[f"D={model['D']}",f"önek: {spec['prefix'].strip() or '(yok)'}",'L2 normalizasyon']
        elif kind=='fit':title='Tam PCA fit + geometri';params=[f"D={model['D']}",'full SVD','ortak dönüşüm']
        elif kind=='hnsw_build':
            title='Ortak HNSW indeks kurulumu';params=[f"M={p['M']}",f"efConstruction={p['efConstruction']}",f"kurulum: {p['build_threads']} thread"]
        elif kind=='analyse':title='Sorgu istatistikleri, tablolar ve şekiller';params=[f"{c['statistics']['bootstrap_replicates']:,} bootstrap",'eşleştirilmiş testler','Holm düzeltmesi']
        else:
            title=METHOD_NAMES.get(v.get('method'),v.get('method',''))
            for key,label in [('variance','varyans'),('match_variance','eşleşen PCA varyansı'),('d','d'),('M','M'),('m','m'),('bits','bit'),('seed','seed'),('efConstruction','efConstruction'),('efSearch','efSearch')]:
                if key in v:params.append(f"{label}={v[key]:.0%}" if key in ('variance','match_variance') else f"{label}={v[key]}")
            if 'normalize' in v:params.append('L2: evet' if v['normalize'] else 'L2: hayır')
            if p.get('experiment')=='transfer':title='PCA aktarımı';params.insert(0,f"{p['source_dataset']} → {dataset_id}")
            if p.get('experiment')=='drift':
                title='Drift · '+title;params.insert(0,f"donor: {p['donor_dataset']} × {p['drift_fraction']:.0%}")
                if p.get('drift_mode'):params.append('PCA: '+p['drift_mode'])
            if kind=='timing':
                title+=' · zamanlama';params.extend([f"{p['threads']} thread",f"batch={p['batch_size']}",f"{c['timing']['repeats']} tekrar",f"top-{c['timing']['top_k']}"])
            else:params.append(f"top-{c['storage']['rank_k']}")
        catalog.append(dict(order=number,id=r['id'],kind=kind,model=model_id,model_revision=model.get('revision'),dataset=dataset_id,protocol=protocol,phase=r['phase'],priority=r['priority'],stage=STAGE_NAMES.get(r['priority'],'Hazırlık'),experiment=title,parameters=' · '.join(params)))
    return catalog

def experiment_status(state,max_attempts):
    rows=[list(r) for r in state.db.execute('SELECT id,status,attempts,started,finished,error FROM tasks ORDER BY priority,rowid')]
    current=state.get('current');next_job=state.next_job(max_attempts) if not current else None
    return dict(rows=rows,columns=['id','status','attempts','started','finished','error'],current=current,next_id=next_job['id'] if next_job else None,updated_at=time.time())

def serve(c,config_path,port=8765):
    jobs=build_plan(c);s=State();s.initialize(c,jobs);s.set('cooldown_seconds',c['cooldown_seconds']);s.set('disk',disk_estimate(c,jobs,s.completed()));catalog=experiment_catalog(s,c);s.close();token=secrets.token_urlsafe(24)
    frozen=ROOT/'state/configs'/f'{fingerprint(c)}.json';write_json(frozen,c);config_path=frozen
    html_path=__import__('pathlib').Path(__file__).resolve().parents[1]/'dashboard/index.html'
    class Handler(BaseHTTPRequestHandler):
        def log_message(self,format,*args):pass
        def send(self,status,obj,content='application/json; charset=utf-8'):
            data=obj if isinstance(obj,bytes) else json.dumps(obj,ensure_ascii=False).encode()
            compress=len(data)>2048 and 'gzip' in self.headers.get('Accept-Encoding','')
            if compress:data=gzip.compress(data,compresslevel=1)
            self.send_response(status);self.send_header('Content-Type',content);self.send_header('Content-Length',str(len(data)));self.send_header('Vary','Accept-Encoding')
            if compress:self.send_header('Content-Encoding','gzip')
            self.send_header('Cache-Control','no-store');self.send_header('X-Content-Type-Options','nosniff');self.send_header('Content-Security-Policy',"default-src 'self'; script-src 'self' 'unsafe-inline'; style-src 'self' 'unsafe-inline'; frame-ancestors 'none'");self.end_headers();self.wfile.write(data)
        def valid_host(self):return self.headers.get('Host','') in (f'127.0.0.1:{port}',f'localhost:{port}')
        def do_GET(self):
            if not self.valid_host():return self.send(403,dict(error='Loopback access only'))
            parsed=urllib.parse.urlparse(self.path)
            if parsed.path=='/':return self.send(200,html_path.read_bytes().replace(b'__CONTROL_TOKEN__',token.encode()),'text/html; charset=utf-8')
            if parsed.path=='/experiments.js':return self.send(200,(html_path.parent/'experiments.js').read_bytes(),'text/javascript; charset=utf-8')
            if parsed.path=='/api/experiments':return self.send(200,dict(tasks=catalog,total=len(catalog)))
            state=State()
            try:
                if parsed.path=='/api/experiment-status':return self.send(200,experiment_status(state,c['retries']['max_attempts']))
                if parsed.path=='/api/status':
                    data=state.snapshot();pid=state.get('worker_pid');data['worker_rss_bytes']=None
                    if pid:
                        import psutil
                        with contextlib.suppress(psutil.Error):
                            process=psutil.Process(pid);cmd=process.cmdline()
                            if 'dc_rev.worker' in cmd and any(str(ROOT/'state/jobs') in x for x in cmd):data['worker_rss_bytes']=process.memory_info().rss
                    return self.send(200,data)
                if parsed.path=='/api/tasks':
                    status=urllib.parse.parse_qs(parsed.query).get('status',['failed'])[0]
                    if status not in ('failed','pending','done','running'):return self.send(400,dict(error='Invalid status'))
                    rows=[dict(r) for r in state.db.execute('SELECT id,kind,status,error,payload FROM tasks WHERE status=? LIMIT 100',(status,))]
                    return self.send(200,rows)
                return self.send(404,dict(error='Not found'))
            finally:state.close()
        def do_POST(self):
            if not self.valid_host() or self.headers.get('X-Control-Token')!=token:return self.send(403,dict(error='Invalid control token'))
            origin=self.headers.get('Origin')
            if origin and origin not in (f'http://127.0.0.1:{port}',f'http://localhost:{port}'):return self.send(403,dict(error='Cross-origin control blocked'))
            if self.path!='/api/control':return self.send(404,dict(error='Not found'))
            try:
                n=int(self.headers.get('Content-Length','0'))
                if n>2048:return self.send(413,dict(error='Request too large'))
                body=json.loads(self.rfile.read(n));action=body['action'];state=State()
                try:
                    if action=='resume':
                        disk=disk_estimate(c,jobs,state.completed());state.set('disk',disk)
                        if not disk['ok']:state.set('desired','disk_blocked');return self.send(409,dict(error='Disk eşiği karşılanmıyor. Deney başlatılmadı.',disk=disk))
                        request(state,action)
                        if not state.runner_alive():
                            with (ROOT/'logs/runner.log').open('a') as log:
                                subprocess.Popen([sys.executable,'-m','dc_rev.cli','--config',str(config_path),'run'],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
                    elif action in ('pause','stop','retry'):request(state,action)
                    else:return self.send(400,dict(error='Unknown action'))
                    return self.send(200,dict(ok=True,action=action))
                finally:state.close()
            except Exception as e:return self.send(400,dict(error=str(e)))
    http=ThreadingHTTPServer(('127.0.0.1',port),Handler);print(f'http://127.0.0.1:{port}',flush=True)
    try:http.serve_forever()
    except KeyboardInterrupt:pass
    finally:http.server_close()
