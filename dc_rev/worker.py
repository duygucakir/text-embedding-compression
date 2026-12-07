from __future__ import annotations
# Configure only this child process, before scientific libraries load.
import os,sys,json,time,traceback,threading,platform,subprocess,contextlib
os.environ.update(OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',VECLIB_MAXIMUM_THREADS='1',NUMEXPR_NUM_THREADS='1',TOKENIZERS_PARALLELISM='false')
from .common import ROOT,read_json,write_json,file_hash,PauseRequested

def main():
    job=read_json(sys.argv[1]);c=read_json(sys.argv[2]);progress=ROOT/'state/progress'/f"{job['id']}.json";progress.parent.mkdir(parents=True,exist_ok=True)
    threads=c.get('execution',{}).get('quality_threads',8) if job['kind'] in ('fit','evaluate') else (job['payload']['threads'] if job['kind']=='timing' else 1)
    for name in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','VECLIB_MAXIMUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[name]=str(threads)
    receipt=ROOT/'state/receipts'/f"{job['id']}.json";peak={'rss_bytes':0,'cpu_percent_peak':0};stop=threading.Event()
    import psutil,fcntl
    worker_lock=(ROOT/'state/worker.lock').open('a+')
    try:fcntl.flock(worker_lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    except BlockingIOError:
        print('Another task-owned worker is alive; refusing parallel memory allocation',flush=True);return 72
    process=psutil.Process()
    def monitor():
        while not stop.wait(.25):
            with contextlib.suppress(psutil.Error):peak['rss_bytes']=max(peak['rss_bytes'],process.memory_info().rss);peak['cpu_percent_peak']=max(peak['cpu_percent_peak'],process.cpu_percent())
            torch=sys.modules.get('torch')
            if torch is not None:
                with contextlib.suppress(Exception):
                    if torch.cuda.is_available():peak['cuda_peak_allocated_bytes']=max(peak.get('cuda_peak_allocated_bytes',0),torch.cuda.max_memory_allocated())
                    elif torch.backends.mps.is_available():
                        peak['mps_sampled_allocated_bytes']=max(peak.get('mps_sampled_allocated_bytes',0),torch.mps.current_allocated_memory())
                        peak['mps_sampled_driver_bytes']=max(peak.get('mps_sampled_driver_bytes',0),torch.mps.driver_allocated_memory())
    thread=threading.Thread(target=monitor,daemon=True);thread.start()
    try:
        kind=job['kind']
        if kind=='prepare':
            from .data import prepare
            paths=prepare(job['payload']['dataset'],c,progress)
        elif kind=='encode':
            from .encode import encode
            paths=encode(job['payload'],c,progress)
        elif kind=='fit':
            from .engine import fit
            paths=fit(job['payload'],c,progress)
        elif kind=='hnsw_build':
            from .engine import hnsw_build
            paths=hnsw_build(job['payload'],c,progress)
        elif kind in ('evaluate','timing'):
            from .engine import evaluate
            paths=evaluate(job,c,progress)
        elif kind=='analyse':
            from .analysis import analyse
            paths=analyse(c,progress)
        else:raise ValueError(kind)
        stop.set();thread.join(timeout=1)
        result=ROOT/'results'/job['id']/'result.json'
        if result.exists():r=read_json(result);r['resources']=dict(peak_rss_bytes=peak['rss_bytes'],**{k:v for k,v in peak.items() if k!='rss_bytes'});write_json(result,r)
        receipts=[dict(path=str(p),bytes=p.stat().st_size,sha256=file_hash(p)) for p in paths]
        write_json(receipt,dict(files=receipts,resources=peak,worker_pid=os.getpid(),completed_at=time.time()))
    except PauseRequested:
        print('Paused safely',flush=True);return 75
    except Exception as exc:
        from .data import DiskSpaceError
        traceback.print_exc()
        return 74 if isinstance(exc,DiskSpaceError) else 1
    finally:stop.set()
    return 0

if __name__=='__main__':sys.exit(main())
