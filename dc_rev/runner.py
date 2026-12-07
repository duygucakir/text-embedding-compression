from __future__ import annotations
import contextlib,fcntl,json,os,signal,subprocess,sys,time
from .common import ROOT,write_json,read_json,fingerprint,atomic_bytes,file_hash,scientific_source_hash,runtime_identity
from .plan import build_plan,overview,disk_estimate
from .state import State

class RunLock:
    def __init__(self):self.file=None
    def __enter__(self):
        p=ROOT/'state/runner.lock';p.parent.mkdir(parents=True,exist_ok=True);self.file=p.open('a+')
        try:fcntl.flock(self.file,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:
            self.file.close();raise RuntimeError('Another experiment runner is already active')
        return self
    def __exit__(self,*args):fcntl.flock(self.file,fcntl.LOCK_UN);self.file.close()

def request(state,action):
    flag=ROOT/'state/pause.request'
    if action in ('pause','stop'):
        state.set('desired','paused' if action=='pause' else 'stopped');atomic_bytes(flag,b'pause\n')
    elif action=='resume':state.set('desired','running');flag.unlink(missing_ok=True)
    elif action=='retry':state.retry_failed()
    else:raise ValueError('Unknown control action')

def run(c,config_path,start=True):
    jobs=build_plan(c);state=State();state.initialize(c,jobs)
    frozen=ROOT/'state/configs'/f'{fingerprint(c)}.json';write_json(frozen,c);config_path=frozen
    with RunLock():
        state.set('runner_pid',os.getpid());state.set('cooldown_seconds',c['cooldown_seconds'])
        if start:request(state,'resume')
        adopt_previous_worker(state,c['cooldown_seconds']);state.recover(c['cooldown_seconds'])
        # All completed artifacts and their dependencies are checked before reusing them.
        state.event('Validating completed artifacts');broken=state.validate_done()
        if broken:state.event(f'Invalidated {len(broken)} task(s), files preserved')
        child=None;signal_request=[False]
        def stop_handler(*_):signal_request[0]=True;request(state,'pause')
        oldint=signal.signal(signal.SIGINT,stop_handler);oldterm=signal.signal(signal.SIGTERM,stop_handler)
        try:
          while True:
            desired=state.get('desired','paused')
            if desired=='stopped':break
            if desired!='running':
                if signal_request[0]:break
                time.sleep(1);continue
            state.schedule_group_cooldown(c['cooldown_seconds'])
            cooldown=state.get('cooldown_until',0)-time.time()
            if cooldown>0:time.sleep(min(1,cooldown));continue
            job=state.next_job(c['retries']['max_attempts'])
            if job is None:
                snap=state.snapshot()
                if snap['counts'].get('done',0)==len(jobs):state.set('desired','complete');state.event('All planned tasks completed')
                else:state.set('desired','needs_attention');state.event('No runnable tasks; failed/blocked dependencies remain')
                break
            if scientific_source_hash()!=c.get('source_fingerprint') or runtime_identity()!=c.get('runtime'):
                state.set('desired','needs_attention');state.event('Scientific source changed during run; no further worker started');break
            disk=disk_estimate(c,jobs,state.completed());state.set('disk',disk)
            if not disk['ok']:
                state.set('desired','disk_blocked');state.event('Disk threshold not met; no new worker started');print(json.dumps(disk,indent=2),flush=True);break
            jf=ROOT/'state/jobs'/f"{job['id']}.json";write_json(jf,job);state.start(job['id']);log=ROOT/'logs'/f"{job['id']}.log"
            state.event('Starting isolated worker',job['id']);print(job['kind'],job['id'],flush=True)
            with log.open('a',encoding='utf-8') as stream:
                child=subprocess.Popen([sys.executable,'-m','dc_rev.worker',str(jf),str(config_path)],cwd=ROOT,stdout=stream,stderr=subprocess.STDOUT,start_new_session=True)
                state.set('worker_pid',child.pid)
                while child.poll() is None:time.sleep(.5)
                code=child.returncode
            # poll/wait reaps this child; process-owned RAM and device allocations are gone BEFORE rest.
            child.wait();state.set('worker_pid',None);state.event('Worker exited; task-owned memory released',job['id']);child=None
            if code==0:
                rp=ROOT/'state/receipts'/f"{job['id']}.json"
                if not rp.exists():state.fail(job['id'],'Worker returned without an artifact receipt',job['attempts']+1,c['retries']['max_attempts'])
                else:
                    receipt=read_json(rp)
                    if not all(os.path.isfile(x['path']) and os.path.getsize(x['path'])==x['bytes'] for x in receipt['files']):state.fail(job['id'],'Artifact missing after worker exit',job['attempts']+1,c['retries']['max_attempts'])
                    else:state.finish(job['id'],receipt['files']);state.event('Measurement committed',job['id'])
            elif code==75:
                with state.db:state.db.execute("UPDATE tasks SET status='pending',attempts=max(0,attempts-1),error='Paused at safe checkpoint' WHERE id=?",(job['id'],))
                state.set('current',None);state.set('desired','paused')
            elif code==74:
                with state.db:state.db.execute("UPDATE tasks SET status='pending',attempts=max(0,attempts-1),error='Disk guard stopped worker' WHERE id=?",(job['id'],))
                state.set('current',None);state.set('desired','disk_blocked')
            else:
                error=log.read_text(errors='replace')[-6000:];state.fail(job['id'],error,job['attempts']+1,c['retries']['max_attempts'])
            # Successful chunks/configurations have no individual rest. Group completion is
            # reconciled durably at the next loop, even after a power interruption here.
            if code not in (0,75,74):state.set('cooldown_until',time.time()+c['retries']['backoff_seconds'])
            if state.get('desired')=='disk_blocked' or signal_request[0]:break
        finally:
            signal.signal(signal.SIGINT,oldint);signal.signal(signal.SIGTERM,oldterm)
            state.set('runner_pid',None);state.set('worker_pid',None);state.close()


def adopt_previous_worker(state,cooldown):
    """An interrupted controller may leave its own child alive. Wait/reconcile; never kill unrelated processes."""
    import psutil
    pid=state.get('worker_pid')
    if pid:
        try:
            p=psutil.Process(pid);cmd=p.cmdline()
            owned='dc_rev.worker' in cmd and any(str(ROOT/'state/jobs') in x for x in cmd)
            if owned:
                state.event('Reattaching to previous task-owned worker; waiting for safe completion')
                while p.is_running() and p.status()!=psutil.STATUS_ZOMBIE:time.sleep(.5)
        except psutil.Error:pass
    for row in state.db.execute("SELECT id,started FROM tasks WHERE status='running'").fetchall():
        receipt=ROOT/'state/receipts'/f"{row['id']}.json"
        if not receipt.exists():continue
        try:
            r=read_json(receipt)
            valid=r['completed_at']>=(row['started'] or 0) and all(os.path.isfile(x['path']) and os.path.getsize(x['path'])==x['bytes'] and file_hash(x['path'])==x['sha256'] for x in r['files'])
            if valid:state.finish(row['id'],r['files']);state.event('Recovered committed worker artifacts',row['id'])
        except (OSError,ValueError,KeyError):pass
