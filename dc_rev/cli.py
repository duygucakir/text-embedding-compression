from __future__ import annotations
import argparse,json,os,platform,subprocess,sys
from pathlib import Path
from .common import ROOT,write_json
from .plan import load_config,build_plan,overview,disk_estimate

def main(argv=None):
    ap=argparse.ArgumentParser(description='DiscoverComputing_rev1 — reproducible, resumable experiment runner')
    ap.add_argument('--config',type=Path,default=ROOT/'configs/complete.json')
    sub=ap.add_subparsers(dest='command',required=True)
    for name in ['plan','preflight','run','resume','status','retry']:sub.add_parser(name)
    dash=sub.add_parser('dashboard');dash.add_argument('--port',type=int,default=8765)
    ctl=sub.add_parser('control');ctl.add_argument('action',choices=['pause','resume','stop','retry'])
    args=ap.parse_args(argv);c=load_config(args.config);jobs=build_plan(c)
    if c.get('qa',{}).get('enabled') and 'DC_REV_ROOT' not in os.environ:raise RuntimeError('Synthetic QA requires an isolated DC_REV_ROOT')
    if args.command in ('plan','preflight'):
        report=overview(c,jobs);write_json(ROOT/'reports/plan.json',report);write_json(ROOT/'reports/task_manifest.json',jobs)
        from .state import State
        state=State();state.initialize(c,jobs);report['disk']=disk_estimate(c,jobs,state.completed());state.set('disk',report['disk']);state.set('cooldown_seconds',c['cooldown_seconds']);state.close()
        if args.command=='preflight':
            import importlib.metadata,importlib.util,psutil,faiss,torch
            from threadpoolctl import threadpool_info
            modules=['numpy','scipy','scikit-learn','torch','sentence-transformers','faiss-cpu','psutil','huggingface-hub']
            report['environment']=dict(python=sys.version,executable=sys.executable,platform=platform.platform(),machine=platform.machine(),cpu_physical=psutil.cpu_count(logical=False),cpu_logical=psutil.cpu_count(),ram_bytes=psutil.virtual_memory().total,faiss_gpu_available=bool(hasattr(faiss,'get_num_gpus') and faiss.get_num_gpus()>0),cuda_available=torch.cuda.is_available(),mps_encoding_available=torch.backends.mps.is_available(),temperature_measurement='not configured; no privileged sensor access',versions={m:importlib.metadata.version(m) for m in modules},threadpools=threadpool_info())
            write_json(ROOT/'reports/preflight.json',report)
        print(json.dumps(report,indent=2,ensure_ascii=False));return 0 if report['disk']['ok'] else 2
    if args.command in ('run','resume'):
        from .runner import run
        run(c,args.config.resolve())
        from .state import State
        state=State();status=state.get('desired');state.close();return 2 if status=='disk_blocked' else (3 if status=='needs_attention' else 0)
    if args.command=='dashboard':
        from .web import serve
        serve(c,args.config.resolve(),args.port);return 0
    from .state import State
    from .runner import request
    state=State();state.initialize(c,jobs)
    try:
        if args.command=='status':print(json.dumps(state.snapshot(),indent=2,ensure_ascii=False))
        elif args.command=='retry':state.retry_failed()
        else:request(state,args.action)
    finally:state.close()
    return 0
if __name__=='__main__':raise SystemExit(main())
