from __future__ import annotations
import sqlite3,json,time,os,contextlib
from pathlib import Path
from .common import ROOT, fingerprint, file_hash, read_json

class State:
    def __init__(self,path=None):
        self.path=Path(path or ROOT/'state/run.sqlite');self.path.parent.mkdir(parents=True,exist_ok=True)
        self.db=sqlite3.connect(self.path,timeout=30);self.db.row_factory=sqlite3.Row
        self.db.executescript('''PRAGMA journal_mode=WAL; PRAGMA synchronous=FULL;
        CREATE TABLE IF NOT EXISTS meta(key TEXT PRIMARY KEY,value TEXT NOT NULL);
        CREATE TABLE IF NOT EXISTS tasks(id TEXT PRIMARY KEY,kind TEXT,payload TEXT,deps TEXT,reviewers TEXT,labels TEXT,status TEXT DEFAULT 'pending',attempts INTEGER DEFAULT 0,started REAL,finished REAL,error TEXT,receipts TEXT);
        CREATE TABLE IF NOT EXISTS events(id INTEGER PRIMARY KEY AUTOINCREMENT,at REAL,task_id TEXT,message TEXT);
        CREATE TABLE IF NOT EXISTS cooled_groups(name TEXT PRIMARY KEY,completed_at REAL NOT NULL);
        ''');self.db.commit()
        columns={r[1] for r in self.db.execute('PRAGMA table_info(tasks)')}
        for name,decl in [('priority','INTEGER DEFAULT 99'),('phase',"TEXT DEFAULT 'preparation'"),('cooldown_group','TEXT')]:
            if name not in columns:self.db.execute(f'ALTER TABLE tasks ADD COLUMN {name} {decl}')
        self.db.commit()
    def close(self):self.db.close()
    def get(self,key,default=None):
        r=self.db.execute('SELECT value FROM meta WHERE key=?',(key,)).fetchone();return json.loads(r[0]) if r else default
    def set(self,key,value):
        self.db.execute('INSERT OR REPLACE INTO meta VALUES(?,?)',(key,json.dumps(value)));self.db.commit()
    def event(self,message,task=None):
        self.db.execute('INSERT INTO events(at,task_id,message) VALUES(?,?,?)',(time.time(),task,message));self.db.commit()
    def initialize(self,config,jobs):
        h=fingerprint(config);old=self.get('config_hash')
        if old and old!=h:
            started=self.db.execute("SELECT count(*) FROM tasks WHERE attempts>0 OR started IS NOT NULL OR status!='pending'").fetchone()[0]
            if started:raise RuntimeError('Configuration changed. Use a separate run/state directory; existing results are not mixed.')
            with self.db:
                self.db.execute('DELETE FROM tasks');self.db.execute('DELETE FROM cooled_groups')
            self.event('Updated an unstarted plan; no measurements existed')
        self.set('config_hash',h)
        with self.db:
            for j in jobs:self.db.execute('INSERT OR IGNORE INTO tasks(id,kind,payload,deps,reviewers,labels,priority,phase,cooldown_group) VALUES(?,?,?,?,?,?,?,?,?)',(j['id'],j['kind'],json.dumps(j['payload']),json.dumps(j['deps']),json.dumps(j['reviewers']),json.dumps(j['labels']),j.get('priority',99),j.get('phase','preparation'),j.get('cooldown_group')))
        if self.get('desired') is None:self.set('desired','paused')
    def recover(self,cooldown):
        n=self.db.execute("SELECT count(*) FROM tasks WHERE status='running'").fetchone()[0]
        with self.db:self.db.execute("UPDATE tasks SET status='pending',attempts=max(0,attempts-1),error='Interrupted; restarting incomplete task' WHERE status='running'")
        if n:self.event(f'Recovered {n} interrupted task(s); existing group cooldown retained')
    def completed(self):return {r[0] for r in self.db.execute("SELECT id FROM tasks WHERE status='done'")}
    def next_job(self,max_attempts):
        done=self.completed()
        # Hard stage barrier: a failed core result cannot send the runner into days of ablations.
        priority=self.db.execute("SELECT min(priority) FROM tasks WHERE status!='done'").fetchone()[0]
        for row in self.db.execute("SELECT * FROM tasks WHERE status='pending' AND attempts<? AND priority=? ORDER BY rowid",(max_attempts,priority)):
            if set(json.loads(row['deps']))<=done:
                j=dict(row)
                for k in ['payload','deps','reviewers','labels']:j[k]=json.loads(j[k])
                return j
        return None
    def schedule_group_cooldown(self,seconds):
        """Durably rest once per completed phase/model/corpus, including after controller recovery."""
        now=time.time();names=[]
        with self.db:
            rows=self.db.execute("""SELECT cooldown_group FROM tasks WHERE cooldown_group IS NOT NULL
                GROUP BY cooldown_group HAVING sum(CASE WHEN status!='done' THEN 1 ELSE 0 END)=0
                AND cooldown_group NOT IN (SELECT name FROM cooled_groups)""").fetchall()
            for row in rows:
                name=row[0];self.db.execute('INSERT INTO cooled_groups VALUES(?,?)',(name,now));names.append(name)
            if names:
                deadline=max(now,self.get('cooldown_until',0))+seconds*len(names)
                self.db.execute('INSERT OR REPLACE INTO meta VALUES(?,?)',('cooldown_until',json.dumps(deadline)))
        if names:self.event(f'Group cooldown: {len(names)} × {seconds}s; '+', '.join(names))
        return names
    def start(self,id):
        with self.db:self.db.execute("UPDATE tasks SET status='running',started=?,attempts=attempts+1,error=NULL WHERE id=?",(time.time(),id))
        self.set('current',id)
    def finish(self,id,receipts):
        with self.db:self.db.execute("UPDATE tasks SET status='done',finished=?,receipts=?,error=NULL WHERE id=?",(time.time(),json.dumps(receipts),id))
        self.set('current',None)
    def fail(self,id,error,attempts,max_attempts):
        status='failed' if attempts>=max_attempts else 'pending'
        with self.db:self.db.execute('UPDATE tasks SET status=?,finished=?,error=? WHERE id=?',(status,time.time(),error[-6000:],id))
        self.set('current',None);self.event(error[-1000:],id)
    def validate_done(self):
        broken=[]
        for row in self.db.execute("SELECT id,receipts FROM tasks WHERE status='done'").fetchall():
            for r in json.loads(row['receipts'] or '[]'):
                path=Path(r['path'])
                if not path.exists() or path.stat().st_size!=r['bytes'] or file_hash(path)!=r['sha256']:
                    broken.append(row['id']);break
        # Invalidate dependent results transitively, never delete any file.
        invalid=set(broken)
        changed=True
        while changed:
            changed=False
            for row in self.db.execute("SELECT id,deps FROM tasks WHERE status='done'"):
                if row['id'] not in invalid and set(json.loads(row['deps']))&invalid:invalid.add(row['id']);changed=True
        with self.db:
            for id in invalid:self.db.execute("UPDATE tasks SET status='pending',attempts=0,error='Artifact validation failed or dependency invalidated' WHERE id=?",(id,))
            self.db.execute("DELETE FROM cooled_groups WHERE name IN (SELECT cooldown_group FROM tasks WHERE status!='done')")
        return sorted(invalid)
    def retry_failed(self):
        with self.db:self.db.execute("UPDATE tasks SET status='pending',attempts=0,error=NULL WHERE status='failed'")
    def snapshot(self):
        counts={r[0]:r[1] for r in self.db.execute('SELECT status,count(*) FROM tasks GROUP BY status')}
        phases=[dict(r) for r in self.db.execute('SELECT kind,status,count(*) AS n FROM tasks GROUP BY kind,status')]
        stages=[dict(r) for r in self.db.execute('SELECT phase,min(priority) AS priority,status,count(*) AS n FROM tasks GROUP BY phase,status ORDER BY priority')]
        groups=self.db.execute('SELECT count(DISTINCT cooldown_group) FROM tasks').fetchone()[0]
        cooled=self.db.execute('SELECT count(*) FROM cooled_groups').fetchone()[0]
        latest=[dict(r) for r in self.db.execute('SELECT id,kind,status,finished,error FROM tasks WHERE finished IS NOT NULL ORDER BY finished DESC LIMIT 12')]
        events=[dict(r) for r in self.db.execute('SELECT * FROM events ORDER BY id DESC LIMIT 12')]
        now=time.time();current=self.get('current');progress={}
        if current:
            pf=ROOT/'state/progress'/f'{current}.json'
            if pf.exists():
                with contextlib.suppress(Exception):progress=read_json(pf)
        coverage={}
        for row in self.db.execute('SELECT reviewers,status FROM tasks'):
            for r in json.loads(row[0]):coverage.setdefault(r,{});coverage[r][row[1]]=coverage[r].get(row[1],0)+1
        worker_active=False
        pid=self.get('worker_pid')
        if pid:
            try:
                import psutil
                p=psutil.Process(pid);cmd=p.cmdline();worker_active=p.is_running() and p.status()!=psutil.STATUS_ZOMBIE and 'dc_rev.worker' in cmd and any(str(ROOT/'state/jobs') in x for x in cmd)
            except psutil.Error:pass
        display=self.get('desired','paused')
        if worker_active and display in ('paused','stopped'):display='pausing' if display=='paused' else 'stopping'
        elif display=='running' and not self.runner_alive() and not worker_active:display='resume_required'
        elapsed=sum(r[0] or 0 for r in self.db.execute("SELECT finished-started FROM tasks WHERE status='done'"));n=counts.get('done',0);remaining=sum(v for k,v in counts.items() if k!='done')
        rest=max(0,self.get('cooldown_until',0)-now)
        return dict(display_status=display,now=now,counts=counts,total=sum(counts.values()),phases=phases,stages=stages,cooldown_groups=groups,cooled_groups=cooled,current=current,progress=progress,desired=self.get('desired','paused'),runner_pid=self.get('runner_pid'),runner_alive=self.runner_alive(),cooldown_remaining=rest,disk=self.get('disk'),latest=latest,events=events,coverage=coverage,eta_seconds=(elapsed/n)*remaining+max(0,groups-cooled)*self.get('cooldown_seconds',30)+rest if n else None)
    def runner_alive(self):
        pid=self.get('runner_pid')
        if not pid:return False
        try:
            import psutil
            p=psutil.Process(pid);cmd=p.cmdline()
            return p.is_running() and p.status()!=psutil.STATUS_ZOMBIE and Path(p.cwd()).resolve()==ROOT and 'dc_rev.cli' in cmd and any(x in cmd for x in ['run','resume'])
        except (OSError,psutil.Error):return False
