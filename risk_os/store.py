"""Private frozen project revisions. All metadata and audit commits are transactional."""
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import secrets
import sqlite3
import time


class Problem(ValueError):
    pass


def encode(x):
    return json.dumps(x,ensure_ascii=False,allow_nan=False,separators=(',',':'))


def digest(x):
    return hashlib.sha256(json.dumps(x,sort_keys=True,allow_nan=False).encode()).hexdigest()


def token():
    return secrets.token_hex(16)


def write_obj(path, obj):
    tmp=path.with_suffix('.tmp')
    with tmp.open('x',encoding='utf8') as f:
        f.write(encode(obj))
        f.flush()
        os.fsync(f.fileno())
    tmp.replace(path)


def read_obj(path):
    return json.loads(path.read_text(encoding='utf8'))


class Workspace:
    def __init__(self, root):
        self.root=Path(root).expanduser().resolve()
        self.root.mkdir(mode=0o700,parents=True,exist_ok=True)
        if os.name=='posix' and self.root.stat().st_mode & 0o077:
            raise Problem("请选择仅当前用户可访问的数据目录，权限 700。")
        self.db=self.root/'state.sqlite3'
        with self.tx() as c:
            c.executescript("""
            CREATE TABLE IF NOT EXISTS projects(
                id TEXT PRIMARY KEY, fingerprint TEXT, rev INTEGER, doc TEXT, updated INTEGER);
            CREATE TABLE IF NOT EXISTS versions(
                project TEXT, rev INTEGER, doc TEXT, PRIMARY KEY(project,rev));
            CREATE TABLE IF NOT EXISTS jobs(
                id TEXT PRIMARY KEY,project TEXT,action TEXT,key TEXT,request_hash TEXT,
                status TEXT,progress REAL,message TEXT,UNIQUE(project,key));
            CREATE TABLE IF NOT EXISTS audit(
                seq INTEGER PRIMARY KEY, project TEXT, action TEXT, ref TEXT, at INTEGER);
            CREATE TABLE IF NOT EXISTS reports(
                id TEXT PRIMARY KEY,project TEXT,expiry INTEGER,revoked INTEGER,doc TEXT);
            CREATE TABLE IF NOT EXISTS seals(
                fingerprint TEXT PRIMARY KEY,plan TEXT,state TEXT,run TEXT,exposed INTEGER);
            PRAGMA user_version=1;
            """)

    @contextmanager
    def tx(self):
        c=sqlite3.connect(self.db,timeout=20,isolation_level=None)
        c.row_factory=sqlite3.Row
        try:
            c.execute("BEGIN IMMEDIATE")
            yield c
            c.commit()
        except BaseException:
            c.rollback()
            raise
        finally:
            c.close()

    @staticmethod
    def audit(c,pid,action,ref=''):
        c.execute("INSERT INTO audit(project,action,ref,at) VALUES(?,?,?,?)",
                  (pid,action,ref,int(time.time())))

    @staticmethod
    def read(c,pid,rev=None):
        row=(c.execute("SELECT doc FROM projects WHERE id=?",(pid,)) if rev is None else
             c.execute("SELECT doc FROM versions WHERE project=? AND rev=?",(pid,rev))).fetchone()
        if not row:
            raise Problem("找不到指定项目或版本。")
        return json.loads(row[0])

    def put(self,c,s,fp):
        s["revision"]+=1
        pid,rev,doc=s["id"],s["revision"],encode(s)
        c.execute("INSERT INTO versions VALUES(?,?,?)",(pid,rev,doc))
        c.execute("""INSERT INTO projects VALUES(?,?,?,?,?) ON CONFLICT(id)
                     DO UPDATE SET rev=excluded.rev,doc=excluded.doc,updated=excluded.updated""",
                  (pid,fp,rev,doc,int(time.time())))

    def projects(self):
        with self.tx() as c:
            return [dict(r) for r in c.execute("""SELECT id,rev,updated,
                json_extract(doc,'$.name') name,json_extract(doc,'$.stage') stage
                FROM projects ORDER BY updated DESC,rowid DESC""")]

    def state(self,pid,revision=None):
        with self.tx() as c:
            s=self.read(c,pid,revision)
            s["versions"]=[dict(r) for r in c.execute("""SELECT rev,json_extract(doc,'$.stage') stage
                       FROM versions WHERE project=? ORDER BY rev DESC LIMIT 100""",(pid,))]
            s["audit"]=[dict(r) for r in c.execute("""SELECT action,at FROM audit WHERE project=?
                       ORDER BY seq DESC LIMIT 20""",(pid,))]
            j=c.execute("""SELECT id,status,action,progress,message FROM jobs WHERE project=?
                           ORDER BY rowid DESC LIMIT 1""",(pid,)).fetchone()
            s["job"]=dict(j) if j else None
            seal=c.execute("""SELECT state,exposed FROM seals JOIN projects USING(fingerprint)
                              WHERE projects.id=?""",(pid,)).fetchone()
            if s.get("report"):
                r=c.execute("SELECT revoked,expiry FROM reports WHERE id=?",(s["report"]["id"],)).fetchone()
                s["report"]["inactive"]=bool(not r or r["revoked"] or r["expiry"]<=time.time())
            s["holdout"]=dict(seal)
            return s

    def report(self,rid,revoke=False):
        with self.tx() as c:
            r=c.execute("SELECT * FROM reports WHERE id=?",(rid,)).fetchone()
            if not r or r["revoked"] or r["expiry"]<=time.time():
                raise Problem("该报告不存在、已撤销或已过期。")
            if revoke:
                c.execute("UPDATE reports SET revoked=1 WHERE id=?",(rid,))
            self.audit(c,r["project"],"report_revoke" if revoke else "report_read",rid)
            return {} if revoke else json.loads(r["doc"])
