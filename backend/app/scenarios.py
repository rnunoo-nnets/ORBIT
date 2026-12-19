"""Versioned scenario persistence (SQLite) for the single isolated demo workspace."""
import json, os, sqlite3, threading, time, uuid
from pathlib import Path

DB = Path(os.environ.get("NEXUS_DB", Path(__file__).resolve().parents[2] / "artifacts" / "nexus_demo.sqlite"))
WORKSPACE = "demo"
_lock = threading.Lock()


def _conn():
    c = sqlite3.connect(DB, check_same_thread=False)
    c.execute("""create table if not exists scenarios (id text, version integer, workspace text, name text, spec text, result text,
                 created real, primary key (id, version))""")
    c.execute("create table if not exists audit (ts real, workspace text, action text, detail text)")
    return c


def audit(action, detail):
    with _lock, _conn() as c:
        c.execute("insert into audit values (?,?,?,?)", (time.time(), WORKSPACE, action, json.dumps(detail)[:2000]))


def create(name, spec):
    sid = uuid.uuid4().hex[:10]
    with _lock, _conn() as c:
        c.execute("insert into scenarios values (?,?,?,?,?,?,?)", (sid, 1, WORKSPACE, name, json.dumps(spec), None, time.time()))
    audit("create_scenario", {"id": sid, "name": name})
    return get(sid)


def update(sid, name, spec):
    cur = get(sid)
    if not cur:
        return None
    with _lock, _conn() as c:
        c.execute("insert into scenarios values (?,?,?,?,?,?,?)", (sid, cur["version"] + 1, WORKSPACE, name or cur["name"], json.dumps(spec), None, time.time()))
    audit("edit_scenario", {"id": sid})
    return get(sid)


def duplicate(sid):
    cur = get(sid)
    return create(cur["name"] + " (copy)", cur["spec"]) if cur else None


def save_result(sid, version, result):
    with _lock, _conn() as c:
        c.execute("update scenarios set result=? where id=? and version=?", (json.dumps(result), sid, version))


def _row(r):
    return {"id": r[0], "version": r[1], "name": r[3], "spec": json.loads(r[4]), "result": json.loads(r[5]) if r[5] else None, "created": r[6]}


def get(sid, version=None):
    with _lock, _conn() as c:
        if version:
            r = c.execute("select * from scenarios where id=? and version=? and workspace=?", (sid, version, WORKSPACE)).fetchone()
        else:
            r = c.execute("select * from scenarios where id=? and workspace=? order by version desc limit 1", (sid, WORKSPACE)).fetchone()
    return _row(r) if r else None


def list_all():
    with _lock, _conn() as c:
        rows = c.execute("""select s.* from scenarios s join (select id, max(version) v from scenarios where workspace=? group by id) m
                            on s.id=m.id and s.version=m.v order by created desc""", (WORKSPACE,)).fetchall()
    return [{k: v for k, v in _row(r).items() if k != "result"} | {"has_result": r[5] is not None} for r in rows]


def delete(sid):
    with _lock, _conn() as c:
        c.execute("delete from scenarios where id=? and workspace=?", (sid, WORKSPACE))
    audit("delete_scenario", {"id": sid})


def reset():
    with _lock, _conn() as c:
        c.execute("delete from scenarios where workspace=?", (WORKSPACE,))
    audit("reset_workspace", {})


def latest_result(sid=None):
    if sid:
        s = get(sid)
        return s["result"] if s else None
    with _lock, _conn() as c:
        r = c.execute("select result from scenarios where result is not null and workspace=? order by created desc limit 1", (WORKSPACE,)).fetchone()
    return json.loads(r[0]) if r else None
