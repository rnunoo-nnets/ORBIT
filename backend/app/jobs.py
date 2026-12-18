"""Bounded background job queue for MILP optimization (single worker, capped queue, time limits)."""
import threading, time, uuid, traceback
from concurrent.futures import ThreadPoolExecutor
from .store import Store

MAX_QUEUE = 4
_exec = ThreadPoolExecutor(max_workers=1)
_jobs: dict = {}
_lock = threading.Lock()


def submit(params: dict):
    with _lock:
        active = [j for j in _jobs.values() if j["status"] in ("queued", "running")]
        if len(active) >= MAX_QUEUE:
            raise RuntimeError("optimization queue is full; try again shortly")
        jid = uuid.uuid4().hex[:12]
        _jobs[jid] = {"job_id": jid, "status": "queued", "progress": [], "created": time.time(), "params": params, "result": None, "error": None}
    _exec.submit(_run, jid)
    return _jobs[jid]


def _run(jid):
    from milp import solve
    job = _jobs[jid]
    job["status"] = "running"; job["started"] = time.time()
    try:
        st = Store.get()
        res = solve(st.huff, st.base, job["params"], progress=lambda m: job["progress"].append({"t": round(time.time() - job["started"], 2), "message": m}))
        job["result"] = res
        job["status"] = {"optimal": "completed", "feasible": "completed", "feasible_time_limited": "completed_time_limited",
                         "infeasible": "infeasible", "failed": "failed"}[res["result_class"]]
    except Exception as e:  # noqa
        job["status"] = "error"; job["error"] = f"{type(e).__name__}: {e}"; job["trace"] = traceback.format_exc()[-2000:]
    job["finished"] = time.time()


def get(jid):
    return _jobs.get(jid)


def latest():
    done = [j for j in _jobs.values() if j["result"] is not None]
    return max(done, key=lambda j: j["finished"]) if done else None
