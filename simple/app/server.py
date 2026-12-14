"""
Local control app: runs the pipeline.py steps for you and shows their output.

  cd simple
  .venv/bin/python app/server.py
  open http://localhost:8766

Only listens on this computer (127.0.0.1). One job runs at a time; each job's output is
written to runs/<run>/logs/<step>.log as well as shown in the app.
Uses only the Python standard library.
"""
import json
import re
import subprocess
import sys
import threading
import time
from http.server import ThreadingHTTPServer, SimpleHTTPRequestHandler
from pathlib import Path
from urllib.parse import urlparse

ROOT = Path(__file__).resolve().parent.parent          # simple/
sys.path.insert(0, str(ROOT))
from pipeline import RUNS, run_id_for, default_move     # noqa: E402

PORT = 8766
RUN_RE = re.compile(r"^[A-Za-z0-9_\-]{1,40}$")
FILES = ["config.json", "zones.npz", "baselines.json", "train_config.json", "dqn.npz",
         "training_log.npz", "eval.json", "figures/learning_curve.png", "figures/comparison.png", "model.json"]

job = {}            # the current or last job
lock = threading.Lock()


def build_command(step, p):
    """The exact command for a step. The app shows this same text before running it."""
    py = [sys.executable, "-u", "pipeline.py"]
    if step == "prepare":
        z, b = int(p["zones"]), int(p["bikes"])
        m = int(p.get("move") or default_move(b))
        if not (2 <= z <= 20 and 4 <= b <= 400 and 1 <= m <= 20):
            raise ValueError("zones 2-20, bikes 4-400, truck size 1-20")
        return run_id_for(z, b, m), py + ["prepare", "--zones", str(z), "--bikes", str(b), "--move", str(m)]
    run = str(p.get("run", ""))
    if not RUN_RE.match(run) or not (RUNS / run / "config.json").exists():
        raise ValueError("unknown run")
    if step == "train":
        e, lr = int(p["episodes"]), float(p["lr"])
        layers = [int(x) for x in str(p["hidden"]).replace(" ", "").split(",") if x]
        if not (250 <= e <= 200_000 and 1e-6 <= lr <= 0.1 and 1 <= len(layers) <= 4
                and all(8 <= n <= 1024 for n in layers)):
            raise ValueError("episodes 250-200000, 1-4 hidden layers of 8-1024 units, lr 1e-6-0.1")
        return run, py + ["train", "--run", run, "--episodes", str(e), "--hidden", ",".join(map(str, layers)),
                          "--lr", repr(lr)]
    if step in ("baselines", "evaluate", "export"):
        return run, py + [step, "--run", run]
    raise ValueError("unknown step")


def start_job(step, params):
    with lock:
        if job.get("proc") and job["proc"].poll() is None:
            raise ValueError(f"'{job['step']}' is still running for {job['run']}")
        run, cmd = build_command(step, params)
        logs = RUNS / run / "logs"
        logs.mkdir(parents=True, exist_ok=True)
        log_path = logs / f"{step}.log"
        f = open(log_path, "w")
        shown = " ".join([".venv/bin/python"] + cmd[2:])
        f.write(f"$ {shown}\n"); f.flush()
        proc = subprocess.Popen(cmd, cwd=ROOT, stdout=f, stderr=subprocess.STDOUT)
        job.clear()
        job.update(step=step, run=run, cmd=shown, log=log_path, proc=proc, started=time.time(),
                   total=int(params.get("episodes", 0)) if step == "train" else 0)
        return status()


def status():
    if not job:
        return {"running": False}
    proc = job["proc"]
    text = job["log"].read_text(errors="replace") if job["log"].exists() else ""
    lines = text.splitlines()
    out = {"step": job["step"], "run": job["run"], "cmd": job["cmd"], "running": proc.poll() is None,
           "returncode": proc.poll(), "elapsed": round(time.time() - job["started"]),
           "log": "\n".join(lines[-60:]), "log_path": str(job["log"].relative_to(ROOT))}
    if job["step"] == "train":     # progress lines look like: "ep   2000 | eps 0.95 | ... lost  2.5%, moved 11.4 | 5s"
        pts = []
        for ln in lines:
            m = re.match(r"ep\s+(\d+) .*net rentals\s+([\d.]+), lost\s+([\d.]+)%", ln)
            if m:
                pts.append([int(m[1]), float(m[3]), float(m[2])])
        out.update(total=job["total"], points=pts)
    return out


def network(run, shown=14, per_node=5):
    """What the network picture needs: layer sizes, the most important units of each layer
    (all inputs; the hidden units and outputs with the strongest connections), and each shown
    unit's strongest incoming connections among the shown units of the layer before."""
    import numpy as np
    from pipeline import make_run_env, zone_labels
    from dqn import MLP
    d = RUNS / run
    live = d / "dqn_live.npz"
    training = bool(job.get("proc") and job["proc"].poll() is None and job.get("run") == run and job.get("step") == "train")
    path = live if training and live.exists() else d / "dqn.npz"
    if not path.exists():
        return {"run": run, "source": None}
    z = np.load(path)
    params = MLP.load(str(path)).params
    Ws = params[0::2]
    sizes = [Ws[0].shape[0]] + [W.shape[1] for W in Ws]
    env = make_run_env(run)
    codes = env.zone_names
    labels_in = [f"{h:02d}:00" for h in range(24)] + [f"bikes {c}" for c in codes]
    labels_out = [env.action_name(a) if env.n_zones != 3 else
                  ("stay" if a == 0 else f"{codes[env.actions[a][0]]}->{codes[env.actions[a][1]]}")
                  for a in range(env.n_actions)]
    layers = [{"size": sizes[0], "shown": list(range(sizes[0])), "labels": labels_in}]
    for k in range(1, len(sizes)):
        W_in = Ws[k - 1]
        incoming = np.linalg.norm(W_in, axis=0)
        outgoing = np.linalg.norm(Ws[k], axis=1) if k < len(Ws) else np.ones_like(incoming)
        score = incoming * outgoing
        if sizes[k] <= shown:
            idx = list(range(sizes[k]))
        else:
            idx = sorted(np.argsort(-score)[:shown].tolist())
            if k == len(sizes) - 1 and 0 not in idx:      # always show "stay"
                idx = sorted([0] + idx[:-1])
        layers.append({"size": sizes[k], "shown": idx,
                       "labels": [labels_out[i] for i in idx] if k == len(sizes) - 1 else [f"unit {i}" for i in idx]})
    edges = []
    for k in range(1, len(sizes)):
        src, dst, W = layers[k - 1]["shown"], layers[k]["shown"], Ws[k - 1]
        sub = W[np.ix_(src, dst)]
        top = np.max(np.abs(sub)) or 1.0
        for j in range(len(dst)):
            for i in np.argsort(-np.abs(sub[:, j]))[:per_node]:
                edges.append([k, int(i), j, round(float(sub[i, j] / top), 3)])
    return {"run": run, "source": "live" if path == live else "trained",
            "episode": int(z["episode"]) if "episode" in z.files else None,
            "sizes": sizes, "weights": int(sum(p.size for p in params)), "layers": layers, "edges": edges,
            "zones": {"codes": codes, "labels": zone_labels(run, np.load(d / "zones.npz"))}}


def runs_list():
    out = []
    RUNS.mkdir(exist_ok=True)
    for d in sorted(RUNS.iterdir(), key=lambda d: d.stat().st_mtime, reverse=True):
        if not (d / "config.json").exists():
            continue
        info = {"run": d.name, "config": json.loads((d / "config.json").read_text()),
                "files": {f: (d / f).exists() for f in FILES}}
        if (d / "training_log.npz").exists():     # saved learning curve: [episode, lost %, net rentals]
            import numpy as np
            t = np.load(d / "training_log.npz")
            info["train_points"] = [[int(e), round(float(l), 2), round(float(n), 2)]
                                    for e, l, n in zip(t["episode"], t["eval_lost_pct"], t["eval_net"])]
        for name in ("baselines", "eval", "train_config"):
            if (d / f"{name}.json").exists():
                info[name] = json.loads((d / f"{name}.json").read_text())
        out.append(info)
    return {"root": str(ROOT), "runs_dir": str(RUNS), "python": ".venv/bin/python", "runs": out}


class Handler(SimpleHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def send_json(self, obj, code=200):
        body = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def send_file(self, path):
        path = path.resolve()
        if not path.is_file() or not (path.is_relative_to(ROOT / "runs") or path.is_relative_to(ROOT / "app")
                                      or path.is_relative_to(ROOT / "ui")):
            return self.send_error(404)
        ctype = {".html": "text/html; charset=utf-8", ".json": "application/json", ".png": "image/png",
                 ".log": "text/plain; charset=utf-8"}.get(path.suffix, "application/octet-stream")
        data = path.read_bytes()
        self.send_response(200)
        self.send_header("Content-Type", ctype)
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        u = urlparse(self.path).path
        if u == "/":
            return self.send_file(ROOT / "app" / "index.html")
        if u == "/api/runs":
            return self.send_json(runs_list())
        if u == "/api/job":
            return self.send_json(status())
        if u == "/api/net":
            from urllib.parse import parse_qs
            run = parse_qs(urlparse(self.path).query).get("run", [""])[0]
            if not RUN_RE.match(run) or not (RUNS / run / "config.json").exists():
                return self.send_json({"error": "unknown run"}, 400)
            return self.send_json(network(run))
        if u in ("/viewer", "/viewer/"):
            return self.send_file(ROOT / "ui" / "index.html")
        if u.startswith("/runs/"):
            return self.send_file(ROOT / u.lstrip("/"))
        return self.send_error(404)

    def do_POST(self):
        u = urlparse(self.path).path
        try:
            body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0)) or b"{}"))
            if u.startswith("/api/run/"):
                return self.send_json(start_job(u.rsplit("/", 1)[1], body))
            if u == "/api/stop":
                if job.get("proc") and job["proc"].poll() is None:
                    job["proc"].terminate()
                return self.send_json(status())
        except (ValueError, KeyError) as e:
            return self.send_json({"error": str(e)}, 400)
        return self.send_error(404)


if __name__ == "__main__":
    print(f"Bike agent workshop: http://localhost:{PORT}  (Ctrl+C to stop)")
    ThreadingHTTPServer(("127.0.0.1", PORT), Handler).serve_forever()
