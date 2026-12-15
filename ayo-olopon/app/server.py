"""
Ayo board app: play against the trained DQN or the baseline opponents in the browser.

  cd ayo-olopon
  ../bike-rental/.venv/bin/python app/server.py
  open http://localhost:8767

The rules run here in Python (the same ayo.py the agent trained on); the page only draws the
board and animates moves. The server keeps no game state: each request carries the position.
Only listens on this computer (127.0.0.1). Uses the standard library plus numpy.

API (JSON, POST):
  /api/step  {state, action}  -> {state, path, captured, gained}   play one move
  /api/ai    {state, agent}   -> {action}                          an agent's choice
  /api/qvalues {state}        -> {q: [6 numbers or null]}          the DQN's view of the position
  /api/explain {state, agent} -> how that agent sees the position (features, activations, search values)
GET:
  /api/model/dqn              -> settings, training log, final evaluation of the trained DQN
  /api/model/value            -> the same for the value network
  /api/model/baselines        -> head-to-head results of the baseline opponents
  /api/model/tournament       -> round-robin results of every player (tournament.py)
"""
import json
import random
import numpy as np
import sys
from http.server import ThreadingHTTPServer, SimpleHTTPRequestHandler
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent          # ayo-olopon/
sys.path.insert(0, str(ROOT))
from ayo import Ayo, N, TOTAL, PITS, sow, capture_pits, NO_CAPTURE_LIMIT   # noqa: E402

PORT = 8767
MODEL = ROOT / "models" / "dqn.npz"
VALUE_MODEL = ROOT / "models" / "value.npz"
_loaded = {}
_agents = {}


def _load(path, loader):
    """Load a model file once, and again whenever training writes a new one."""
    if not path.exists():
        return None
    mtime = path.stat().st_mtime
    hit = _loaded.get(path)
    if not hit or hit[0] != mtime:
        _loaded[path] = (mtime, loader(path))
        _agents.clear()
    return _loaded[path][1]


def dqn_net():
    from dqn import MLP
    return _load(MODEL, MLP.load)


def value_net():
    import value
    return _load(VALUE_MODEL, value.load)


def make_agent(name):
    import players
    if name not in players.available():
        raise ValueError(f"unknown or untrained player {name!r}")
    dqn_net(); value_net()                  # pick up retrained models
    if name not in _agents:
        _agents[name] = players.make(name)
    return _agents[name]


def load_state(s):
    """Rebuild a game from the JSON the page sends, checking it is a real position."""
    board, scores = [int(x) for x in s["board"]], [int(x) for x in s["scores"]]
    to_move, quiet = int(s["to_move"]), int(s.get("moves_since_capture", 0))
    if (len(board) != N or len(scores) != 2 or min(board + scores) < 0 or to_move not in (0, 1)
            or sum(board) + sum(scores) != TOTAL or not 0 <= quiet <= NO_CAPTURE_LIMIT):
        raise ValueError("invalid position")
    g = Ayo(board, to_move, scores)
    g.moves_since_capture = quiet
    g.done, g.winner = False, None
    g._check_end()
    return g


def dump_state(g):
    return {"board": g.board, "scores": g.scores, "to_move": g.to_move,
            "moves_since_capture": g.moves_since_capture, "legal": g.legal_actions(),
            "done": g.done, "winner": g.winner}


def api_step(req):
    g = load_state(req["state"])
    a = int(req["action"])
    if a not in g.legal_actions():
        raise ValueError("illegal move")
    # replay the move on a copy to report which pits were sown and captured, for the animation
    board, path = g.board[:], []
    last = sow(board, PITS * g.to_move + a, path)
    captured = capture_pits(board, last, g.to_move)
    before = g.board[:]
    gained = g.step(a)
    return {"state": dump_state(g), "before": before, "path": path, "captured": captured,
            "gained": gained, "mover": 1 - g.to_move, "action": a}


def api_ai(req):
    g = load_state(req["state"])
    if g.done:
        raise ValueError("game is over")
    return {"action": int(make_agent(str(req["agent"]))(g))}


def api_qvalues(req):
    from dqn import features
    g = load_state(req["state"])
    net = dqn_net()
    if net is None or g.done:
        return {"q": [None] * PITS}
    q = net.forward(features(g)[None])[0][0]
    legal = set(g.legal_actions())
    return {"q": [round(float(q[i]), 3) if i in legal else None for i in range(PITS)]}


# ------------------------------------------------------------------ explaining the models
def feature_names():
    """Names for the 39 DQN inputs, in the order dqn.features() builds them."""
    pits = [f"my pit {i + 1}" for i in range(PITS)] + [f"their pit {i + 1}" for i in range(PITS)]
    return ([f"{p}: seeds / 12" for p in pits] + [f"{p}: holds 1 or 2" for p in pits]
            + [f"{p}: empty" for p in pits]
            + ["my captured / 25", "their captured / 25", "moves since capture / 100"])


def read_json(name):
    path = ROOT / "models" / name
    return json.loads(path.read_text()) if path.exists() else None


def model_dqn():
    log_path = ROOT / "models" / "dqn_training_log.npz"
    log = {k: [None if (isinstance(v, float) and np.isnan(v)) else v for v in np.load(log_path)[k].tolist()]
           for k in np.load(log_path).files} if log_path.exists() else None
    net = dqn_net()
    layers = [net.params[0].shape[0]] + [net.params[k].shape[1] for k in range(0, len(net.params), 2)] if net else None
    n_params = int(sum(p.size for p in net.params)) if net else None
    return {"available": net is not None, "config": read_json("dqn_config.json"), "eval": read_json("dqn_eval.json"),
            "log": log, "layers": layers, "n_params": n_params, "feature_names": feature_names()}


SHOW = 14     # hidden neurons drawn per layer in the network picture (the most active ones)


def explain_net(net, x, names, n_out):
    """Push one input through a network and report what each layer does (for the network picture)."""
    out, acts = net.forward(x[None])
    acts = [a[0] for a in acts]                      # [input, hidden..., output]
    shown = [list(range(len(x)))]
    for a in acts[1:-1]:
        shown.append([int(i) for i in np.argsort(-a)[:SHOW]])
    shown.append(list(range(n_out)))
    contrib = []
    for k in range(len(shown) - 1):
        W = net.params[2 * k]
        src, dst = shown[k], shown[k + 1]
        contrib.append((acts[k][src][:, None] * W[np.ix_(src, dst)]).round(4).tolist())
    return {"features": x.round(4).tolist(), "feature_names": names, "layers": [len(a) for a in acts],
            "shown": shown, "activations": [acts[k][shown[k]].round(4).tolist() for k in range(len(acts))],
            "hidden_active": [int((a > 0).sum()) for a in acts[1:-1]], "contrib": contrib,
            "out": out[0].round(4).tolist()}


def explain_dqn(g):
    from dqn import features
    net = dqn_net()
    if net is None:
        raise ValueError("no trained model yet")
    e = explain_net(net, features(g), feature_names(), PITS)
    legal = g.legal_actions()
    e.update(q=e["out"], legal=legal, best=max(legal, key=lambda a: e["out"][a]) if legal else None)
    return e


def explain_value(g):
    import value
    from search import from_game
    net = value_net()
    if net is None:
        raise ValueError("no trained value network yet")
    pos = from_game(g)
    e = explain_net(net, value.features(pos), value.feature_names(), 1)
    kids = value.children(pos)
    vals, _ = value.move_values(net, kids)
    vchild = vals - np.array([k[2] for k in kids])
    e["moves"] = [{"pit": k[0] + 1, "reward": round(k[2], 4), "ends": k[3],
                   "opp_value": None if k[3] else round(float(-vc), 4), "value": round(float(v), 4)}
                  for k, v, vc in zip(kids, vals, vchild)]
    e["best"] = int(kids[int(np.argmax(vals))][0]) + 1
    e["v"] = e["out"][0]
    return e


def explain_deep(g, with_value):
    import value
    from search import Searcher, from_game, seed_eval, play
    if with_value and value_net() is None:
        raise ValueError("no trained value network yet")
    s = Searcher(value.leaf_evaluator(value_net()) if with_value else seed_eval)
    pos = from_game(g)
    moves, top, depth, scores = s.search(pos, seconds=1.0)
    # expected line: the chosen move, then the best replies remembered in the transposition table
    line, a, d = [], moves[0], depth
    while a is not None and d > 0:
        line.append({"player": pos[2], "pit": a + 1})
        pos, _, done = play(pos, a)
        d -= 1
        if done:
            break
        hit = next((s.tt[s._key(pos, k)] for k in range(d, 0, -1) if s._key(pos, k) in s.tt), None)
        a = hit[3] if hit else None
    return {"depth": depth, "nodes": s.nodes, "best": [m + 1 for m in moves],
            "moves": [{"pit": a + 1, "value": round(v, 2)} for a, v in sorted(scores.items())], "line": line}


def api_explain(req):
    g = load_state(req["state"])
    agent = str(req["agent"])
    if g.done:
        raise ValueError("game is over")
    if agent == "dqn":
        return explain_dqn(g)
    if agent == "value":
        return explain_value(g)
    if agent in ("search", "search+value"):
        return explain_deep(g, agent == "search+value")
    if agent in ("minimax2", "minimax4"):
        return explain_search(g, int(agent[7:]))
    if agent == "greedy":
        moves = []
        for a in g.legal_actions():
            moves.append({"pit": a + 1, "captures": g.copy().step(a)})
        return {"moves": moves}
    if agent == "random":
        legal = g.legal_actions()
        return {"moves": [{"pit": a + 1, "prob": 1 / len(legal)} for a in legal]}
    raise ValueError(f"unknown agent {agent!r}")


def model_value():
    log_path = ROOT / "models" / "value_training_log.npz"
    log = None
    if log_path.exists():
        z = np.load(log_path)
        log = {k: [None if np.isnan(v) else v for v in z[k].tolist()] for k in z.files}
    net = value_net()
    import value
    layers = [net.params[0].shape[0]] + [net.params[k].shape[1] for k in range(0, len(net.params), 2)] if net else None
    return {"available": net is not None, "config": read_json("value_config.json"), "eval": read_json("value_eval.json"),
            "log": log, "layers": layers, "n_params": int(sum(p.size for p in net.params)) if net else None,
            "feature_names": value.feature_names()}


ROUTES = {"/api/step": api_step, "/api/ai": api_ai, "/api/qvalues": api_qvalues, "/api/explain": api_explain}
GET_ROUTES = {"/api/model/dqn": model_dqn, "/api/model/value": model_value,
              "/api/model/tournament": lambda: read_json("tournament.json") or {}, "/api/model/baselines": lambda: read_json("baselines.json") or []}


class Handler(SimpleHTTPRequestHandler):
    def __init__(self, *a, **kw):
        super().__init__(*a, directory=str(Path(__file__).parent), **kw)

    def end_headers(self):
        self.send_header("Cache-Control", "no-store")        # always serve the latest page and scripts
        super().end_headers()

    def do_GET(self):
        if self.path in GET_ROUTES:
            return self._json(200, GET_ROUTES[self.path]())
        if self.path == "/api/info":
            import players
            names = players.available()
            order = ["search+value", "search", "value", "dqn", "minimax4", "minimax2", "greedy", "random"]
            names = sorted(names, key=order.index)
            return self._json(200, {"has_model": MODEL.exists(),
                                    "agents": [{"name": n, "label": players.DESCRIPTIONS[n]} for n in names]})
        return super().do_GET()

    def do_POST(self):
        fn = ROUTES.get(self.path)
        if not fn:
            return self._json(404, {"error": "not found"})
        try:
            n = int(self.headers.get("Content-Length", 0))
            req = json.loads(self.rfile.read(min(n, 100_000)) or b"{}")
            return self._json(200, fn(req))
        except (ValueError, KeyError, TypeError) as e:
            return self._json(400, {"error": str(e)})

    def _json(self, code, obj):
        body = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, fmt, *args):
        if "/api/" not in (args[0] if args else ""):
            super().log_message(fmt, *args)


if __name__ == "__main__":
    random.seed()
    print(f"Ayo board: http://localhost:{PORT}", flush=True)
    ThreadingHTTPServer(("127.0.0.1", PORT), Handler).serve_forever()
