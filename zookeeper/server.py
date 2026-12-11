"""Serve predictions on 127.0.0.1 with the champion and the canary.

GET  /models   champion and challenger versions and the canary share
POST /predict  {"players": [{"player_id": ..., <features>}, ...]}
               -> {"predictions": [{"player_id", "returns", "model"}]}
POST /reload   read the aliases again (after a promotion or rollback)
"""
import json
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pandas as pd
from mlflow import MlflowClient

from . import keeper
from .data import FEATURES
from .router import Router


class State:
    def __init__(self, home):
        self.client = keeper.setup(home)
        self.reload()

    def reload(self):
        self.champ_v = keeper._alias_version(self.client, "champion")
        self.chal_v = keeper._alias_version(self.client, "challenger")
        self.router = Router(keeper.load("champion"),
                             keeper.load("challenger") if self.chal_v else None,
                             keeper.CANARY_SHARE)

    def describe(self):
        return {"champion": int(self.champ_v.version),
                "challenger": int(self.chal_v.version) if self.chal_v else None,
                "canary_share": self.router.share}


def make_handler(state):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def send(self, code, obj):
            body = json.dumps(obj).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path == "/models":
                return self.send(200, state.describe())
            self.send(404, {"error": "not found"})

        def do_POST(self):
            if self.path == "/reload":
                state.reload()
                return self.send(200, state.describe())
            if self.path != "/predict":
                return self.send(404, {"error": "not found"})
            try:
                body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))))
                df = pd.DataFrame(body["players"])
                missing = [c for c in ["player_id"] + FEATURES if c not in df.columns]
                if missing:
                    return self.send(400, {"error": f"missing fields: {missing}"})
            except (ValueError, KeyError, TypeError) as e:
                return self.send(400, {"error": str(e)})
            preds, mask = state.router.route(df)
            d = state.describe()
            out = [{"player_id": pid, "returns": bool(p),
                    "model": f"v{d['challenger']} canary" if m else f"v{d['champion']} champion"}
                   for pid, p, m in zip(df["player_id"], preds, mask)]
            self.send(200, {"predictions": out})
    return Handler


def serve(home, port=8077):
    """Serve the champion and the canary from the registry in `home` on 127.0.0.1:`port` until stopped."""
    state = State(home)
    httpd = ThreadingHTTPServer(("127.0.0.1", port), make_handler(state))
    print(f"serving on http://127.0.0.1:{port}/ {state.describe()}", flush=True)
    httpd.serve_forever()


if __name__ == "__main__":
    serve(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 8077)
