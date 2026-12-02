"""Run from the repository root with: python pricing_desk.py"""
import json
import math
from datetime import date
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

from asian_options.monte_carlo import price_mc
from asian_options.pricing import tw_price


def bounded(value, name, low, high):
    value = float(value)
    if not math.isfinite(value) or not low <= value <= high:
        raise ValueError(f"{name} must be between {low} and {high}.")
    return value


def valuation(data):
    start = date.fromisoformat(data["start"])
    expiry = date.fromisoformat(data["expiry"])
    days = (expiry - start).days
    if not 1 <= days <= 3653:
        raise ValueError("Choose a maturity after valuation and within ten years.")
    count = bounded(data["fixings"], "Fixings", 1, 504)
    if not count.is_integer() or data["kind"] not in ("call", "put"):
        raise ValueError("Select a call or put and a whole number of fixings.")
    strike = bounded(data["strike"], "Strike", 0.01, 1000000)
    params = dict(spot=bounded(data["spot"], "Spot", 0.01, 1000000),
                  volatility=bounded(data["vol"], "Volatility (%)", 0, 150) / 100,
                  rate=bounded(data["rate"], "Rate (%)", -10, 30) / 100,
                  maturity=days / 365, fixings=int(count), kind=data["kind"])
    result = price_mc(strike, paths=20000, pilot_paths=2000, seed=42, **params)["geometric"]
    return dict(model=result.to_dict(), tw=tw_price(strike, **params))


class Desk(BaseHTTPRequestHandler):
    def respond(self, status, content_type, body):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path != "/":
            return self.send_error(404)
        self.respond(200, "text/html; charset=utf-8",
                     Path(__file__).with_name("pricing_desk.html").read_bytes())

    def do_POST(self):
        if self.path != "/price":
            return self.send_error(404)
        try:
            size = int(self.headers.get("Content-Length", "0"))
            if not 0 < size < 8000 or self.headers.get_content_type() != "application/json":
                raise ValueError("Expected a small JSON pricing request.")
            result = valuation(json.loads(self.rfile.read(size)))
            status = 200
        except (ValueError, KeyError, TypeError) as error:
            status, result = 400, {"error": str(error)}
        self.respond(status, "application/json", json.dumps(result, allow_nan=False).encode())


if __name__ == "__main__":
    with HTTPServer(("127.0.0.1", 8765), Desk) as server:
        print("Open http://127.0.0.1:8765 in your browser.", flush=True)
        server.serve_forever()
