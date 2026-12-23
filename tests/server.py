import argparse
import json
import sys
import time
from http.server import BaseHTTPRequestHandler, HTTPServer


parser = argparse.ArgumentParser()
parser.add_argument("--port", type=int)
args, _ = parser.parse_known_args()


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *_):
        pass

    def answer(self, body, kind="application/json"):
        self.send_response(200)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        self.answer(json.dumps({"status": "ok", "media_marker": "<image>"}).encode())

    def do_POST(self):
        request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        assert request["temperature"] == 0 and "<image>" in request["prompt"]["prompt_string"]
        words = ["یہ ", "اردو ", "ہے ", "١٢"]
        events = [dict(content=word, tokens=[i], stop=False, tokens_predicted=i + 1) for i, word in enumerate(words)]
        events.append(dict(content="", stop=True, stop_type="eos", truncated=False, tokens_evaluated=9,
                           tokens_predicted=len(words)))
        self.answer("".join(f"data: {json.dumps(event)}\n\n" for event in events).encode(), "text/event-stream")


time.sleep(0.2)
HTTPServer(("127.0.0.1", args.port), Handler).serve_forever()
sys.exit(0)
