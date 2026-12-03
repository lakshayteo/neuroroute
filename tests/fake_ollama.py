"""Stand-in for an Ollama server, to test the LLM plumbing offline (NOT a language model).
It answers from the retrieved context with simple pattern logic, so it exercises request/response
handling, search loops and confidence checks; it says nothing about real-model accuracy."""
import json, re, sys
from http.server import BaseHTTPRequestHandler, HTTPServer
sys.path.insert(0, ".")
from neuroroute.kb import World
from neuroroute.components import Reader, REL, target_type
W = World(7); R = Reader(W)


def facts(ctx):
    out = {}
    for sent in ctx.splitlines():
        for rel, (_s, _t, rx, ea, ab) in REL.items():
            m = rx.match(sent.strip())
            if m: out[(rel, m.group(ea))] = m.group(ab)
    return out


class H(BaseHTTPRequestHandler):
    def do_POST(self):
        d = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        sysm, user = d["messages"][0]["content"], d["messages"][1]["content"]
        ctx, q = user.split("\n\nQuestion: ")[0], user.split("\n\nQuestion: ")[1]
        f, ents, tt = facts(ctx), R.entities(q), target_type(q)
        cur, reply = (ents[0] if ents else None), None
        loop = "SEARCH:" in sysm
        for _ in range(4):  # walk the chain as far as the context allows
            nxt = next((v for (rel, e), v in f.items() if e == cur and W.etype.get(v) and (REL[rel][1] == tt or (tt == "capital" and rel == "capital"))), None)
            if nxt: reply = nxt; break
            step = next(((rel, v) for (rel, e), v in f.items() if e == cur and rel in ("hq", "in", "founded")), None)
            if not step: break
            cur = step[1]
        if loop:
            txt = f"ANSWER: {reply}" if reply else f"SEARCH: {cur} headquartered city country currency"
        else:
            direct = next((v for (rel, e), v in f.items() if e == (ents[0] if ents else None) and REL[rel][1] in (tt, "city" if tt == "capital" else tt)), None)
            txt = direct or "UNKNOWN"
        body = json.dumps({"message": {"content": txt}, "prompt_eval_count": len(user) // 4, "eval_count": 8}).encode()
        self.send_response(200); self.send_header("Content-Type", "application/json"); self.end_headers(); self.wfile.write(body)
    def log_message(self, *a): pass


if __name__ == "__main__":
    HTTPServer(("", 11434), H).serve_forever()
