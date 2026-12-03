"""Tiny web UI (stdlib only). python -m neuroroute.web  -> http://localhost:8000"""
import json
from http.server import BaseHTTPRequestHandler, HTTPServer

from .demo import load

W, ROUTER = load()
EX = [f"What is the capital of {W.countries[2]}?", f"Where is {W.companies[3]} headquartered?",
      f"What currency is used in the country where {W.companies[3]} is headquartered?", "What is (120 + 45) * 7?"]
PAGE = """<!doctype html><meta charset=utf-8><title>NeuroRoute</title><meta name=viewport content="width=device-width,initial-scale=1">
<style>:root{color-scheme:light dark}body{font:15px system-ui;max-width:820px;margin:2rem auto;padding:0 1rem}
input[type=text]{width:100%;padding:8px;font-size:15px;box-sizing:border-box}button{padding:8px 14px;margin:6px 6px 6px 0}
.step{border:1px solid #8886;border-radius:8px;padding:8px 12px;margin:6px 0}.ok{border-color:#1D9E75}.esc{border-color:#D85A30}
code{background:#8883;padding:1px 5px;border-radius:4px}.ex a{cursor:pointer;display:block;font-size:13px}</style>
<h2>NeuroRoute: adaptive inference router</h2>
<input id=q type=text placeholder="Ask something...">
<label><input type=checkbox id=crit> critical (verify)</label> &nbsp; budget <input id=bud type=number style="width:80px" placeholder="none">
<button onclick=go()>Route</button><div class=ex>__EX__</div><div id=out></div>
<script>
async function go(){const b=document.getElementById('bud').value;
const r=await fetch('/route',{method:'POST',body:JSON.stringify({q:q.value,critical:crit.checked,budget:b?+b:null})});
const t=await r.json();let h=`<p><b>${t.answer}</b> &nbsp; by <code>${t.answered_by}</code> &middot; cost ${t.cost} &middot; ${t.ms} ms &middot; ${t.escalations} escalation(s) &middot; ${t.stop_reason}</p>`;
h+=`<p>Estimate: ${Object.entries(t.probs).map(([k,v])=>k+' '+Math.round(v*100)+'%').join(', ')}<br>Graph: ${t.plan.join(' &rarr; ')}</p>`;
for(const s of t.steps)h+=`<div class="step ${s.decision=='escalate'||s.decision=='disagree'?'esc':'ok'}"><code>${s.component}</code> answer=${s.answer} conf=${s.conf} cost=${s.cost} ${s.ms}ms &rarr; <b>${s.decision}</b></div>`;
out.innerHTML=h}
document.querySelectorAll('.ex a').forEach(a=>a.onclick=()=>{q.value=a.textContent;go()})
</script>""".replace("__EX__", "".join(f"<a>{e}</a>" for e in EX))


class H(BaseHTTPRequestHandler):
    def do_GET(self):
        self.send_response(200); self.send_header("Content-Type", "text/html"); self.end_headers()
        self.wfile.write(PAGE.encode())

    def do_POST(self):
        d = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        t = ROUTER.route(d["q"], d.get("critical", False), d.get("budget")).to_dict()
        self.send_response(200); self.send_header("Content-Type", "application/json"); self.end_headers()
        self.wfile.write(json.dumps(t, default=str).encode())

    def log_message(self, *a): pass


if __name__ == "__main__":
    print("http://localhost:8000"); HTTPServer(("", 8000), H).serve_forever()
