"""Optional real-LLM tiers (Ollama-compatible /api/chat). Drop-in replacements for RAG and DEEP.

  NR_LLM_URL      default http://localhost:11434
  NR_SMALL_MODEL  default llama3.2:1b   (used by the RAG tier: retrieval + small LLM reads)
  NR_LARGE_MODEL  default llama3.1:8b   (used by the DEEP tier: iterative search/answer loop)

cost = index postings + LLM tokens (prompt + generated), taken from the server's own counters.
Confidence = grounding check (answer text appears in retrieved context) AND answer-type check
(answer's entity type matches what the question asks for). Ungrounded or wrong-type -> low confidence.
"""
import json
import os
import re
import urllib.request

from .components import Result, target_type, timed, _kind


class LLMClient:
    def __init__(self, model, base=None, timeout=120):
        self.model, self.timeout = model, timeout
        self.base = (base or os.environ.get("NR_LLM_URL", "http://localhost:11434")).rstrip("/")

    def chat(self, system, user, max_tokens=48):
        body = {"model": self.model, "stream": False, "options": {"temperature": 0, "num_predict": max_tokens},
                "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}]}
        req = urllib.request.Request(self.base + "/api/chat", data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        d = json.load(urllib.request.urlopen(req, timeout=self.timeout))
        return d["message"]["content"].strip(), d.get("prompt_eval_count", 0) + d.get("eval_count", 0)


def _clean(a):
    return re.sub(r"^(answer:\s*)", "", a.strip(), flags=re.I).strip().strip('."\'` ')


def _conf(world, query, ans, context):
    grounded = ans.lower() in context.lower()
    tt = target_type(query)
    typed_ok = tt is None or _kind(tt) == world.etype.get(ans, _kind(tt))
    return 0.9 if grounded and typed_ok else 0.25


class LLMRAG:
    name = "rag"
    SYS = ("Answer the question using ONLY the context. Reply with just the answer as a short phrase. "
           "If the context does not contain the answer, reply exactly UNKNOWN.")

    def __init__(self, reader, client):
        self.r, self.llm = reader, client

    @timed
    def run(self, query, k=4):
        hits, cost = self.r.bm25.search(query, k)
        ctx = "\n".join(t for t, _ in hits)
        out, tok = self.llm.chat(self.SYS, f"Context:\n{ctx}\n\nQuestion: {query}")
        ans = _clean(out)
        cost += tok
        if not ans or ans.upper().startswith("UNKNOWN"):
            return Result(None, 0.0, cost, info={"model": self.llm.model})
        return Result(ans, _conf(self.r.w, query, ans, ctx), cost, info={"model": self.llm.model})


class LLMDeep:
    name = "deep"
    SYS = ("You answer questions by searching a document store. You will see the question and the passages found so far. "
           "Reply with exactly one line: either 'ANSWER: <short answer>' if the passages are enough, "
           "or 'SEARCH: <short search query for the next missing fact>'.")

    def __init__(self, reader, client, max_rounds=4):
        self.r, self.llm, self.max_rounds = reader, client, max_rounds

    @timed
    def run(self, query, k=6):
        seen, ctx, cost, search, trail = set(), [], 0, query, []
        for _ in range(self.max_rounds):
            hits, c = self.r.bm25.search(search, 3 if ctx else k)
            cost += c
            for t, _s in hits:
                if t not in seen:
                    seen.add(t); ctx.append(t)
            out, tok = self.llm.chat(self.SYS, "Passages:\n" + "\n".join(ctx) + f"\n\nQuestion: {query}")
            cost += tok
            trail.append(out.splitlines()[0] if out else "")
            m = re.search(r"ANSWER:\s*(.+)", out, re.I)
            if m:
                ans = _clean(m.group(1))
                return Result(ans, _conf(self.r.w, query, ans, "\n".join(ctx)), cost,
                              info={"model": self.llm.model, "trail": trail})
            s = re.search(r"SEARCH:\s*(.+)", out, re.I)
            if not s:
                break
            search = s.group(1).strip()
        return Result(None, 0.0, cost, info={"model": self.llm.model, "trail": trail})


def make_llm_tiers(reader):
    small = LLMClient(os.environ.get("NR_SMALL_MODEL", "llama3.2:1b"))
    large = LLMClient(os.environ.get("NR_LARGE_MODEL", "llama3.1:8b"))
    return LLMRAG(reader, small), LLMDeep(reader, large)
