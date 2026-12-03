"""The computational components NeuroRoute can wire together.

Every component returns a Result(answer, conf, cost, ms, info).
  cost = measured work units (index postings touched / AST nodes evaluated),
         not an invented constant. ms = real wall-clock latency.

TINY  : TF-IDF FAQ matcher                 (cheapest, answers only cached questions)
CALC  : safe arithmetic tool               (exact, only for arithmetic)
RAG   : BM25 retrieval + single-pass reader (one retrieval, no decomposition)
DEEP  : planner + iterative multi-hop retrieval (one retrieval per hop)
VERIFY: independent second opinion for critical requests

The readers here are rule-based stand-ins for neural readers/LLMs; each
component sits behind the same interface so an LLM can replace one.
"""
import ast
import math
import operator
import re
import time
from collections import Counter, defaultdict, deque
from dataclasses import dataclass, field
from fractions import Fraction

from .kb import entity_regex

STOP = set("a an the of in is are was what which who where does do did to by for with that has its it "
           "name how much".split())


def toks(s):
    return [t for t in re.findall(r"[a-z0-9']+", s.lower()) if t not in STOP]


@dataclass
class Result:
    answer: object
    conf: float
    cost: int
    ms: float = 0.0
    info: dict = field(default_factory=dict)


def timed(fn):
    def wrap(*a, **k):
        t = time.perf_counter()
        r = fn(*a, **k)
        r.ms = (time.perf_counter() - t) * 1000
        return r
    return wrap


# ------------------------------------------------------------------ TINY
class TinyFAQ:
    name = "tiny"

    def __init__(self, faq):
        self.faq = faq
        self.docs = [Counter(toks(q)) for q, _ in faq]
        df = Counter(t for d in self.docs for t in d)
        n = len(self.docs)
        self.idf = {t: math.log((n + 1) / (c + 0.5)) + 1 for t, c in df.items()}
        self.oov = max(self.idf.values()) + 0.5
        self.index = defaultdict(list)
        for i, d in enumerate(self.docs):
            for t in d:
                self.index[t].append(i)
        self.norms = [math.sqrt(sum((self.idf[t]) ** 2 for t in d)) for d in self.docs]

    @timed
    def run(self, query):
        q = set(toks(query))
        qn = math.sqrt(sum(self.idf.get(t, self.oov) ** 2 for t in q)) or 1.0
        scores, cost = defaultdict(float), 0
        for t in q & self.idf.keys():
            for i in self.index[t]:
                scores[i] += self.idf[t] ** 2
                cost += 1
        if not scores:
            return Result(None, 0.0, cost + 1)
        i, s = max(scores.items(), key=lambda kv: kv[1] / (self.norms[kv[0]] * qn))
        return Result(self.faq[i][1], s / (self.norms[i] * qn), cost + 1, info={"matched": self.faq[i][0]})


# ------------------------------------------------------------------ CALC
_OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
        ast.Div: operator.truediv, ast.Pow: operator.pow, ast.USub: operator.neg}


def _ev(node, cnt, num):
    cnt[0] += 1
    if isinstance(node, ast.Expression):
        return _ev(node.body, cnt, num)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return num(node.value)
    if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
        return _OPS[type(node.op)](_ev(node.left, cnt, num), _ev(node.right, cnt, num))
    if isinstance(node, ast.UnaryOp) and type(node.op) in _OPS:
        return _OPS[type(node.op)](_ev(node.operand, cnt, num))
    raise ValueError("unsupported expression")


def _extract_expr(q):
    m = re.search(r"(\d+(?:\.\d+)?)\s*%\s*of\s*(\d+(?:\.\d+)?)", q)
    if m:
        return f"({m.group(1)} / 100) * {m.group(2)}"
    q = re.sub(r"[?]|\.$", "", q.strip()).replace("x", "*").replace("×", "*")
    m = re.search(r"[\d(][\d\s+\-*/().]*", q)
    return m.group(0).strip() if m else None


class Calculator:
    name = "calc"

    @timed
    def run(self, query):
        expr = _extract_expr(query)
        if not expr or not re.search(r"\d", expr) or not re.search(r"[-+*/%]", expr):
            return Result(None, 0.0, 1)
        try:
            cnt = [0]
            v = _ev(ast.parse(expr, mode="eval"), cnt, float)
            v = round(v, 6)
            return Result(int(v) if v == int(v) else v, 1.0, cnt[0], info={"expr": expr})
        except Exception:
            return Result(None, 0.0, 1)

    def second_opinion(self, query):  # independent implementation: exact Fractions
        expr = _extract_expr(query)
        try:
            cnt = [0]
            return float(_ev(ast.parse(expr, mode="eval"), cnt, lambda x: Fraction(str(x)))), cnt[0]
        except Exception:
            return None, 1


# ------------------------------------------------------------------ RETRIEVAL
class BM25:
    def __init__(self, passages, k1=1.4, b=0.75):
        self.p, self.k1, self.b = passages, k1, b
        self.tf = [Counter(toks(x)) for x in passages]
        self.len = [sum(c.values()) for c in self.tf]
        self.avg = sum(self.len) / len(self.len)
        self.index = defaultdict(list)
        for i, c in enumerate(self.tf):
            for t in c:
                self.index[t].append(i)
        n = len(passages)
        self.idf = {t: math.log(1 + (n - len(v) + .5) / (len(v) + .5)) for t, v in self.index.items()}

    def search(self, query, k=3):
        sc, cost = defaultdict(float), 0
        for t in set(toks(query)):
            for i in self.index.get(t, ()):
                f = self.tf[i][t]
                sc[i] += self.idf[t] * f * (self.k1 + 1) / (f + self.k1 * (1 - self.b + self.b * self.len[i] / self.avg))
                cost += 1
        top = sorted(sc.items(), key=lambda kv: -kv[1])[:k]
        return [(self.p[i], s) for i, s in top], cost + 1


# schema graph: relation -> (start type, end type, regex, group of entity, group of answer)
REL = {
    "founded": ("person", "company", re.compile(r"^(?P<a>.+?) founded (?P<b>.+?) in \d{4}\.$"), "a", "b"),
    "founder": ("company", "person", re.compile(r"^(?P<a>.+?) founded (?P<b>.+?) in \d{4}\.$"), "b", "a"),
    "hq": ("company", "city", re.compile(r"^(?P<a>.+?) is headquartered in (?P<b>.+?)\.$"), "a", "b"),
    "makes": ("company", "product", re.compile(r"^(?P<a>.+?) manufactures (?P<b>.+?)\.$"), "a", "b"),
    "in": ("city", "country", re.compile(r"^(?P<a>.+?) is a city in (?P<b>.+?)\.$"), "a", "b"),
    "capital": ("country", "capital", re.compile(r"^The capital of (?P<a>.+?) is (?P<b>.+?)\.$"), "a", "b"),
    "currency": ("country", "currency", re.compile(r"^(?P<a>.+?) uses the (?P<b>.+?) as its currency\.$"), "a", "b"),
}
CUE = {"founded": "founded", "founder": "founded", "hq": "headquartered", "makes": "manufactures",
       "in": "city", "capital": "capital", "currency": "currency"}


def target_type(q):
    q = q.lower()
    if re.search(r"\bcapital\b", q): return "capital"
    if re.search(r"\bcurrenc", q): return "currency"
    if re.search(r"\b(make|makes|made|produce|produces|manufactur\w*)\b", q): return "product"
    if re.search(r"\bwho\b|\bfounder\b", q): return "person"
    if re.search(r"\bcountry\b", q): return "country"
    if re.search(r"\bcity\b|\bwhere\b|headquarter|based", q): return "city"
    return None


def _kind(t):  # 'capital' is a city for type-checking answers
    return "city" if t == "capital" else t


class Reader:
    """Shared retrieval + regex-reader machinery used by RAG and DEEP."""

    def __init__(self, world):
        self.w = world
        self.bm25 = BM25(world.passages)
        self.ents = entity_regex(world)

    def hop(self, rel, entity, k=3, extra=""):
        _, _, rx, ea, ab = REL[rel]
        hits, cost = self.bm25.search(f"{entity} {CUE[rel]} {extra}", k)
        for text, _s in hits:
            for sent in re.split(r"(?<=\.)\s+", text):
                m = rx.match(sent)
                if m and m.group(ea) == entity:
                    return m.group(ab), cost
        return None, cost

    def entities(self, q):
        return self.ents.findall(q)


class SinglePassRAG:
    name = "rag"

    def __init__(self, reader):
        self.r = reader

    @timed
    def run(self, query, k=3):
        ents = self.r.entities(query)
        tt = target_type(query)
        if not ents or not tt:
            return Result(None, 0.0, 1)
        e = ents[0]
        st = self.r.w.etype[e]
        direct = [r for r, (s, t, *_ ) in REL.items() if s == st and t == tt]
        rel, typed = (direct[0], True) if direct else (None, False)
        if rel is None:  # no single edge answers it: fall back to a lexical guess
            outs = [r for r, (s, *_ ) in REL.items() if s == st]
            rel = next((r for r in outs if CUE[r] in query.lower() or CUE[r][:6] in query.lower()), outs[0] if outs else None)
        if rel is None:
            return Result(None, 0.0, 1)
        ans, cost = self.r.hop(rel, e, k)
        if ans is None:
            return Result(None, 0.0, cost)
        mismatch = _kind(REL[rel][1]) != _kind(tt)
        return Result(ans, 0.25 if mismatch else 0.92, cost,
                      info={"relation": rel, "type_mismatch": mismatch})


class DeepReasoner:
    name = "deep"

    def __init__(self, reader):
        self.r = reader
        self.g = defaultdict(list)  # type graph for planning
        for rel, (s, t, *_ ) in REL.items():
            self.g[s].append((rel, t))

    def plan(self, query):
        ents = self.r.entities(query)
        tt = target_type(query)
        if not ents or not tt:
            return None, None
        start = ents[0]
        q, seen = deque([(self.r.w.etype[start], [])]), {self.r.w.etype[start]}
        while q:
            t, path = q.popleft()
            if t == tt:
                return start, path
            for rel, nt in self.g[t]:
                if nt not in seen:
                    seen.add(nt)
                    q.append((nt, path + [rel]))
        return None, None

    @timed
    def run(self, query, k=3):
        start, path = self.plan(query)
        if not path:
            return Result(None, 0.0, 1, info={"plan": None})
        cur, cost, conf, trail = start, 0, 1.0, []
        for rel in path:
            nxt, c = self.r.hop(rel, cur, k)
            cost += c
            trail.append((rel, cur, nxt))
            if nxt is None:
                return Result(None, 0.0, cost, info={"plan": path, "trail": trail})
            cur, conf = nxt, conf * 0.96
        return Result(cur, conf, cost, info={"plan": path, "trail": trail})
