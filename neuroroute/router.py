"""NeuroRoute: estimate -> generate computation graph -> execute -> confidence check -> escalate/stop."""
import time
from dataclasses import dataclass

LADDER = ["tiny", "rag", "deep"]


class Bank:
    """Runs components; optionally memoizes (used by the benchmark so tuning is fast)."""

    def __init__(self, tiny, calc, rag, deep, memo=False, repeats=1):
        self.c = dict(tiny=tiny, calc=calc, rag=rag, deep=deep)
        self.memo, self.cache, self.repeats = memo, {}, repeats

    def run(self, name, query, **kw):
        key = (name, query, tuple(sorted(kw.items())))
        if self.memo and key in self.cache:
            return self.cache[key]
        best = None
        for _ in range(self.repeats):
            r = self.c[name].run(query, **kw)
            if best is None or r.ms < best.ms:
                best = r
        if self.memo:
            self.cache[key] = best
        return best


@dataclass
class Trace:
    query: str
    probs: dict
    start: str
    plan: list
    steps: list
    answer: object
    answered_by: str
    cost: int
    ms: float
    escalations: int
    verified: object
    stop_reason: str

    def to_dict(self):
        return self.__dict__


class NeuroRouter:
    def __init__(self, bank, estimator, tau=None, expected_cost=None):
        self.bank, self.est = bank, estimator
        self.tau = tau or {"tiny": 0.8, "rag": 0.6, "deep": 0.5, "calc": 0.5}
        self.expected_cost = expected_cost or {}

    # --- 1. complexity estimate  2. graph generation
    def plan(self, query, critical):
        probs = self.est.predict(query)
        start = max(probs, key=probs.get)
        path = ["calc"] + LADDER[1:] if start == "calc" else LADDER[LADDER.index(start):]
        graph = ["estimate"] + path + (["verify"] if critical else [])
        return probs, start, path, graph

    def route(self, query, critical=False, budget=None):
        probs, start, path, graph = self.plan(query, critical)
        steps, spent, best, esc, stop = [], 0, None, 0, "ladder-exhausted"
        for i, comp in enumerate(path):
            if budget is not None and i > 0 and spent + self.expected_cost.get(comp, 0) > budget:
                stop = "budget-exhausted"
                break
            r = self.bank.run(comp, query)
            spent += r.cost
            ok = r.answer is not None and r.conf >= self.tau[comp]
            steps.append(dict(component=comp, answer=r.answer, conf=round(r.conf, 3), cost=r.cost,
                              ms=round(r.ms, 3), decision="accept" if ok else "escalate", info=r.info))
            if r.answer is not None and (best is None or r.conf > best[1]):
                best = (r.answer, r.conf, comp)
            if ok:
                best, stop = (r.answer, r.conf, comp), "confident"
                break
            esc += 1
        n_tier = len(steps)
        verified = None
        if critical and best:
            best, verified, extra = self._verify(query, best, steps)
            spent += extra
            graph_note = "verified" if verified else "verification-disagreed"
            stop = f"{stop}+{graph_note}"
        total_ms = sum(s["ms"] for s in steps)
        return Trace(query, {k: round(v, 3) for k, v in probs.items()}, start, graph, steps,
                     best[0] if best else None, best[2] if best else None, spent,
                     round(total_ms, 3), max(0, n_tier - 1), verified, stop)

    # --- independent second opinion for critical requests
    def _verify(self, query, best, steps):
        ans, conf, comp = best
        if comp == "calc":
            v, cost = self.bank.c["calc"].second_opinion(query)
            agree = v is not None and abs(float(ans) - v) < 1e-4
            steps.append(dict(component="verify:exact-fractions", answer=v, conf=1.0 if agree else 0.0,
                              cost=cost, ms=0.0, decision="agree" if agree else "disagree", info={}))
            return best, agree, cost
        r = self.bank.run("deep", query, k=5) if comp == "deep" else self.bank.run("deep", query)
        agree = r.answer is not None and str(r.answer) == str(ans)
        steps.append(dict(component="verify:deep" + ("(k=5)" if comp == "deep" else ""), answer=r.answer,
                          conf=round(r.conf, 3), cost=r.cost, ms=round(r.ms, 3),
                          decision="agree" if agree else "disagree", info=r.info))
        if not agree and r.answer is not None and r.conf >= conf:
            return (r.answer, r.conf, "deep"), False, r.cost
        return best, agree, r.cost
