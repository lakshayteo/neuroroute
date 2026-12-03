"""CLI demo. Usage: python -m neuroroute.demo "Where is X headquartered?" [--critical] [--budget N]
Run `python -m neuroroute.benchmark` first (it trains the estimator and saves results/model.json)."""
import json
import os
import sys

from .benchmark import build
from .estimator import Estimator
from .router import NeuroRouter


def load(model_path=None):
    llm = os.environ.get("NR_LLM") == "1"
    model_path = model_path or os.environ.get("NR_MODEL", "results_llm/model.json" if llm else "results/model.json")
    w, bank = build(repeats=1, llm=llm)
    bank.memo = False
    m = json.load(open(model_path))
    est = Estimator(); est.W = m["W"]
    return w, NeuroRouter(bank, est, m["tau"], expected_cost={"tiny": 12, "rag": 90, "deep": 130})


def show(t):
    print(f"\nQuery  : {t.query}")
    print("Complexity estimate:", ", ".join(f"{k} {v:.0%}" for k, v in t.probs.items()), f"-> start at {t.start.upper()}")
    print("Graph  :", " -> ".join(t.plan))
    for s in t.steps:
        print(f"  [{s['component']:<22}] answer={s['answer']!s:<14} conf={s['conf']:.2f} cost={s['cost']:<4} {s['ms']:.3f}ms -> {s['decision']}")
    print(f"Answer : {t.answer}   (by {t.answered_by}, cost {t.cost}, {t.ms:.3f} ms, escalations {t.escalations}, stop: {t.stop_reason})")


if __name__ == "__main__":
    a = sys.argv[1:]
    crit, budget = "--critical" in a, None
    if "--budget" in a:
        budget = int(a[a.index("--budget") + 1])
    qs = [x for i, x in enumerate(a) if not x.startswith("--") and (i == 0 or a[i - 1] != "--budget")]
    w, router = load()
    if not qs:  # tour of the system on real entities from the generated world
        c = w.companies[3]; p = w.people[5]; k = w.countries[2]
        qs = ["What is 482 * 17 + 9?", f"What is the capital of {k}?", f"Where is {c} headquartered?",
              f"What currency is used in the country where {c} is headquartered?", f"What does the company founded by {p} make?"]
    for q in qs:
        show(router.route(q, critical=crit, budget=budget))
