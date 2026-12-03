"""Benchmark: NeuroRoute vs fixed pipelines on a held-out query set. Run: python -m neuroroute.benchmark"""
import itertools
import json
import os
import statistics
import sys

from .components import Calculator, DeepReasoner, Reader, SinglePassRAG, TinyFAQ
from .estimator import Estimator
from .kb import World, generate
from .router import Bank, NeuroRouter

ORDER = ["calc", "tiny", "rag", "deep"]  # cheap -> expensive


def correct(ans, gold):
    if ans is None:
        return False
    if isinstance(gold, (int, float)):
        try:
            return abs(float(ans) - float(gold)) < 1e-4
        except (TypeError, ValueError):
            return False
    return str(ans).lower() == str(gold).lower()


def build(seed=7, repeats=3, llm=False):
    w = World(seed)
    reader = Reader(w)
    if llm:  # real LLM tiers (see llm.py); one repeat so latency/cost are not tripled
        from .llm import make_llm_tiers
        rag, deep = make_llm_tiers(reader)
        repeats = 1
    else:
        rag, deep = SinglePassRAG(reader), DeepReasoner(reader)
    bank = Bank(TinyFAQ(w.faq), Calculator(), rag, deep, memo=True, repeats=repeats)
    return w, bank


def oracle_label(bank, q):
    for c in ORDER:
        if correct(bank.run(c, q["text"]).answer, q["gold"]):
            return c
    return "deep"


# ---------------------------------------------------------------- policies
def pol_fixed(comp):
    def f(bank, q):
        r = bank.run(comp, q["text"])
        return r.answer, r.cost, r.ms, comp, 0
    return f


def pol_fullstack(bank, q):  # run everything, keep the most confident answer
    rs = [(c, bank.run(c, q["text"])) for c in ORDER]
    c, best = max(((c, r) for c, r in rs if r.answer is not None), key=lambda x: x[1].conf, default=(None, None))
    return (best.answer if best else None), sum(r.cost for _, r in rs), sum(r.ms for _, r in rs), c, 0


def pol_cascade(tau):
    def f(bank, q):  # fixed escalation ladder, no estimator: calc -> tiny -> rag -> deep
        cost = ms = 0
        best = None
        for c in ORDER:
            r = bank.run(c, q["text"])
            cost += r.cost; ms += r.ms
            if r.answer is not None and (best is None or r.conf > best[1]):
                best = (r.answer, r.conf, c)
            if r.answer is not None and r.conf >= tau[c]:
                return r.answer, cost, ms, c, 0
        return (best[0] if best else None), cost, ms, (best[2] if best else None), 0
    return f


def pol_neuro(router):
    def f(bank, q):
        t = router.route(q["text"], critical=q["critical"])
        return t.answer, t.cost, t.ms, t.answered_by, t.escalations
    return f


def evaluate(policy, bank, qs):
    rows = []
    for q in qs:
        a, cost, ms, by, esc = policy(bank, q)
        rows.append(dict(ok=correct(a, q["gold"]), cost=cost, ms=ms, by=by, esc=esc, kind=q["kind"], crit=q["critical"]))
    n = len(rows)
    ms = sorted(r["ms"] for r in rows)
    return dict(n=n, acc=sum(r["ok"] for r in rows) / n, cost=statistics.mean(r["cost"] for r in rows),
                ms=statistics.mean(ms), p95_ms=ms[int(0.95 * (n - 1))],
                esc_rate=sum(r["esc"] > 0 for r in rows) / n,
                crit_acc=(lambda c: sum(r["ok"] for r in c) / max(1, len(c)))([r for r in rows if r["crit"]]),
                by_tier={t: sum(r["by"] == t for r in rows) for t in ORDER},
                by_kind={k: sum(r["ok"] for r in rows if r["kind"] == k) / max(1, sum(r["kind"] == k for r in rows))
                         for k in ("faq", "single", "multi", "calc")}), rows


def main(out_dir="results", llm=False, n=30):
    w, bank = build(llm=llm)
    qs = generate(w, n, seed=1)
    seen = [q for q in qs if q["seen"]]
    unseen = [q for q in qs if not q["seen"]]
    n = len(seen)
    train, val, seen_test = seen[: int(.55 * n)], seen[int(.55 * n): int(.75 * n)], seen[int(.75 * n):]
    test = seen_test + unseen  # test includes paraphrase templates never seen in training

    print(f"world: {len(w.passages)} passages, {len(w.faq)} FAQ entries | "
          f"train {len(train)}, val {len(val)}, test {len(test)} ({len(unseen)} from unseen paraphrase templates)")

    # 1. train estimator on oracle labels
    labels = [oracle_label(bank, q) for q in train]
    est = Estimator().fit([q["text"] for q in train], labels)
    test_labels = [oracle_label(bank, q) for q in test]
    acc_est = sum(max(est.predict(q["text"]).items(), key=lambda kv: kv[1])[0] == l for q, l in zip(test, test_labels)) / len(test)
    acc_unseen = (lambda p: sum(p) / len(p))([max(est.predict(q["text"]).items(), key=lambda kv: kv[1])[0] == l
                                               for q, l in zip(test, test_labels) if not q["seen"]])
    print(f"estimator top-1 vs oracle: {acc_est:.1%} on test ({acc_unseen:.1%} on unseen-paraphrase subset)")

    # 2. tune confidence thresholds on validation: cheapest config within 0.5pt of full-stack accuracy
    target = evaluate(pol_fullstack, bank, val)[0]["acc"] - 0.005
    best = None
    for tt, tr in itertools.product([.4, .5, .6, .7, .8, .9, .95], [.3, .6, .9]):
        tau = {"tiny": tt, "rag": tr, "deep": .5, "calc": .5}
        m, _ = evaluate(pol_neuro(NeuroRouter(bank, est, tau)), bank, val)
        if m["acc"] >= target and (best is None or m["cost"] < best[0]):
            best = (m["cost"], tau)
    tau = best[1] if best else {"tiny": .95, "rag": .9, "deep": .5, "calc": .5}
    print("tuned thresholds:", tau)

    # 3. final test
    pols = {
        "Fixed: TINY only": pol_fixed("tiny"),
        "Fixed: RAG only": pol_fixed("rag"),
        "Fixed: DEEP only": pol_fixed("deep"),
        "Fixed: FULL STACK (run all)": pol_fullstack,
        "Static cascade (no estimator)": pol_cascade(tau),
        "NeuroRoute (adaptive)": pol_neuro(NeuroRouter(bank, est, tau)),
    }
    res = {k: evaluate(p, bank, test)[0] for k, p in pols.items()}
    print(f"\n{'policy':32s} {'acc':>6s} {'crit.acc':>8s} {'cost':>9s} {'ms':>7s} {'p95ms':>7s} {'esc%':>5s}")
    for k, m in res.items():
        print(f"{k:32s} {m['acc']:6.1%} {m['crit_acc']:8.1%} {m['cost']:9.1f} {m['ms']:7.3f} {m['p95_ms']:7.3f} {m['esc_rate']:5.0%}")
    nr, fs = res["NeuroRoute (adaptive)"], res["Fixed: FULL STACK (run all)"]
    nr2, dp = nr, res["Fixed: DEEP only"]
    print(f"\nvs full stack: {1 - nr['cost'] / fs['cost']:.0%} less compute, {1 - nr['ms'] / fs['ms']:.0%} lower latency, "
          f"accuracy {nr['acc']:.1%} vs {fs['acc']:.1%}")
    print(f"NeuroRoute final-tier usage: {nr['by_tier']} | accuracy by kind: { {k: round(v, 3) for k, v in nr['by_kind'].items()} }")

    os.makedirs(out_dir, exist_ok=True)
    json.dump(dict(thresholds=tau, estimator_acc=acc_est, estimator_acc_unseen=acc_unseen, results=res,
                   sizes=dict(train=len(train), val=len(val), test=len(test), unseen=len(unseen))),
              open(os.path.join(out_dir, "results.json"), "w"), indent=2, default=str)
    from .report import write_report
    write_report(res, tau, acc_est, acc_unseen, os.path.join(out_dir, "report.html"))
    # persist trained estimator + thresholds for the demo
    json.dump(dict(W=est.W, tau=tau), open(os.path.join(out_dir, "model.json"), "w"))
    return res


if __name__ == "__main__":
    a = sys.argv[1:]
    n = int(a[a.index("--n") + 1]) if "--n" in a else 30
    llm = "--llm" in a
    main("results_llm" if llm else "results", llm=llm, n=n)
