# Demo video script (about 3 minutes)

Record the terminal plus browser. Run `python -m neuroroute.benchmark` once beforehand so `results/` exists.

**0:00-0:20 Problem (talking, show the README diagram)**
"Most AI systems use one fixed pipeline: input, model, output. A simple question wastes a big model; a hard one needs retrieval, several hops and verification. NeuroRoute designs its own computation path for every request."

**0:20-0:50 Architecture (show docs/architecture.svg)**
Walk the flow: estimator, graph, execute, confidence check, escalate or stop, optional verification. Name the four components: TINY, CALC, RAG, DEEP.

**0:50-2:00 Live routing (run `python -m neuroroute.web`, or the demo CLI)**
1. `What is (120 + 45) * 7?` -> goes straight to CALC. Point at cost.
2. `What is the capital of <country from the page>?` -> TINY. If TINY is unsure, show the escalation to RAG.
3. `In which country is <company> headquartered?` -> RAG notices the answer type is wrong (city, not country), confidence drops, it escalates to DEEP, which plans two hops.
4. Tick "critical" on a question -> show the verification step agreeing.
5. Set a small budget -> show it stop with `budget-exhausted`.

**2:00-2:40 Measured improvement (open results/report.html)**
Read the real table: NeuroRoute 100% accuracy at 34% less compute and 39% lower latency than running everything, and about 15% cheaper than a static cascade. Say clearly: held-out test, includes paraphrase templates unseen in training.

**2:40-3:00 Honesty and next steps**
"The benchmark is synthetic with a known ground truth, and the readers are rule-based in this default mode. The same interface accepts real LLM tiers through Ollama. Everything is in the repo with a README."

Tip: do not state any number you have not just read off your own screen.
