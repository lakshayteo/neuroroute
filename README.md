# NeuroRoute: Self-Optimizing AI Inference Architecture (SNH-AI-02)

Instead of `Input -> Model -> Output`, NeuroRoute builds a computation path **per request**:

```
Input -> Complexity Estimator -> Graph Generation -> Execute -> Confidence Check -> Escalate / Stop
                                                                     \-> Verify (critical requests)
```

## Quick start (Python 3.9+, standard library only)
```bash
python -m neuroroute.benchmark          # trains estimator, tunes thresholds, prints table, writes results/report.html
python -m neuroroute.demo               # traced tour; or: python -m neuroroute.demo "Where is X headquartered?" --critical --budget 200
python -m neuroroute.web                # UI at http://localhost:8000
python -m unittest discover tests       # sanity tests
```

## Components (5 computational components + learned router)
| Component | What it is | Used for |
|---|---|---|
| TINY | TF-IDF FAQ matcher | cached / repeated questions |
| CALC | safe AST arithmetic tool (+ exact-Fraction verifier) | arithmetic |
| RAG | BM25 retrieval + single-pass reader | single-fact lookups |
| DEEP | planner (type-graph shortest path) + iterative multi-hop retrieval | multi-hop questions |
| Estimator | softmax regression trained from scratch on oracle routing labels | picks the starting route |

Confidence per component (TF-IDF similarity, answer-type check, per-hop product), thresholds tuned on a validation split.
**Escalation**: low confidence -> next tier. **Termination**: confident, budget exhausted, or ladder exhausted.
**Critical requests** get an independent second opinion; disagreement overrides the answer.
**Cost/latency tracking**: cost = measured work units (index postings touched, AST nodes); latency = real wall-clock.

## Results (held-out test, 450 queries, 360 from paraphrase templates unseen in training)
| Policy | Accuracy | Mean cost | Mean ms |
|---|---|---|---|
| Fixed: TINY only | 18.4% | 11.9 | 0.007 |
| Fixed: RAG only | 51.3% | 92.4 | 0.058 |
| Fixed: DEEP only | 83.1% | 131.1 | 0.075 |
| Fixed: FULL STACK (run all) | 100% | 237.2 | 0.144 |
| Static cascade (no estimator) | 100% | 183.3 | 0.105 |
| **NeuroRoute** | **100%** | **155.4** | **0.087** |

34% less compute and 39% lower latency than the full stack at equal accuracy; 15% less compute than a static cascade (the estimator's contribution). 19% of requests escalated. Estimator agrees with the oracle route 91.6% of the time.

## Optional: real LLM tiers (Ollama)
```bash
ollama pull llama3.2:1b && ollama pull llama3.1:8b          # or set NR_SMALL_MODEL / NR_LARGE_MODEL
python -m neuroroute.benchmark --llm --n 10                 # smaller run first; writes results_llm/
NR_LLM=1 python -m neuroroute.demo "Where is X headquartered?"
```
`llm.py` swaps RAG for retrieval + a small LLM and DEEP for a larger LLM running a search/answer loop. Confidence uses a grounding check plus an answer-type check. **Status:** run against real models (llama3.2:1b and llama3.1:8b via Ollama); results are in docs/SUBMISSION.md and results_llm/report.html.

## Docs
`docs/architecture.svg`, `docs/DEMO_SCRIPT.md`, `docs/SUBMISSION.md`

## Disclosure and limitations (please read before submitting)
- **Synthetic benchmark.** The knowledge base is a seeded fictional world (`kb.py`), so ground truth is exact and no component can rely on pre-trained knowledge. Results do not claim real-world performance.
- **Default mode has no LLMs.** Readers are rule-based stand-ins; each component sits behind a common `run(query) -> Result(answer, conf, cost, ms)` interface so an LLM can replace TINY/RAG/DEEP.
- Latencies are sub-millisecond because components are lightweight; they are measured, not simulated. Cost units are work counts, not dollars.
- Third-party: Python standard library only. No external datasets or APIs. AI assistance (Claude) was used in development.
