"""Complexity estimator: a small softmax-regression model trained from scratch (pure Python).

Input : surface features of the request text (no component is run).
Output: probability that the cheapest sufficient route is TINY / CALC / RAG / DEEP.
Labels come from an *oracle*: the cheapest component that actually answers the
training query correctly. The estimator therefore learns routing from outcomes.
"""
import math
import re

TIERS = ["tiny", "calc", "rag", "deep"]
CUES = [r"\bcapital\b", r"\bcurrenc", r"headquarter|\bbased\b|\bhome\b", r"found|started", r"\b(make|made|produce|manufactur)",
        r"\bcountry\b", r"\bcity\b", r"\bwho\b", r"\bwhere\b", r"\b(company|firm)\b", r"\bthe country\b",
        r"(founded|started) by|that .* founded", r"\bwhich\b", r"\bin which\b|\bis in\?|located"]


def features(q):
    t = q.lower()
    words = re.findall(r"[A-Za-z0-9']+", q)
    digits = sum(c.isdigit() for c in q) / max(1, len(q))
    caps = sum(1 for w in words[1:] if w[0].isupper())
    f = [1.0, digits * 5, float(bool(re.search(r"\d\s*[-+*/%]\s*\d|\d\s*%\s*of", t))), float(")" in q),
         len(words) / 15, caps / 4]
    f += [float(bool(re.search(c, t))) for c in CUES]
    f.append(float(sum(bool(re.search(c, t)) for c in CUES[:11]) >= 3))  # many relation cues -> multi-hop
    return f


class Estimator:
    def __init__(self):
        self.W = None

    def fit(self, queries, labels, epochs=400, lr=0.4, l2=1e-3):
        X = [features(q) for q in queries]
        y = [TIERS.index(l) for l in labels]
        d, k = len(X[0]), len(TIERS)
        self.W = [[0.0] * d for _ in range(k)]
        for _ in range(epochs):
            G = [[0.0] * d for _ in range(k)]
            for x, yi in zip(X, y):
                p = self._softmax(x)
                for c in range(k):
                    e = p[c] - (1.0 if c == yi else 0.0)
                    for j in range(d):
                        G[c][j] += e * x[j]
            for c in range(k):
                for j in range(d):
                    self.W[c][j] -= lr * (G[c][j] / len(X) + l2 * self.W[c][j])
        return self

    def _softmax(self, x):
        z = [sum(w * v for w, v in zip(row, x)) for row in self.W]
        m = max(z)
        e = [math.exp(v - m) for v in z]
        s = sum(e)
        return [v / s for v in e]

    def predict(self, q):
        p = self._softmax(features(q))
        return dict(zip(TIERS, p))
