"""Synthetic 'world' knowledge base + query generator.

Everything is generated from a seed, so ground truth is known exactly and
benchmark results are reproducible. Entity names are fictional so no component
can answer from pre-trained knowledge: it must use its own retrieval/tools.
"""
import random
import re

SYL = ["ka", "vel", "tor", "mi", "ra", "zon", "lu", "dar", "ne", "po", "sy", "kor",
       "bra", "fi", "gal", "hu", "jen", "wex", "yo", "tam", "qui", "sar", "bel", "dun"]
SUFFIX = ["Systems", "Labs", "Works", "Dynamics", "Industries", "Robotics"]
PRODUCTS = ["turbines", "sensors", "drones", "batteries", "valves", "lenses", "pumps",
            "chips", "engines", "cables", "robots", "antennas", "filters", "magnets"]


def _name(rng, used, lo=2, hi=3):
    while True:
        n = "".join(rng.choice(SYL) for _ in range(rng.randint(lo, hi))).capitalize()
        if n not in used and len(n) >= 4:
            used.add(n)
            return n


class World:
    def __init__(self, seed=7, n_countries=14, n_cities=56, n_people=80):
        rng = random.Random(seed)
        used = set()
        self.countries = [_name(rng, used) + "ia" for _ in range(n_countries)]
        used.update(self.countries)
        self.currency = {c: _name(rng, used) + "ar" for c in self.countries}
        self.cities, self.city_country = [], {}
        for i in range(n_cities):
            c = _name(rng, used)
            self.cities.append(c)
            self.city_country[c] = self.countries[i % n_countries]
        self.capital = {}
        for c in self.countries:
            self.capital[c] = next(x for x in self.cities if self.city_country[x] == c)
        self.people, self.companies = [], []
        self.founded, self.hq, self.makes = {}, {}, {}
        for _ in range(n_people):
            p = _name(rng, used) + " " + _name(rng, used)
            c = _name(rng, used) + " " + rng.choice(SUFFIX)
            self.people.append(p)
            self.companies.append(c)
            self.founded[p] = c
            self.hq[c] = rng.choice(self.cities)
            self.makes[c] = rng.choice(PRODUCTS)
        self.founder = {c: p for p, c in self.founded.items()}
        self.year = {c: rng.randint(1950, 2020) for c in self.companies}
        self.rng = rng
        # entity -> type (the gazetteer)
        self.etype = {}
        for x in self.countries: self.etype[x] = "country"
        for x in self.cities: self.etype[x] = "city"
        for x in self.people: self.etype[x] = "person"
        for x in self.companies: self.etype[x] = "company"
        for x in self.currency.values(): self.etype[x] = "currency"
        for x in PRODUCTS: self.etype[x] = "product"
        for x in self.capital.values(): self.etype[x] = "city"
        self.passages = self._passages(rng)
        self.faq = self._faq(rng)

    def _passages(self, rng):
        out = []
        for p, c in self.founded.items():
            out.append(f"{p} founded {c} in {self.year[c]}.")
            out.append(f"{c} is headquartered in {self.hq[c]}.")
            out.append(f"{c} manufactures {self.makes[c]}.")
            out.append(f"{p} studied engineering in {rng.choice(self.cities)}.")  # distractor
        for city, country in self.city_country.items():
            out.append(f"{city} is a city in {country}.")
        for country in self.countries:
            out.append(f"The capital of {country} is {self.capital[country]}.")
            out.append(f"{country} uses the {self.currency[country]} as its currency.")
        for _ in range(120):  # fluff distractors that mention entities without facts
            a, b = rng.sample(self.companies, 2)
            out.append(f"Analysts often compare {a} with {b} in the market for {rng.choice(PRODUCTS)}.")
        rng.shuffle(out)
        return out

    def _faq(self, rng):
        faq = []
        for c in self.countries:
            if rng.random() < 0.65:
                faq.append((f"What is the capital of {c}?", self.capital[c]))
            if rng.random() < 0.65:
                faq.append((f"What currency does {c} use?", self.currency[c]))
        for city in self.cities:
            if rng.random() < 0.5:
                faq.append((f"Which country is {city} in?", self.city_country[city]))
        return faq


def entity_regex(world):
    names = sorted(world.etype, key=len, reverse=True)
    return re.compile(r"\b(" + "|".join(re.escape(n) for n in names) + r")\b")


# ----------------------------------------------------------------- queries
def _expr(rng):
    k = rng.choice(["ab+c", "(a+b)*c", "a-b*c", "a*b"])
    a, b, c = rng.randint(12, 480), rng.randint(2, 60), rng.randint(3, 99)
    s = {"ab+c": f"{a} * {b} + {c}", "(a+b)*c": f"({a} + {b}) * {c}",
         "a-b*c": f"{a} - {b} * {c}", "a*b": f"{a} * {b}"}[k]
    return s, eval(s)  # gold from Python's own evaluator (tool uses an AST evaluator)


# (kind, template, seen_in_training)
TEMPLATES = [
    ("faq", "What is the capital of {X}?", True), ("faq", "What currency does {X} use?", True),
    ("faq", "Which country is {X} in?", True),
    ("faq", "Name the capital city of {X}.", False), ("faq", "Which currency is used in {X}?", False),
    ("faq", "{X} is located in which country?", False),
    ("single", "Where is {X} headquartered?", True), ("single", "Who founded {X}?", True),
    ("single", "What does {X} manufacture?", True),
    ("single", "Which city is home to the headquarters of {X}?", False),
    ("single", "Who is the founder of {X}?", False), ("single", "What does {X} produce?", False),
    ("multi", "Which city is the headquarters of the company founded by {X}?", True),
    ("multi", "In which country is {X} headquartered?", True),
    ("multi", "What currency is used in the country where {X} is headquartered?", True),
    ("multi", "What does the company founded by {X} make?", True),
    ("multi", "Where is the firm started by {X} based?", False),
    ("multi", "{X} has its headquarters in which country?", False),
    ("multi", "Which currency do people use in the country that {X} calls home?", False),
    ("multi", "What is made by the company that {X} founded?", False),
    ("calc", "What is {X}?", True), ("calc", "Compute {X}.", True),
    ("calc", "How much is {X}?", False), ("calc", "Calculate {X}.", False),
]


def make_query(world, rng, kind, tpl):
    w = world
    if kind == "calc":
        if rng.random() < 0.2:
            a, b = rng.choice([5, 10, 15, 20, 25, 30, 40]), rng.randint(40, 900)
            return tpl.format(X=f"{a}% of {b}"), a / 100 * b
        s, g = _expr(rng)
        return tpl.format(X=s), g
    if kind == "faq":
        if "capital" in tpl:
            x = rng.choice(w.countries); return tpl.format(X=x), w.capital[x]
        if "urrenc" in tpl:
            x = rng.choice(w.countries); return tpl.format(X=x), w.currency[x]
        x = rng.choice(w.cities); return tpl.format(X=x), w.city_country[x]
    if kind == "single":
        x = rng.choice(w.companies)
        if "found" in tpl: return tpl.format(X=x), w.founder[x]
        if "manufacture" in tpl or "produce" in tpl: return tpl.format(X=x), w.makes[x]
        return tpl.format(X=x), w.hq[x]
    # multi
    if "founded by {X}" in tpl or "started by" in tpl or "that {X} founded" in tpl:
        x = rng.choice(w.people); c = w.founded[x]
        if "make" in tpl or "made" in tpl: return tpl.format(X=x), w.makes[c]
        return tpl.format(X=x), w.hq[c]
    x = rng.choice(w.companies); country = w.city_country[w.hq[x]]
    if "urrenc" in tpl: return tpl.format(X=x), w.currency[country]
    return tpl.format(X=x), country


def generate(world, n_per_template, seed):
    rng = random.Random(seed)
    qs = []
    for kind, tpl, seen in TEMPLATES:
        for _ in range(n_per_template):
            text, gold = make_query(world, rng, kind, tpl)
            qs.append(dict(text=text, gold=gold, kind=kind, seen=seen,
                           critical=rng.random() < 0.2))
    rng.shuffle(qs)
    return qs
