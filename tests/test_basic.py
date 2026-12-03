import unittest
from neuroroute.benchmark import build, correct
from neuroroute.components import Calculator


class T(unittest.TestCase):
    def test_calc(self):
        self.assertEqual(Calculator().run("What is 482 * 17 + 9?").answer, 8203)

    def test_deep_multihop(self):
        w, bank = build(repeats=1)
        c = w.companies[0]
        r = bank.run("deep", f"In which country is {c} headquartered?")
        self.assertTrue(correct(r.answer, w.city_country[w.hq[c]]))

    def test_rag_flags_multihop(self):
        w, bank = build(repeats=1)
        r = bank.run("rag", f"In which country is {w.companies[0]} headquartered?")
        self.assertLess(r.conf, 0.5)  # single pass cannot do 2 hops -> low confidence -> escalate


if __name__ == "__main__":
    unittest.main()
