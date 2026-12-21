# SPDX-License-Identifier: Apache-2.0
"""Small deterministic tests for the deployed Jeffan-first route."""
import json
import math
import random
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from pulse_vote import vote

CFG = json.loads((ROOT / "pulse.json").read_bytes())["vote"]
Q = {"f": {"type": "choice", "instructions": "Choose", "criteria": {"x": "a", "y": "b"}}}


def row(t):
    return {"f": {"x": t, "y": 1 - t}}


class PublicRoute(unittest.TestCase):
    def test_qwen_first_and_weights(self):
        self.assertEqual(CFG["primary"], "jeffan")
        self.assertEqual(CFG["review_weight"], .4)
        self.assertEqual(CFG["qwen_gate"], .98)
        self.assertEqual(CFG["gemma_weight"], 1.)
        readers = dict(karpo=row(.60), knowline=row(.45), jeffan=row(.4), d3u=row(.20))
        y, names, reason = vote("short", Q, readers.get, CFG)
        self.assertEqual(names, ["karpo", "knowline", "jeffan", "d3u"])
        self.assertEqual(reason, "both_qwen")
        self.assertAlmostEqual(y["f"]["x"], (.6 * .60 + .4 * .45 + .6 * .40 + .4 * .20) / 2)

    def test_answers_when_one_side_exceeds_context(self):
        readers = {"d3u": row(.05)}
        y, names, reason = vote("l" * 34000, Q, readers.get, CFG)
        self.assertEqual(reason, "primary_unavailable")
        self.assertEqual(names, ["karpo", "jeffan", "d3u"])
        self.assertEqual(y, readers["d3u"])
        readers = {"jeffan": row(.51)}
        self.assertEqual(vote("long" * 2000, Q, readers.get, CFG)[0], row(.51))
        self.assertIsNone(vote("missing", Q, lambda _: None, CFG)[0])

    def test_large_and_uncertain(self):
        readers = dict(karpo=row(.6), knowline=row(.61), jeffan=row(.43), d3u=row(.8))
        y, names, _ = vote("long " * 5000, Q, readers.get, CFG)
        self.assertEqual(names, ["karpo", "jeffan"])
        self.assertAlmostEqual(y["f"]["x"], .515)
        readers["karpo"] = row(.99)
        readers["jeffan"] = row(.01)
        self.assertEqual(vote("x", Q, readers.get, CFG)[1], ["karpo", "jeffan"])

    def test_short_rule_keeps_winner(self):
        rng = random.Random(9831)
        visited = set()
        w, r = CFG["gemma_weight"], CFG["review_weight"]
        for _ in range(10000):
            k, l, j, d = [rng.random() for _ in range(4)]
            p = dict(karpo=row(k), knowline=row(l), jeffan=row(j), d3u=row(d))
            y, names, why = vote("a", Q, p.get, CFG)
            visited.add(why)
            self.assertEqual(len(set(names)), len(names))
            g = .6 * k + .4 * l if max(k, 1-k) < CFG["gemma_gate"] else k
            q = (1-r) * j + r * d if max(j, 1-j) < CFG["qwen_gate"] else j
            self.assertEqual(y["f"]["x"] > .5, (w*g + q)/(w+1) > .5)
            self.assertAlmostEqual(math.fsum(y["f"].values()), 1.)
        self.assertEqual(visited, {"vote_decisive", "one_qwen", "both_qwen"})


if __name__ == "__main__":
    unittest.main()
