"""Run with python -m unittest discover -s tests. No model downloads are needed."""

import json
import math
import random
import sys
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
from pulse_vote import chars, mix, normalize, vote

# Keep the original D3-first route as an additional regression case. See test_primary.py for deployment.
CFG = dict(json.loads((HERE / "pulse.json").read_bytes())["vote"], primary="d3u",
           gemma_weight=2.5, qwen_gate=0.9, max_chars=12000, max_questions=12, review_weight=0.2)
R = CFG["review_weight"]
Q = {"q": {"type": "choice", "instructions": "Which one?", "criteria": {"A": "red", "B": "blue"}}}


def row(p):
    return {"q": {"A": p, "B": 1.0 - p}}


def first(x):
    return max(sorted(x["q"]), key=x["q"].get)


class TestVote(unittest.TestCase):
    def test_short_gate_and_full_vote(self):
        members = {"karpo": row(0.44), "knowline": row(0.54), "d3u": row(0.61), "jeffan": row(0.9)}
        y, seen, path = vote("prompt", Q, members.get, CFG)
        self.assertEqual(seen, ["karpo", "knowline", "d3u", "jeffan"])
        self.assertEqual(path, "both_qwen")
        self.assertAlmostEqual(
            y["q"]["A"], (2.5 * (0.6 * 0.44 + 0.4 * 0.54) + (1 - R) * 0.61 + R * 0.9) / 3.5
        )

    def test_review_bound_matches_weight(self):
        for r in [0.2, 0.4]:
            cfg = dict(CFG, review_weight=r)
            d = 0.5 + r / (2 * (1 - r))
            members = {"karpo": row(0.5), "knowline": row(0.5), "d3u": row(d), "jeffan": row(0.0)}
            result, names, _ = vote("s", Q, members.get, cfg)
            self.assertIn("jeffan", names)
            self.assertAlmostEqual(result["q"]["A"], 0.5)
            members["d3u"] = row(d + 0.001)
            result, names, path = vote("s", Q, members.get, cfg)
            self.assertNotIn("jeffan", names)
            self.assertEqual(path, "vote_decisive")
            self.assertGreater(result["q"]["A"], 0.5)

    def test_inclusive_char_limit(self):
        for limit, flag in [(4000, True), (4001, False), (12000, False), (12001, False)]:
            s = "x" * (limit - chars("", Q))
            members = {k: row(0.5) for k in ("karpo", "knowline", "jeffan", "d3u")}
            _, seen, _ = vote(s, Q, members.get, CFG)
            self.assertEqual("knowline" in seen, flag)
            self.assertEqual("jeffan" in seen, flag)
            self.assertEqual("d3u" in seen, limit <= 12000)

    def test_weakest_field_and_option_keys(self):
        questions = {**Q, "n": {"type": "noul", "instructions": "Is it red?"}}

        def two(a, b):
            return {**row(a), "n": {"true": b, "false": 1 - b}}

        members = {
            "karpo": two(0.97, 0.49),
            "knowline": two(0.98, 0.5),
            "d3u": two(0.48, 0.52),
            "jeffan": two(0.9, 0.52),
        }
        members["d3u"]["q"] = {"B": 0.52, "A": 0.48}
        y, order, path = vote({"ticket": 3}, questions, members.get, CFG)
        self.assertEqual(len(order), 4)
        self.assertEqual(path, "both_qwen")
        self.assertAlmostEqual(
            y["q"]["A"], (2.5 * (0.6 * 0.97 + 0.4 * 0.98) + (1 - R) * 0.48 + R * 0.9) / 3.5
        )
        self.assertAlmostEqual(y["n"]["true"], (2.5 * (0.6 * 0.49 + 0.4 * 0.5) + 0.52) / 3.5)

    def test_capacity_and_fallback(self):
        y, _, _ = vote("s", Q, lambda k: None, CFG)
        self.assertIsNone(y)
        self.assertEqual(vote("x" * 15000, Q, {"d3u": row(0.7)}.get, CFG)[0], row(0.7))
        self.assertEqual(vote("s", Q, {"jeffan": row(0.1)}.get, CFG)[0], row(0.1))
        y, _, path = vote("s", Q, {"karpo": row(0.5), "jeffan": row(0.8)}.get, CFG)
        self.assertEqual(path, "primary_unavailable")
        self.assertAlmostEqual(y["q"]["A"], (0.5 * 2.5 + 0.8) / 3.5)

    def test_malformed_members(self):
        for p in [
            {},
            {"A": 1.0},
            {"A": 0.5, "B": math.nan},
            {"A": 0.1, "B": 0.1},
            {"A": -0.1, "B": 1.1},
        ]:
            with self.assertRaises(RuntimeError):
                normalize(p)
        for out in [{"q": {"x": 0.5, "y": 0.5}}, {"wrong": {"A": 0.5, "B": 0.5}}]:
            with self.assertRaises(RuntimeError):
                vote("s", Q, lambda k, out=out: out, CFG)
        with self.assertRaises(ValueError):
            vote("s", {}, lambda k: None, CFG)

    def test_boundary_ties_are_reviewed(self):
        mem = {"karpo": row(0.7), "knowline": row(0.7), "d3u": row(0.0), "jeffan": row(0.5)}
        y, order, _ = vote("s", Q, mem.get, CFG)
        self.assertIn("d3u", order)
        self.assertAlmostEqual(y["q"]["A"], 0.5)
        mem = {k: row(0.5) for k in mem}
        mem["karpo"] = row(0.9)
        self.assertEqual(vote("s", Q, mem.get, CFG)[1], ["karpo"])

    def test_margin_skip_preserves_only_top_choice(self):
        rng = random.Random(3412)
        exercised = set()
        for _ in range(12000):
            members = {k: row(rng.random()) for k in ("karpo", "knowline", "d3u", "jeffan")}
            y, seen, path = vote("s", Q, members.get, CFG)
            exercised.add(path)
            self.assertEqual(len(set(seen)), len(seen))
            k, l, d, j = members.values()
            if max(k["q"].values()) < 0.9:
                k = mix(k, l, 0.6, 0.4)
            if max(d["q"].values()) < 0.9:
                d = mix(d, j, 1 - R, R)
            self.assertEqual(first(y), first(mix(k, d, 2.5, 1.0)))
            self.assertAlmostEqual(math.fsum(y["q"].values()), 1.0)
        self.assertEqual(exercised, {"gemma_decisive", "vote_decisive", "one_qwen", "both_qwen"})


if __name__ == "__main__":
    unittest.main()
