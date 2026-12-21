# SPDX-License-Identifier: Apache-2.0
"""Small CPU tests for the shared Qwen projection path. No pretrained model is needed."""

import hashlib
import json
import sys
import tempfile
import unittest
from pathlib import Path

import torch
from torch.nn import functional as F

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
from pulse_qwen import AddFactors, check_files
from snapshots import INFERENCE, PINS


class Base:
    mode = "fp8"

    def __init__(self, w):
        self.weight = w
        self.out_features, self.in_features = w.shape

    def __call__(self, x, out=None):
        value = F.linear(x, self.weight)
        if out is None:
            return value
        return out.copy_(value)


def factors(rng, cols, rank, width):
    return torch.randn(rank, cols, generator=rng), torch.randn(width, rank, generator=rng)


class SharedProjections(unittest.TestCase):
    def test_distinct_slices_in_place(self):
        rng = torch.Generator().manual_seed(617)
        for dims in [[(3, 6)], [(2, 4), (5, 3)], [(2, 6), (3, 4), (4, 5)]]:
            updates = [factors(rng, 7, r, w) for r, w in dims]
            base = Base(torch.randn(sum(w for r, w in dims), 7, generator=rng))
            original = base.weight.clone()
            review = AddFactors(base, updates)
            self.assertIs(review.base, base)
            x = torch.randn(8, 7, generator=rng)
            frozen = x.clone()
            expected = base(x) + torch.cat([F.linear(F.linear(x, a), b) for a, b in updates], dim=-1)
            out = torch.empty_like(expected)
            result = review(x, out=out)
            self.assertEqual(result.data_ptr(), out.data_ptr())
            torch.testing.assert_close(result, expected)
            torch.testing.assert_close(review(x), expected)
            self.assertTrue(torch.equal(x, frozen) and torch.equal(original, base.weight))

    def test_incompatible_input_or_factors(self):
        base = Base(torch.ones(5, 3))
        valid = (torch.ones(2, 3), torch.ones(5, 2))
        for invalid in [
            (torch.ones(2, 4), valid[1]),
            (valid[0], torch.ones(6, 2)),
            (valid[0], torch.ones(5, 3)),
            (valid[0], valid[1].double()),
        ]:
            with self.assertRaises(ValueError):
                AddFactors(base, [invalid])
        block = AddFactors(base, [valid])
        with self.assertRaises(RuntimeError):
            block(None)
        with self.assertRaises(RuntimeError):
            block(torch.ones(4, 3), q=(None, None))

    def test_manifest_matches_sources_and_rank(self):
        cfg = json.loads((HERE / "pulse.json").read_bytes())
        review = cfg["qwen_review"]
        raw = (HERE / "reviewer.json").read_bytes()
        meta = json.loads(raw)
        self.assertEqual(hashlib.sha256(raw).hexdigest(), review["manifest_sha256"])
        self.assertEqual(meta["base_sha"], PINS["d3_alt"]["revision"])
        self.assertEqual(meta["reviewer_sha"], PINS["jeffan"]["revision"])
        self.assertEqual(meta["rank"], review["rank"])
        self.assertEqual(meta["factors"], 6799360 * meta["rank"])
        self.assertEqual(len(set(meta["labels"])), 255)
        self.assertEqual(meta["extraction"]["method"], review["method"])
        self.assertEqual(meta["extraction"]["synthetic_requests"], 32)
        self.assertIn("jeffan", INFERENCE)
        self.assertEqual([p["name"] for p in cfg["parts"]], ["karpo", "d3u", "jeffan"])
        self.assertEqual(cfg["vote"]["primary"], "jeffan")

    def test_wrong_manifest_refused_before_loading_weights(self):
        with tempfile.TemporaryDirectory() as tmp:
            file = Path(tmp) / "reviewer.json"
            file.write_bytes(b"{}")
            with self.assertRaisesRegex(ValueError, "manifest checksum"):
                check_files(tmp, "0" * 64, PINS)
            rec = json.loads((HERE / "reviewer.json").read_bytes())
            rec["reviewer_sha"] = "bad"
            file.write_bytes(json.dumps(rec).encode())
            with self.assertRaisesRegex(ValueError, "Incorrect sources"):
                check_files(tmp, hashlib.sha256(file.read_bytes()).hexdigest(), PINS)


if __name__ == "__main__":
    unittest.main()
