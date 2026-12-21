# SPDX-License-Identifier: Apache-2.0
"""Check the extractor against an explicit weighted SVD on small CPU problems."""

import hashlib
import json
import sys
import unittest
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "tools"))
from rebuild_reviewer import calibration, dumps, weighted


class Extraction(unittest.TestCase):
    def test_calibration_digest(self):
        samples = calibration()
        record = json.loads((HERE / "reviewer.json").read_bytes())["extraction"]
        self.assertEqual(len(samples), record["synthetic_requests"])
        self.assertEqual(
            hashlib.sha256(dumps(samples).encode()).hexdigest(), record["calibration_sha256"]
        )

    def test_explicit_weighted_svd(self):
        # The sketch spans the full output space for these small matrices.
        # Compare the reconstructed product, which is invariant to factor signs.
        rng = torch.Generator().manual_seed(1173)
        for m, n, k, rank in [(19, 22, 17, 5), (13, 7, 22, 3)]:
            d = torch.randn(m, n, generator=rng)
            x = torch.randn(k, n, generator=rng)
            b, a, values, eps = weighted(d, x, "test", rank, 0.1, 2)
            self.assertEqual(b.dtype, torch.bfloat16)
            self.assertEqual(a.dtype, torch.bfloat16)
            self.assertAlmostEqual(eps, x.square().sum().item() * 0.1 / n)
            # C = L L^T, hence the left basis is obtained from delta @ L.
            c = x.double().T @ x.double() + eps * torch.eye(n, dtype=torch.float64)
            u, s, _ = torch.linalg.svd(d.double() @ torch.linalg.cholesky(c), full_matrices=False)
            expected = u[:, :rank] @ (u[:, :rank].T @ d.double())
            ratio = (b.double() @ a.double() - expected).norm() / expected.norm()
            self.assertLess(ratio.item(), 0.006)
            torch.testing.assert_close(
                torch.tensor(values, dtype=torch.float64), s[:rank].square(), rtol=1e-4, atol=1e-5
            )
            again = weighted(d, x, "test", rank, 0.1, 2)
            self.assertTrue(torch.equal(again[0], b) and torch.equal(again[1], a))

    def test_high_variance_input_changes_truncated_direction(self):
        # Plain rank-one SVD would retain the first axis. Synthetic inputs
        # excite only the second axis, so the weighted optimum retains that one.
        d = torch.diag(torch.tensor([3.0, 2.0, 1.0]))
        x = torch.tensor([[0.0, 20.0, 0.0], [0.0, -7.0, 0.0]])
        b, a, _, _ = weighted(d, x, "axes", 1, 0.1, 2)
        result = b.float() @ a.float()
        expected = torch.diag(torch.tensor([0.0, 2.0, 0.0]))
        torch.testing.assert_close(result, expected, atol=0.01, rtol=0.0)


if __name__ == "__main__":
    unittest.main()
