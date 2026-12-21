# SPDX-License-Identifier: Apache-2.0
"""Exercise all 400 slices, including the split final layer and negative sign."""
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace as Namespace

import torch
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pulse_qwen import AddFactors, bind_layers, detach_d3, projection_names


class Dense:
    mode = "fp8"

    def __init__(self, matrix):
        self.weight = matrix
        self.out_features, self.in_features = matrix.shape

    def __call__(self, x, out=None):
        y = F.linear(x, self.weight)
        return y if out is None else out.copy_(y)


class Reverse(unittest.TestCase):
    def test_complete_decoder_and_negative_sign(self):
        rng = torch.Generator().manual_seed(778)
        rand = lambda *shape: torch.randn(*shape, generator=rng)
        d, j = Namespace(layers=[], linear_mode="fp8"), Namespace(layers=[], linear_mode="fp8")
        factors, truths = {}, {}
        x = rand(11, 7)
        for i in range(64):
            layer = {"type": "linear_attention" if (i + 1) % 4 else "full_attention"}
            if layer["type"] == "full_attention":
                layer["q_only" if i == 63 else "qkv"] = None
            for key, parts in projection_names(layer).items():
                deltas = []
                for suffix in parts:
                    name = f"layers.{i}.{suffix}.weight"
                    a, b = rand(2, 7), rand(3, 2)
                    factors[name + ".A"] = a
                    factors[name + ".B"] = b
                    deltas.append(b @ a)
                base = rand(3 * len(parts), 7)
                layer[key] = Dense(base)
                truths[i, key] = F.linear(x, base - torch.cat(deltas))
            d.layers.append(dict(layer, norm=rand(7)))
            j.layers.append(dict(layer, norm=rand(7)))
        before = {k: v.clone() for k, v in factors.items()}
        original = [layer["norm"] for layer in d.layers]
        part = Namespace(backend=Namespace(family="d3u", engine=d, prefix_bidir=True, shared=True))
        detach_d3(part)
        self.assertEqual(bind_layers(d, j, factors, 2), (257, 400))
        for (i, key), expected in truths.items():
            op = d.layers[i][key]
            self.assertIsInstance(op, AddFactors)
            self.assertIs(op.base, j.layers[i][key])
            self.assertIs(d.layers[i]["norm"], original[i])
            result = op(x)
            torch.testing.assert_close(result, expected, atol=1.e-5, rtol=1.e-5)
        self.assertTrue(all(torch.equal(before[k], v) for k, v in factors.items()))
        with self.assertRaises(RuntimeError):
            bind_layers(d, j, factors, 2)
