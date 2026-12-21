# SPDX-License-Identifier: Apache-2.0
"""KnowLine review with the Duumvir correction, sharing Karpo's FP8 projections.

The upstream adapter is from tardellirs/duumvir-decider. The model's text
backbone is cloned by structure only. Each decoder projection reads Karpo's
unchanged FP8 module and adds the BF16 correction and KnowLine update.
"""

import copy
import json
import re
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors import safe_open
from snapshots import PINS, validate_file
from transformers import AutoTokenizer

LINEAR = re.compile(r"^layers\.\d+\.(self_attn|mlp)\.(q|k|v|o|gate|up|down)_proj$")


class Correction(torch.nn.Module):
    def __init__(self, base, a, b):
        super().__init__()
        if a.shape[1] != base.in_features or b.shape != (base.out_features, a.shape[0]):
            raise ValueError("Adapter shape mismatch")
        self.base = base
        self.register_buffer("a", a, persistent=False)
        self.register_buffer("b", b, persistent=False)

    def forward(self, x):
        return self.base(x) + F.linear(F.linear(x, self.a), self.b)


def shared_copy(module):
    """Separate module graph. Tensor storage, including token embeddings, is shared."""
    other = copy.copy(module)
    other._parameters = module._parameters.copy()
    other._buffers = module._buffers.copy()
    other._modules = {k: shared_copy(v) if v is not None else None for k, v in module._modules.items()}
    return other


class Review:
    def __init__(self, backend, folder, adapter):
        self.device = backend.device
        self.base = backend
        self.net = shared_copy(backend.model)
        self.net.config = copy.copy(backend.model.config)
        self.net.config.use_cache = False
        self.variables = 0
        self.wrapped = 0
        cfg = json.loads((folder / "config.json").read_bytes())["text_config"]
        self.cap = float(cfg["final_logit_softcapping"])
        config = json.loads((adapter / "adapter_config.json").read_bytes())
        if (
            config["karpo"]["revision"] != PINS["karpo"]["revision"]
            or config["knowline"]["revision"] != PINS["knowline"]["revision"]
        ):
            raise RuntimeError("Duumvir base pin mismatch")
        with safe_open(str(adapter / "adapter.safetensors"), framework="pt", device="cpu") as file:
            final = file.get_tensor("knowline.final_norm").to(self.device)
            self.net.norm.weight = torch.nn.Parameter(final, requires_grad=False)
            self.variables += final.numel()
            for key, child in list(self.net.named_modules()):
                if not LINEAR.fullmatch(key):
                    continue
                basename = "model.language_model." + key + ".weight."
                a, b = [file.get_tensor(basename + k).to(self.device) for k in ("A", "B")]
                if a.dtype != torch.bfloat16 or b.dtype != torch.bfloat16:
                    raise RuntimeError("Invalid correction dtype")
                parent, attr = key.rsplit(".", 1)
                setattr(self.net.get_submodule(parent), attr, Correction(child, a, b))
                self.variables += a.numel() + b.numel()
                self.wrapped += 1
            if self.wrapped != 410 or self.variables != config["adapter_params"]:
                raise RuntimeError(f"Incomplete adapter {self.wrapped}, {self.variables}")
        self.net.eval()
        for fn in ("knowline_layout.py", "knowline_server.py"):
            validate_file(folder / fn, PINS["knowline"]["files"][fn])
        sys.path.insert(0, str(folder))
        import knowline_server as ks
        from knowline_layout import Layout

        if Path(ks.__file__).resolve().parent != folder.resolve():
            raise RuntimeError("Unexpected renderer path")
        self.ks = ks
        self.tok = AutoTokenizer.from_pretrained(str(folder), local_files_only=True)
        self.reader = ks.KnowLine(
            self.tok,
            self,
            1.0,
            1,
            json.loads((folder / "temperatures.json").read_bytes()),
            Layout(read_twice=True, twice_max_tokens=3000),
        )
        code_ids = torch.tensor(self.reader.ids, dtype=torch.long, device=self.device)
        if backend._host_w is not None:
            self.head = backend._host_w.lookup(code_ids).clone()
        else:
            self.head = backend.model.embed_tokens.weight[code_ids].contiguous()
        self.head = self.head.reshape(len(self.reader.ids), -1)
        print(
            "Duumvir shared adapter",
            self.variables,
            self.wrapped,
            "labels",
            len(self.reader.ids),
            flush=True,
        )

    @torch.inference_mode()
    def __call__(self, state, questions):
        # Only the pinned upstream text layout is supported. No assets are fetched.
        try:
            _, prompts, media = self.reader._render(state, questions, False)
        except ValueError:
            return None
        if media:
            return None
        rows = [self.tok.encode(prompts[f][0], add_special_tokens=False) for f in questions]
        if max(map(len, rows)) > 8192 or sum(map(len, rows)) > 16384:
            return None
        output = {}
        # Each question is read sequentially to keep peak memory bounded.
        for f, row in zip(questions, rows, strict=True):
            ids = torch.tensor(row, dtype=torch.long, device=self.device)
            x = self.base.packed.embed(ids)
            h = self.net(inputs_embeds=x, use_cache=False, return_dict=True).last_hidden_state[0, -1]
            options = prompts[f][1]
            logits = F.linear(h[None], self.head[: len(options)])[0]
            logits = torch.tanh(logits / self.cap) * self.cap
            t = self.reader.T_by_type.get(questions[f]["type"], 1.0)
            output[f] = dict(zip(options, self.ks.softmax(logits.float().tolist(), t), strict=True))
        return output

    def close(self):
        self.reader.pool.shutdown(wait=True)
