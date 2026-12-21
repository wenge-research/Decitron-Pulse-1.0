# SPDX-License-Identifier: Apache-2.0
"""A one-GPU in-process Decision Index engine for Decitron-pulse."""

from __future__ import annotations

import contextlib
import gc
import hashlib
import json
import os
import threading
import time
from pathlib import Path

import reax14_core as core
import torch
from decision_index.engines import Engine, Unsupported
from pulse_adapter import Review
from pulse_qwen import detach_d3, bind_reverse, pin_fla
from pulse_vote import vote
from reax14_engine import check_request
from reax14_parts import build_parts
from snapshots import PINS, verify

HERE = Path(__file__).resolve().parent


class PulseEngine(Engine):
    name = "Decitron-pulse"
    latency = (
        "One synchronized request at a time on a single CUDA device. Includes formatting, tokenization, "
        "all forwards, low-rank corrections, probability routing and voting. Excludes loading and warmup."
    )

    def __init__(self, model=None, config=None, **options):
        if options:
            raise ValueError(f"Unknown engine settings: {sorted(options)}")
        config = Path(config or HERE / "pulse.json")
        model = Path(model or HERE / "models")
        super().__init__(config=str(config), model=str(model))
        if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
            raise RuntimeError("Expose exactly one CUDA device with CUDA_VISIBLE_DEVICES")
        self.conf = json.loads(config.read_bytes())
        self.policy = self.conf["vote"]
        self.lock = threading.Lock()
        self.readers = {}
        self.kl = None
        limits = {
            "types": ["choice", "noul"],
            "questions": [1, 64],
            "choices": [2, 255],
            "proxy_tokens": self.conf["max_input_proxy_tokens"],
            "karpo_tokens_per_sequence": 32768,
            "knowline_tokens_per_question": 8192,
            "knowline_tokens_total": 16384,
            "d3u_tokens_per_item": 32768,
            "jeffan_tokens_per_item": self.conf["qwen_review"]["max_item_tokens"],
            "short_review_max_questions": 4,
            "short_review_max_chars": 4000,
            "truncate": False,
        }
        self.provenance = {
            "config": self.conf,
            "config_sha256": hashlib.sha256(config.read_bytes()).hexdigest(),
            "limits": limits,
            "runtime_pins_sha256": hashlib.sha256((HERE / "runtime_pins.json").read_bytes()).hexdigest(),
            "model_pins_sha256": hashlib.sha256((HERE / "models.json").read_bytes()).hexdigest(),
            "models": {k: [v["repo"], v["revision"]] for k, v in PINS.items()},
            "parts": {},
            "engine": self.name,
            "code": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in HERE.glob("*.py")},
        }
        # A deployment may stage one verified immutable checkpoint at a time.
        # This affects loading only. Standard local mode performs no downloads.
        if os.getenv("PULSE_STAGE_DIR"):
            from pulse_staging import stage
        else:

            @contextlib.contextmanager
            def stage(key, root):
                verify(key, root)
                yield root

        self.kl_dir = verify("knowline", model)
        self.adapter_dir = verify("duumvir", model)
        if [p["name"] for p in self.conf["parts"]] != ["karpo", "d3u", "jeffan"]:
            raise ValueError("Unexpected loading order")
        for part_config in self.conf["parts"]:
            name = part_config["name"]
            key = "d3_alt" if name == "d3u" else name
            pin = PINS[key]
            if (
                part_config["dir"] != pin["dir"]
                or part_config.get("weights_revision", part_config["revision"]) != pin["revision"]
            ):
                raise RuntimeError(f"Pin mismatch for {name}")
            subconfig = dict(
                self.conf, parts=[part_config], gate={"enabled": False, "base": name, "tau": 0.0}
            )
            with stage(key, model) as root:
                if name == "d3u":
                    # Jeffan and D3 share FLA. Fix the kernel before D3 warms up.
                    self.provenance["fla_pin"] = pin_fla()
                part = build_parts(subconfig, root)[0]
                self.readers[name] = part
                self.provenance["parts"][name] = part.info
                torch.cuda.synchronize()
                if name == "d3u":
                    with torch.inference_mode():
                        detach_d3(part)
            gc.collect()
            torch.cuda.empty_cache()
            print("Loaded", name, self.runtime(), flush=True)
        reviewer = self.conf["qwen_review"]
        with torch.inference_mode():
            summary = bind_reverse(
                self.readers["d3u"], self.readers["jeffan"], model / reviewer["dir"], PINS, reviewer
            )
        self.provenance["parts"]["d3u"]["shared_review"] = summary
        self.provenance["qwen_shared"] = summary
        print("Reverse adapter", summary, self.runtime(), flush=True)
        if set(self.readers) != {"karpo", "d3u", "jeffan"}:
            raise RuntimeError("Unexpected readers")
        self.kl = Review(self.readers["karpo"].backend, self.kl_dir, self.adapter_dir)
        torch.cuda.synchronize()
        self.provenance["shared_decoder"] = {
            "linears": self.kl.wrapped,
            "adapter_parameters": self.kl.variables,
        }
        print("Pulse ready", self.runtime(), flush=True)

    def _run_reader(self, name, state, questions):
        if name == "knowline":
            return self.kl(state, questions)
        part = self.readers[name]
        try:
            plan = core.plan_part(part, state, questions)
        except ValueError:
            return None
        if plan.oversize:
            torch.cuda.empty_cache()
        return core.execute_part(part, plan, questions)

    def __call__(self, state, questions):
        check_request(questions, self.conf["max_input_proxy_tokens"], state)
        if any(q["type"] not in ("choice", "noul") for q in questions.values()):
            raise Unsupported("The text model handles choice and noul questions")
        with self.lock, torch.inference_mode():
            timing = {}
            refused = []
            torch.cuda.reset_peak_memory_stats()

            def read(reader):
                t = time.perf_counter()
                response = self._run_reader(reader, state, questions)
                timing[reader] = round((time.perf_counter() - t) * 1000.0, 4)
                if response is None:
                    refused.append(reader)
                return response

            distribution, called, path = vote(state, questions, read, self.policy)
            if distribution is None:
                raise Unsupported("No member accepted this request within the declared context limits")
            response = {
                "model": self.name,
                "answers": {k: core.answer_of(q, distribution[k]) for k, q in questions.items()},
            }
            detail = {
                "called": called,
                "refused": refused,
                "path": path,
                "times_ms": timing,
                "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
                "peak_reserved_bytes": torch.cuda.max_memory_reserved(),
            }
            return response, detail

    def runtime(self):
        return {
            "gpu": torch.cuda.get_device_name(0),
            "torch": torch.__version__,
            "allocated": torch.cuda.memory_allocated(),
            "reserved": torch.cuda.memory_reserved(),
            "peak": torch.cuda.max_memory_allocated(),
        }

    def warmup(self):
        super().warmup()
        with torch.inference_mode():
            q = {
                "k": {
                    "type": "choice",
                    "instructions": "What color is the cup?",
                    "criteria": {"x": "green", "y": "red"},
                },
                "f": {"type": "noul", "instructions": "Is the cup red?"},
            }
            for name in ["karpo", "knowline", "d3u", "jeffan"]:
                out = self._run_reader(name, "The cup is green.", q)
                if not out or set(out) != set(q):
                    raise RuntimeError(f"Reader warmup failed: {name}")
        self.synchronize()

    def synchronize(self):
        torch.cuda.synchronize()

    def close(self):
        if self.kl is not None:
            self.kl.close()
        for part in self.readers.values():
            closer = getattr(part.backend, "close", None)
            if callable(closer):
                closer()
