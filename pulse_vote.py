# SPDX-License-Identifier: Apache-2.0
"""Two confidence cascades with probability voting. No scorer or persistent request state."""

import json
import math


def chars(state, questions):
    s = state if isinstance(state, str) else json.dumps(state)
    return len(s) + len(json.dumps(questions))


def normalize(p):
    if len(p) < 2 or any(not math.isfinite(v) or not 0.0 <= v <= 1.000001 for v in p.values()):
        raise RuntimeError("A reader returned invalid probabilities")
    total = math.fsum(p.values())
    if abs(total - 1.0) > 0.004:
        raise RuntimeError("Probabilities are not normalized")
    return {k: float(v) / total for k, v in p.items()}


def mix(x, y, wx, wy):
    if x is None:
        return y
    if y is None:
        return x
    return {
        f: {c: (wx * px + wy * y[f][c]) / (wx + wy) for c, px in row.items()} for f, row in x.items()
    }


def confidence(x):
    return min(max(row.values()) for row in x.values())


def margin(x):
    def gap(row):
        a, b = sorted(row.values(), reverse=True)[:2]
        return a - b

    return min(gap(row) for row in x.values())


def vote(state, questions, read, policy):
    """Return complete distributions for every field using just the reached readers.

    read(name) returns {question: {option: p}} or None for unsupported input.
    Reached models score the whole request. Both weight bounds concern top-1
    stability. Skips can change probabilities and across-request ranking.
    """
    if not questions:
        raise ValueError("Empty request")
    keys = {
        f: (set(q["criteria"]) if q["type"] == "choice" else {"false", "true"})
        for f, q in questions.items()
    }
    seen = []

    def ask(reader):
        if reader in seen:
            raise RuntimeError("Repeated forward request")
        seen.append(reader)
        p = read(reader)
        if p is None:
            return None
        if set(p) != set(keys) or any(set(p[k]) != opts for k, opts in keys.items()):
            raise RuntimeError("Mismatched option or field IDs")
        return {k: normalize(row) for k, row in p.items()}

    w = policy["gemma_weight"]
    r = policy["review_weight"]
    main = policy["primary"]
    if main not in ("d3u", "jeffan") or not 0 < r < 1 or not 1 <= w <= 4:
        raise ValueError("Unsupported voting configuration")
    other = "jeffan" if main == "d3u" else "d3u"
    size = chars(state, questions)
    short = len(questions) <= 4 and size <= 4000
    k = ask("karpo")
    g = k
    if short and (k is None or confidence(k) < policy["gemma_gate"]):
        g = mix(k, ask("knowline"), 0.6, 0.4)
    if g is not None:
        if size > policy["max_chars"] or len(questions) > policy["max_questions"]:
            return g, seen, "family_budget"
        if margin(g) * w > 1.0 + 1.0e-10:
            return g, seen, "gemma_decisive"
    a = ask(main)
    if a is None:
        b = ask(other)
        return mix(g, b, w, 1.0), seen, "primary_unavailable"
    if short and confidence(a) < policy["qwen_gate"]:
        if g is not None:
            partial = mix(g, a, w, 1 - r)
            if margin(partial) * (w + 1 - r) > r + 1.0e-10:
                return mix(g, a, w, 1.0), seen, "vote_decisive"
        q = mix(a, ask(other), 1 - r, r)
        return mix(g, q, w, 1.0), seen, "both_qwen"
    return mix(g, a, w, 1.0), seen, "one_qwen"
