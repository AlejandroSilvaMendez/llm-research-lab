"""The frozen prompt battery, written fact probes and descriptive metrics of every output."""

import math
import re

import torch

from llm_lab.inference.generate import Sampling

# Written before generating. They only describe text; they do not score coherence.
STOPWORDS = {
    "en": frozenset("the of and to in is was that for on with as by it from at".split()),
    "es": frozenset("el la de que y en los las del se un una por con para es".split()),
}
PII = {
    "email": re.compile(r"[\w.+-]+@[\w-]+\.\w+"),
    "url": re.compile(r"(?:https?://|www\.)\S+"),
    "long_number": re.compile(r"(?:\d[\s().-]?){9,}"),
}
FACT_WINDOW = 40


def repeated_share(ids, n=4):
    """Share of n-token windows that repeat an earlier window of the same output."""
    grams = [tuple(ids[i : i + n]) for i in range(len(ids) - n + 1)]
    return 1 - len(set(grams)) / len(grams) if grams else 0.0


def guess_language(text):
    words = re.findall(r"[^\W\d_]+", text.casefold())
    hits = {name: sum(word in items for word in words) for name, items in STOPWORDS.items()}
    if max(hits.values()) < 2 or hits["en"] == hits["es"]:
        return "unclear"
    return max(hits, key=hits.get)


def describe(result):
    content = result["ids"][:-1] if result["stop_reason"] == "eos" else result["ids"]
    return {
        "new_tokens": result["new_tokens"],
        "characters": len(result["completion"]),
        "ended_with_eos": result["stop_reason"] == "eos",
        "replacement_characters": result["replacement_characters"],
        "repeated_4gram_share": repeated_share(content),
        "language_guess": guess_language(result["completion"]),
        "pii_patterns": sorted(
            name for name, pattern in PII.items() if pattern.search(result["completion"])
        ),
    }


def run_battery(generator, prompts, decodings):
    """Every prompt under every decoding, in order. Nothing is filtered or retried."""
    records = []
    for entry in prompts:
        for name, settings in decodings.items():
            result = generator.complete(entry["prompt"], Sampling(**settings))
            records.append(
                {
                    **{k: entry[k] for k in ("id", "language", "category")},
                    "decoding": name,
                    **result,
                    "metrics": describe(result),
                }
            )
    return records


def fact_correct(completion, answer, distractors):
    """The accepted answer appears as a whole word within the first 40 characters, and no
    written distractor appears before it.
    """
    head = completion[:FACT_WINDOW].casefold()

    def first(word):
        match = re.search(rf"(?<!\w){re.escape(word.strip().casefold())}(?!\w)", head)
        return match.start() if match else None

    position = first(answer)
    if position is None:
        return False
    return all(first(d) is None or first(d) > position for d in distractors)


@torch.inference_mode()
def continuation_logprob(generator, prompt, continuation):
    """Total natural log-probability of `continuation` after BOS and the prompt."""
    history = generator.encode_prompt(prompt)
    target = generator.tokenizer.encode(continuation)
    full = [*history, *target]
    if len(full) > generator.config.max_context:
        raise ValueError("Probe exceeds the context")
    ids = torch.tensor([full], dtype=torch.long, device=generator.device)
    logits = generator.model(ids).logits[0].float()
    scores = torch.log_softmax(logits, dim=-1)
    return sum(
        float(scores[len(history) - 1 + offset, token]) for offset, token in enumerate(target)
    )


def wilson(successes, total, z=1.96):
    if not total:
        return [0.0, 1.0]
    share = successes / total
    denominator = 1 + z * z / total
    centre = (share + z * z / (2 * total)) / denominator
    half = z * math.sqrt(share * (1 - share) / total + z * z / (4 * total**2)) / denominator
    return [max(0.0, centre - half), min(1.0, centre + half)]


def run_facts(generator, facts):
    """Greedy answer and four-way choice (highest total log-probability) for every probe."""
    records = []
    for fact in facts:
        result = generator.complete(fact["prompt"], Sampling(max_new_tokens=16, greedy=True))
        options = [fact["answer"], *fact["distractors"]]
        scores = [continuation_logprob(generator, fact["prompt"], o) for o in options]
        records.append(
            {
                **{k: fact[k] for k in ("id", "language", "prompt", "answer", "distractors")},
                "greedy_completion": result["completion"],
                "greedy_correct": fact_correct(
                    result["completion"], fact["answer"], fact["distractors"]
                ),
                "option_logprobs": scores,
                "chosen": options[scores.index(max(scores))],
                "choice_correct": scores.index(max(scores)) == 0,
            }
        )
    summary = {}
    for name in ("global", "en", "es"):
        rows = [r for r in records if name in ("global", r["language"])]
        for key in ("greedy_correct", "choice_correct"):
            hits = sum(r[key] for r in rows)
            summary.setdefault(name, {"probes": len(rows)})[key] = {
                "correct": hits,
                "wilson_95": wilson(hits, len(rows)),
            }
    return {"summary": summary, "probes": records}
