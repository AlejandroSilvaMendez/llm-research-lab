"""Small bilingual procedural sample for feasibility, with independent answer checks."""

import hashlib
import math
import random
import re
from collections import Counter
from fractions import Fraction

from .g11_transfer import digest

SAMPLE_PER_FAMILY_LANGUAGE = 24
DEVELOPMENT = "g11b/procedural/development/v1"
RESERVED = "gen01/evaluation/procedural/v1"
HELD_OUT_FAMILIES = frozenset({"coordinate_distance", "prime_factorization"})

# Prompts are project-owned templates. Values come from a local PRNG.
# The second string is a surface variant of the same mathematical family.
TEMPLATES = {
    "linear": {
        "es": ("Resuelve para x: {a}x + {b} = {c}.", "¿Qué entero x cumple {a}x + {b} = {c}?"),
        "en": ("Solve for x: {a}x + {b} = {c}.", "Which integer x satisfies {a}x + {b} = {c}?"),
    },
    "fraction": {
        "es": (
            "Suma {a}/{b} y {c}/{d}. Reduce el resultado.",
            "Escribe en forma irreducible {a}/{b} + {c}/{d}.",
        ),
        "en": (
            "Add {a}/{b} and {c}/{d}. Reduce the result.",
            "Write {a}/{b} + {c}/{d} in simplest form.",
        ),
    },
    "rectangle": {
        "es": (
            "Un rectángulo mide {a} cm por {b} cm. ¿Cuál es su área en cm²?",
            "¿Cuántos cuadrados de 1 cm² cubren un rectángulo de {a} cm por {b} cm?",
        ),
        "en": (
            "A rectangle is {a} cm by {b} cm. What is its area in cm²?",
            "How many 1 cm² squares tile a {a} cm by {b} cm rectangle?",
        ),
    },
    "sequence": {
        "es": (
            "Una sucesión aritmética empieza en {a} y aumenta de {b} en {b}. "
            "¿Cuál es su término {c}?",
            "El primer término es {a} y la diferencia común es {b}. Halla el término {c}.",
        ),
        "en": (
            "An arithmetic sequence starts at {a} and increases by {b}. What is term {c}?",
            "The first term is {a} and the common difference is {b}. Find term {c}.",
        ),
    },
    "probability": {
        "es": (
            "Hay {a} bolas rojas y {b} azules. ¿Qué probabilidad hay de sacar dos rojas "
            "seguidas al azar, sin reemplazo?",
            "Se extraen al azar dos bolas sin devolver la primera. Si hay {a} rojas y "
            "{b} azules, ¿cuál es la probabilidad de que ambas sean rojas?",
        ),
        "en": (
            "There are {a} red and {b} blue balls. What is the chance of drawing two red "
            "balls in a row, without replacement?",
            "Two balls are drawn uniformly without replacement from {a} red and {b} blue "
            "balls. What is the probability that both are red?",
        ),
    },
    "mean": {
        "es": (
            "Calcula la media aritmética de {a}, {b}, {c} y {d}.",
            "Reparte por igual el total de {a}, {b}, {c} y {d} entre cuatro. "
            "¿Qué valor corresponde a cada parte?",
        ),
        "en": (
            "Find the arithmetic mean of {a}, {b}, {c}, and {d}.",
            "Share the sum of {a}, {b}, {c}, and {d} equally into four parts. What is each part?",
        ),
    },
    "multiples": {
        "es": (
            "Entre 1 y {c}, incluidos, ¿cuántos enteros son múltiplos de {a} o de {b}?",
            "Cuenta los enteros positivos hasta {c} que son divisibles por {a} o por {b}.",
        ),
        "en": (
            "How many integers from 1 through {c} are multiples of {a} or {b}?",
            "Count the positive integers up to {c} that are divisible by {a} or {b}.",
        ),
    },
    "proportion": {
        "es": (
            "Por cada {a} cuadernos se pagan {b} euros. ¿Cuántos euros cuestan {c} "
            "cuadernos al mismo precio unitario?",
            "Si {a} cuadernos cuestan {b} euros, halla el precio en euros de {c} "
            "cuadernos del mismo tipo.",
        ),
        "en": (
            "Every {a} notebooks cost {b} euros. What do {c} notebooks cost in euros "
            "at the same unit price?",
            "If {a} notebooks cost {b} euros, find the cost in euros of {c} "
            "notebooks of the same kind.",
        ),
    },
}


def parameters(family, rng):
    n = rng.randint
    if family == "linear":
        a, b, x = n(2, 13), n(2, 17), n(2, 30)
        return {"a": a, "b": b, "c": a * x + b}
    if family == "fraction":
        return {"a": n(2, 41), "b": n(3, 25), "c": n(2, 41), "d": n(3, 25)}
    if family in {"rectangle", "probability"}:
        return {"a": n(2, 28), "b": n(2, 28)}
    if family == "sequence":
        return {"a": n(2, 47), "b": n(2, 17), "c": n(3, 35)}
    if family == "mean":
        return {key: n(2, 80) for key in ("a", "b", "c", "d")}
    if family == "multiples":
        a, b = rng.sample(range(2, 18), 2)
        return {"a": a, "b": b, "c": n(35, 180)}
    if family == "proportion":
        a = n(2, 14)
        return {"a": a, "b": a * n(2, 25), "c": n(2, 48)}
    raise ValueError(family)


def solve(family, values):
    a, b = values["a"], values["b"]
    c, d = values.get("c"), values.get("d")
    if family == "linear":
        return Fraction(c - b, a)
    if family == "fraction":
        return Fraction(a, b) + Fraction(c, d)
    if family == "rectangle":
        return Fraction(a * b)
    if family == "sequence":
        return Fraction(a + (c - 1) * b)
    if family == "probability":
        return Fraction(math.comb(a, 2), math.comb(a + b, 2))
    if family == "mean":
        return Fraction(sum(values.values()), len(values))
    if family == "multiples":
        return Fraction(c // a + c // b - c // math.lcm(a, b))
    if family == "proportion":
        return Fraction(b * c, a)
    raise ValueError(family)


def check(family, values, answer):
    a, b = values["a"], values["b"]
    c, d = values.get("c"), values.get("d")
    num, den = answer.numerator, answer.denominator
    if family == "linear":
        return [x for x in range(-40, 41) if a * x + b == c] == [answer]
    if family == "fraction":
        return num * b * d == den * (a * d + c * b) and math.gcd(num, den) == 1
    if family == "rectangle":
        return answer == sum(1 for x in range(a) for y in range(b))
    if family == "sequence":
        terms = [a]
        while len(terms) < c:
            terms.append(terms[-1] + b)
        return answer == terms[-1]
    if family == "probability":
        pairs = [(i, j) for i in range(a + b) for j in range(a + b) if i != j]
        favorable = sum(i < a and j < a for i, j in pairs)
        return num * len(pairs) == den * favorable
    if family == "mean":
        return sum(v * den - num for v in values.values()) == 0
    if family == "multiples":
        union = set(range(a, c + 1, a)) | set(range(b, c + 1, b))
        return answer == len(union)
    if family == "proportion":
        baskets = [0]
        for _ in range(max(a, c)):
            baskets.append(baskets[-1] + b // a)
        return baskets[a] == b and baskets[c] == answer
    raise ValueError(family)


def seed(namespace, language, family, index):
    return int.from_bytes(
        hashlib.sha256(f"{namespace}/{language}/{family}/{index}".encode()).digest()[:16], "big"
    )


def evaluate_sample(tokenizer):
    per_language = {}
    for lang in ("es", "en"):
        counts = Counter()
        checked = 0
        seen = set()
        numeric_seen = set()
        text_shapes = Counter()
        tokens = 0
        for family, options in TEMPLATES.items():
            for index in range(SAMPLE_PER_FAMILY_LANGUAGE):
                rng = random.Random(seed(DEVELOPMENT, lang, family, index))
                values = parameters(family, rng)
                answer = solve(family, values)
                if not check(family, values, answer):
                    raise ValueError(f"Independent solver rejected {family}/{lang}/{index}")
                checked += 1
                prompt = options[lang][index % 2].format(**values)
                prefix = "Respuesta" if lang == "es" else "Answer"
                text = f"{prompt}\n{prefix}: {answer}"
                text_shapes[re.sub(r"\d+", "#", prompt)] += 1
                numeric_seen.add((family, tuple(values.items())))
                if digest(text.encode()) not in seen:
                    seen.add(digest(text.encode()))
                    counts[family] += 1
                    tokens += len(tokenizer.encode(text, add_special_tokens=False).ids)
        per_language[lang] = {
            "generated": checked,
            "independent_checks_passed": checked,
            "unique_texts": len(seen),
            "unique_parameter_tuples": len(numeric_seen),
            "lexical_shapes_after_masking_numbers": len(text_shapes),
            "largest_shape_share": max(text_shapes.values()) / checked,
            "per_family": dict(counts),
            "bpe8192_tokens": tokens,
        }
    return {
        "per_language": per_language,
        "development_namespace": DEVELOPMENT,
        "reserved_namespace": RESERVED,
        "held_out_families_not_generated": sorted(HELD_OUT_FAMILIES),
        "family_count_per_language": len(TEMPLATES),
        "license_provenance": "Original project templates and code, kept under project terms.",
    }
