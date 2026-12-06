"""Exact transportation LP for exposure tokens. Standard library only."""

import json
from collections import defaultdict, deque
from dataclasses import dataclass
from fractions import Fraction as Q
from pathlib import Path

DOMAINS = {
    'encyclopedia': Q(60, 100),
    'government': Q(10, 100),
    'education': Q(35, 100),
    'science': Q(30, 100),
    'prose': Q(40, 100),
    'mathematics': Q(20, 100),
}
FAMILIES = {
    'wikipedia': 'Wikipedia',
    'wikipedia-parquet': 'Wikipedia',
    'wikibooks-dump': 'Wikibooks',
    'en.wikibooks.org': 'Wikibooks',
    'es.wikibooks.org': 'Wikibooks',
    'common-pile/pressbooks_filtered': 'Pressbooks',
    'common-pile-arxiv': 'arXiv',
    'uk-legislation': 'UK legislation',
    'standard-ebooks': 'Standard Ebooks',
    'plos': 'PLOS',
    'boe': 'BOE',
    'intef-cedec': 'INTEF–CEDEC',
    'es.wikisource/ediciones': 'Wikisource',
    'scielo-mx': 'SciELO',
    'eltec-spa': 'ELTeC',
}
LANGS = ('en', 'es')
MIXES = (Q(1, 2), Q(11, 20), Q(3, 5))
SOURCE_CAPS = (Q(3, 10), Q(2, 5), Q(1, 2), Q(3, 5), None)
SOURCE = ('terminal', 's')
SINK = ('terminal', 't')


def load_matrix(path):
    """Aggregate counted TRAIN tokens. Fail closed on an unreviewed source alias."""
    snapshot = json.loads(Path(path).read_text(encoding='utf-8'))
    inventory = defaultdict(int)
    pending = defaultdict(int)
    expected = defaultdict(int)
    for lang, domain, source, _collection, _license, split, docs, _groups, tokens, counted in snapshot['matrix']:
        if split != 'train':
            continue
        if (
            lang not in LANGS or domain not in DOMAINS
            or any(type(x) is not int or x < 0 for x in (docs, tokens, counted))
            or counted > docs or (not counted and tokens)
        ):
            raise ValueError('Invalid TRAIN counts or category')
        pending[lang] += docs - counted
        expected[lang] += tokens
        if tokens:
            if source not in FAMILIES:
                raise ValueError(f'Unmapped source alias: {source}')
            inventory[lang, domain, FAMILIES[source]] += tokens
    return dict(inventory), {**snapshot, 'pending_by_language': dict(pending),
                             'counted_by_language': dict(expected)}


@dataclass(frozen=True)
class Edge:
    start: tuple
    end: tuple
    fixed: Q
    slope: Q
    label: str


def graph(cells, domain_caps, source_cap, exposures):
    domains = sorted({d for d, _ in cells})
    families = sorted({f for _, f in cells})
    return (
        [Edge(SOURCE, ('domain', d), Q(0), domain_caps.get(d, Q(1)), f'domain:{d}')
         for d in domains]
        + [Edge(('domain', d), ('family', f), Q(exposures * n), Q(0), f'inventory:{d}/{f}')
           for (d, f), n in sorted(cells.items())]
        + [Edge(('family', f), SINK, Q(0), source_cap if source_cap is not None else Q(1),
                f'family:{f}') for f in families]
    )


def max_flow(edges, total):
    """Deterministic Edmonds–Karp, returning a primal flow and residual cut."""
    residual = {}
    capacity = {}
    adj = defaultdict(list)
    flow = Q(0)
    for edge in edges:
        u, v = edge.start, edge.end
        value = edge.fixed + edge.slope * total
        capacity[u, v] = value
        residual[u, v], residual[v, u] = value, Q(0)
        adj[u].append(v)
        adj[v].append(u)
    while True:
        parent = {SOURCE: None}
        pending = deque([SOURCE])
        while pending and SINK not in parent:
            node = pending.popleft()
            for dest in adj[node]:
                if dest not in parent and residual[node, dest] > 0:
                    parent[dest] = node
                    pending.append(dest)
        if SINK not in parent or flow == total:
            return flow, {e.label: capacity[e.start, e.end] - residual[e.start, e.end]
                          for e in edges}, set(parent)
        path = []
        current = SINK
        while current != SOURCE:
            pred = parent[current]
            path.append((pred, current))
            current = pred
        increment = min(total - flow, *(residual[pair] for pair in path))
        for u, v in path:
            residual[u, v] -= increment
            residual[v, u] += increment
        flow += increment


def language_ceiling(edges, initial):
    """Use each violating cut as an exact upper bound on the language total."""
    total = Q(initial)
    certificate = {'kind': 'inventory_sum', 'fixed': Q(initial), 'slope': Q(0),
                   'bound': total, 'edges': []}
    while total:
        value, _, side = max_flow(edges, total)
        if value == total:
            break
        cut = [e for e in edges if e.start in side and e.end not in side]
        fixed = sum((e.fixed for e in cut), Q(0))
        slope = sum((e.slope for e in cut), Q(0))
        if fixed + slope * total != value or slope >= 1:
            raise AssertionError('Invalid flow/cut certificate')
        bound = fixed / (1 - slope)
        if not 0 <= bound < total:
            raise AssertionError('Cut did not tighten the ceiling')
        certificate = {'kind': 'cut', 'fixed': fixed, 'slope': slope, 'bound': bound,
                       'edges': [e.label for e in cut]}
        total = bound
    return total, certificate


def solve(inventory, mix_en, *, domain_caps=None, source_cap=None, exposures=4, target=None):
    """Solve continuous token LPs for both languages, then join at exact mix."""
    mix = Q(mix_en)
    if not 0 < mix < 1:
        raise ValueError('Both language shares must be positive')
    if type(exposures) is not int or exposures <= 0:
        raise ValueError('Exposure multiplier must be a positive integer')
    domain_caps = {d: Q(x) for d, x in (domain_caps or {}).items()}
    source_cap = Q(source_cap) if source_cap is not None else None
    if set(domain_caps) - DOMAINS.keys() or any(not 0 <= x <= 1 for x in domain_caps.values()):
        raise ValueError('Invalid domain limit')
    if source_cap is not None and not 0 <= source_cap <= 1:
        raise ValueError('Invalid family limit')
    slots = {lang: {} for lang in LANGS}
    for (lang, domain, family), count in inventory.items():
        if lang not in LANGS or domain not in DOMAINS or not family or type(count) is not int or count < 0:
            raise ValueError('Invalid inventory cell')
        if count:
            slots[lang][domain, family] = count
    shares = {'en': mix, 'es': 1 - mix}
    graphs = {}
    bounds = {}
    caps_for_lang = {}
    for lang in LANGS:
        cells = slots[lang]
        edges = graph(cells, domain_caps, source_cap, exposures)
        graphs[lang] = edges
        bounds[lang], cert = language_ceiling(edges, exposures * sum(cells.values()))
        caps_for_lang[lang] = {
            'unique_input': sum(cells.values()),
            'language_ceiling': bounds[lang],
            'certificate': cert,
        }
    maximum = min(bounds[lang] / shares[lang] for lang in LANGS)
    bottlenecks = [lang for lang in LANGS if bounds[lang] / shares[lang] == maximum]
    for lang in LANGS:
        total = maximum * shares[lang]
        value, flow, _ = max_flow(graphs[lang], total)
        if value != total:
            raise AssertionError('Returned mix is not feasible')
        constraints = []
        for e in graphs[lang]:
            if (e.label.startswith('domain:') and e.label[7:] not in domain_caps
                    or e.label.startswith('family:') and source_cap is None):
                continue
            limit = e.fixed + e.slope * total
            slack = limit - flow[e.label]
            constraints.append({'name': e.label, 'processed': flow[e.label], 'limit': limit,
                                'slack': slack, 'binding': slack == 0})
        caps_for_lang[lang].update(total=total, spare_capacity=bounds[lang] - total,
                                   rows=constraints)
    if target is not None and Q(target) < 0:
        raise ValueError('Invalid negative target')
    return {
        'mix_en': mix, 'source_cap': source_cap, 'domain_caps': domain_caps,
        'total': maximum, 'unique_at_one_exposure': maximum / exposures,
        'bottlenecks': bottlenecks, 'positive_feasible': maximum > 0,
        'target_feasible': None if target is None else Q(target) <= maximum,
        'languages': caps_for_lang,
    }


def serialize(value):
    """Encode exact rationals as JSON integers or numerator/denominator strings."""
    if isinstance(value, Q):
        return value.numerator if value.denominator == 1 else str(value)
    raise TypeError(f'Unexpected type {type(value)}')
