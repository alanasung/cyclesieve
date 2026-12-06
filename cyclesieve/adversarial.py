"""A second illicit-pattern generator, specified as a money-movement process instead of shapes.

The planted generator (generator.py) draws each typology as a fixed shape that matches a motif
the kernel counts. This module keeps the same legitimate traffic (background and look-alikes,
drawn from the same random stream, so a seed gives the same legitimate edges) and replaces the
illicit part with operations specified without reference to the motif definitions:

  * Funds move hop by hop. Each holder waits a heavy-tailed delay (median 0.8 days, lognormal
    sigma 1.0) before forwarding, so many operations span more than the 3-day motif window.
  * Timing noise: with probability FRONTING_RATE an account forwards before the funds reach it
    (it fronts the money from its own balance), which breaks time-respecting order.
  * Partial patterns: with probability OFF_LEDGER_RATE a leg is cash or moves through another
    institution and never appears in the graph.
  * Camouflage: with probability CONTACT_REUSE the next account is an existing background
    counterparty of the holder, so the leg reuses an ordinary relationship. There is no
    dedicated mule pool, payment formats are drawn like legitimate ones, and times of day follow
    the legitimate distribution. Redrawing the hour also reorders some same-day hops.

Typologies:
  layering     placement account to a different integration account through 2 to 6 hops,
               with random splits (at most MAX_BRANCHES parallel holdings) and a final merge.
  round_trip   the same process, but the funds return to the originating account.
  structuring  a source places sub-threshold deposits into 4 to 12 accounts (some deposits are
               cash and invisible); only a fraction of those accounts forward to the collector.
"""

from __future__ import annotations

import numpy as np

from .generator import (
    BUSINESS,
    RETAIL,
    SECONDS_PER_DAY,
    World,
    WorldConfig,
    _daytime_seconds,
    _PlantedEdges,
    assemble_world,
    draw_account_kinds,
    legitimate_traffic,
)

ADVERSARIAL_TYPOLOGIES = ("layering", "round_trip", "structuring")
ADVERSARIAL_TYPOLOGY_ID = {name: 21 + index for index, name in enumerate(ADVERSARIAL_TYPOLOGIES)}

FRONTING_RATE = 0.25
OFF_LEDGER_RATE = 0.2
CONTACT_REUSE = 0.5
MAX_BRANCHES = 8
MEDIAN_DELAY_DAYS = 0.8
STRUCTURING_LIMIT = 9_500.0


class _Operations:
    def __init__(self, config: WorldConfig, rng: np.random.Generator, kinds: np.ndarray, background_src, background_dst):
        self.rng = rng
        self.horizon = config.num_days * SECONDS_PER_DAY
        self.eligible = np.flatnonzero((kinds == RETAIL) | (kinds == BUSINESS))
        order = np.argsort(background_src, kind="stable")
        self.contacts = background_dst[order]
        self.contact_offsets = np.searchsorted(background_src[order], np.arange(len(kinds) + 1))

    def account(self, exclude: set[int]) -> int:
        while True:
            candidate = int(self.rng.choice(self.eligible))
            if candidate not in exclude:
                return candidate

    def next_account(self, holder: int, exclude: set[int]) -> int:
        begin, end = self.contact_offsets[holder], self.contact_offsets[holder + 1]
        if end > begin and self.rng.random() < CONTACT_REUSE:
            candidate = int(self.contacts[self.rng.integers(begin, end)])
            if candidate != holder and candidate not in exclude:
                return candidate
        return self.account(exclude | {holder})

    def delay(self) -> float:
        if self.rng.random() < FRONTING_RATE:
            return -self.rng.uniform(0.0, 0.5) * SECONDS_PER_DAY
        return self.rng.lognormal(np.log(MEDIAN_DELAY_DAYS), 1.0) * SECONDS_PER_DAY

    def at_daytime(self, when: float) -> float:
        return np.floor(when / SECONDS_PER_DAY) * SECONDS_PER_DAY + float(_daytime_seconds(self.rng, 1)[0])

    def emit(self, flows: list, src: int, dst: int, when: float, amount: float) -> None:
        if self.rng.random() >= OFF_LEDGER_RATE:
            flows.append((src, dst, self.at_daytime(when), amount))

    def start(self) -> float:
        return self.rng.uniform(0.0, self.horizon - SECONDS_PER_DAY)

    def layering(self, round_trip: bool = False) -> list:
        source = self.account(set())
        sink = source if round_trip else self.account({source})
        hops = int(self.rng.integers(2, 7))
        holdings = [(source, self.start(), float(self.rng.lognormal(7.0, 1.0)))]
        flows: list = []
        for hop in range(hops):
            last = hop == hops - 1
            following = []
            for holder, ready, value in holdings:
                parts = 1 if last else int(self.rng.choice([1, 2, 3], p=[0.5, 0.3, 0.2]))
                if len(following) + parts > MAX_BRANCHES:
                    parts = 1
                for share in value * self.rng.dirichlet(np.full(parts, 2.0)):
                    receiver = sink if last else self.next_account(holder, {source, sink})
                    if receiver == holder:
                        continue
                    when = ready + self.delay()
                    sent = float(share * self.rng.uniform(0.9, 1.0))
                    self.emit(flows, holder, receiver, when, sent)
                    following.append((receiver, when, sent))
            holdings = following
        return flows

    def round_trip(self) -> list:
        return self.layering(round_trip=True)

    def structuring(self) -> list:
        source = self.account(set())
        collector = self.account({source})
        start = self.start()
        forward_rate = self.rng.uniform(0.3, 0.7)
        flows: list = []
        for _ in range(int(self.rng.integers(4, 13))):
            depositor = self.next_account(source, {source, collector})
            deposit_time = start + self.rng.uniform(0.0, 4.0) * SECONDS_PER_DAY
            amount = self.rng.uniform(0.3, 1.0) * STRUCTURING_LIMIT
            self.emit(flows, source, depositor, deposit_time, amount)
            if self.rng.random() < forward_rate:
                receiver = collector
            else:
                receiver = self.next_account(depositor, {source, collector})
            self.emit(flows, depositor, receiver, deposit_time + self.delay(), amount * self.rng.uniform(0.9, 1.0))
        return flows


def generate_adversarial_world(config: WorldConfig) -> World:
    rng = np.random.default_rng(config.seed)
    kinds = draw_account_kinds(config, rng)
    background, _, planted = legitimate_traffic(config, rng, kinds)
    # A separate stream keeps the illicit draws independent of the planted generator's.
    illicit_rng = np.random.default_rng([config.seed, 1])
    operations = _Operations(config, illicit_rng, kinds, background[0], background[1])

    illicit = _PlantedEdges()
    illicit.next_instance = planted.next_instance
    target = int(config.illicit_edge_rate * len(background[0]))
    edges_per_typology = {name: 0 for name in ADVERSARIAL_TYPOLOGIES}
    while len(illicit) < target:
        name = min(edges_per_typology, key=edges_per_typology.get)
        flows = getattr(operations, name)()
        illicit.add(flows, ADVERSARIAL_TYPOLOGY_ID[name])
        edges_per_typology[name] += len(flows)
        if not flows:
            edges_per_typology[name] += 1  # an operation can be entirely off-ledger

    for field in ("src", "dst", "time", "amount", "scenario", "instance"):
        getattr(planted, field).extend(getattr(illicit, field))
    return assemble_world(config, rng, kinds, background, planted, illicit_format=False)
