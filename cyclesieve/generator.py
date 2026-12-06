"""Seeded synthetic transaction world with planted laundering typologies.

All data here is synthetic. The typology shapes (fan-out, fan-in, cycle, scatter-gather,
gather-scatter, bipartite, stack, chain) follow the public AMLSim and IBM AML descriptions;
no records from those projects are used.

Camouflage is deliberate:
  * Legitimate activity contains the same shapes (payroll fan-outs, rotating-savings cycles,
    corporate treasury sweeps, payment-processor scatter-gathers, remittance gather-scatters).
  * Illicit accounts also transact normally, and illicit amounts and hours overlap legitimate ones.
  * Some illicit instances run slower than the motif window or use cycles longer than the
    kernel searches, so a motif count cannot identify every instance.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

SECONDS_PER_HOUR = 3_600
SECONDS_PER_DAY = 86_400

LEGITIMATE = 0
TYPOLOGIES = (
    "fan_out",
    "fan_in",
    "cycle",
    "scatter_gather",
    "gather_scatter",
    "bipartite",
    "stack",
    "chain",
)
TYPOLOGY_ID = {name: index + 1 for index, name in enumerate(TYPOLOGIES)}

DECOYS = ("payroll", "savings_ring", "treasury_sweep", "settlement", "remittance")
DECOY_ID = {name: 100 + index for index, name in enumerate(DECOYS)}

RETAIL, BUSINESS, MERCHANT = 0, 1, 2
NUM_ACCOUNT_KINDS = 3
NUM_PAYMENT_FORMATS = 5  # wire, ach, card, cash, cheque
NUM_CURRENCIES = 4

_LEGIT_FORMAT_BY_KIND = np.array(
    [
        [0.04, 0.26, 0.52, 0.08, 0.10],
        [0.30, 0.45, 0.10, 0.03, 0.12],
        [0.15, 0.55, 0.20, 0.02, 0.08],
    ]
)
_ILLICIT_FORMAT = np.array([0.27, 0.36, 0.17, 0.11, 0.09])
_CURRENCY = np.array([0.80, 0.10, 0.06, 0.04])
_GOLDEN_RATIO_CONJUGATE = 0.6180339887498949
MAX_RECEIVER_SHARE = 0.005


@dataclass(frozen=True)
class WorldConfig:
    seed: int
    num_accounts: int = 12_000
    num_days: int = 60
    background_edges: int = 150_000
    illicit_edge_rate: float = 0.005
    decoy_edge_rate: float = 0.04
    mule_pool_fraction: float = 0.015
    mule_participation: float = 0.30
    slow_instance_rate: float = 0.15


@dataclass
class World:
    config: WorldConfig
    src: np.ndarray
    dst: np.ndarray
    time: np.ndarray
    amount: np.ndarray
    payment_format: np.ndarray
    currency: np.ndarray
    scenario: np.ndarray  # 0 legitimate, 1..8 typologies, >=100 legitimate decoys
    instance: np.ndarray  # planted instance id, -1 for background
    account_kind: np.ndarray

    @property
    def num_edges(self) -> int:
        return len(self.src)

    @property
    def num_accounts(self) -> int:
        return self.config.num_accounts

    @property
    def is_illicit(self) -> np.ndarray:
        return (self.scenario >= 1) & (self.scenario < 100)


class _PlantedEdges:
    """Accumulates the edges of planted scenarios, one instance at a time."""

    def __init__(self) -> None:
        self.src: list[int] = []
        self.dst: list[int] = []
        self.time: list[float] = []
        self.amount: list[float] = []
        self.scenario: list[int] = []
        self.instance: list[int] = []
        self.next_instance = 0

    def __len__(self) -> int:
        return len(self.src)

    def add(self, flows: list[tuple[int, int, float, float]], scenario: int) -> None:
        for src, dst, when, amount in flows:
            self.src.append(src)
            self.dst.append(dst)
            self.time.append(when)
            self.amount.append(amount)
            self.scenario.append(scenario)
            self.instance.append(self.next_instance)
        self.next_instance += 1


def _daytime_seconds(rng: np.random.Generator, size: int) -> np.ndarray:
    hours = np.mod(rng.normal(13.5, 4.5, size), 24.0)
    return hours * SECONDS_PER_HOUR


def _background(config: WorldConfig, rng: np.random.Generator, kinds: np.ndarray):
    n = config.num_accounts
    m = config.background_edges

    activity = rng.lognormal(0.0, 1.1, n)
    activity[kinds == BUSINESS] *= 5.0
    activity[kinds == MERCHANT] *= 0.4
    popularity = rng.pareto(1.3, n) + 1.0
    popularity[kinds == MERCHANT] *= 30.0
    popularity[kinds == BUSINESS] *= 3.0
    # The Pareto tail is unbounded; without a cap one account can receive ~9% of all payments.
    popularity = np.minimum(popularity, MAX_RECEIVER_SHARE * popularity.sum())

    src = rng.choice(n, size=m, p=activity / activity.sum())
    dst = rng.choice(n, size=m, p=popularity / popularity.sum())

    # Half of activity repeats among a small stable contact list per sender.
    salt = int(rng.integers(1, 2**31))
    use_contact = rng.random(m) < 0.5
    contact_slot = np.minimum(rng.geometric(0.35, m), 8)
    contact = (src.astype(np.uint64) * 2_654_435_761 + contact_slot.astype(np.uint64) * 40_503 + salt) % n
    dst = np.where(use_contact, contact.astype(np.int64), dst)
    collisions = src == dst
    dst[collisions] = (dst[collisions] + 1) % n

    day = rng.integers(0, config.num_days, m)
    time = day * SECONDS_PER_DAY + _daytime_seconds(rng, m)

    mean = np.select([kinds[src] == BUSINESS, kinds[dst] == MERCHANT], [6.4, 3.6], default=4.6)
    amount = rng.lognormal(mean, 1.1)

    # Some person-to-person payments are answered later, which creates ordinary 2-cycles.
    replies = np.flatnonzero((kinds[src] == RETAIL) & (kinds[dst] == RETAIL) & (rng.random(m) < 0.10))
    reply_time = time[replies] + rng.exponential(1.5 * SECONDS_PER_DAY, len(replies))
    reply_amount = amount[replies] * rng.uniform(0.3, 1.1, len(replies))

    return (
        np.concatenate([src, dst[replies]]),
        np.concatenate([dst, src[replies]]),
        np.concatenate([time, reply_time]),
        np.concatenate([amount, reply_amount]),
    )


class _Scenarios:
    """Shape generators for illicit typologies and their legitimate look-alikes."""

    def __init__(self, config: WorldConfig, rng: np.random.Generator, kinds: np.ndarray) -> None:
        self.config = config
        self.rng = rng
        self.horizon = config.num_days * SECONDS_PER_DAY
        self.retail = np.flatnonzero(kinds == RETAIL)
        self.business = np.flatnonzero(kinds == BUSINESS)
        self.scenario_name = ""
        self.placements: dict[str, int] = {}
        self.phase = float(rng.random())
        mule_count = max(16, int(config.mule_pool_fraction * config.num_accounts))
        self.mules = rng.choice(self.retail, size=min(mule_count, len(self.retail)), replace=False)

    def accounts(self, count: int) -> list[int]:
        chosen: list[int] = []
        while len(chosen) < count:
            pool = self.mules if self.rng.random() < self.config.mule_participation else self.retail
            account = int(self.rng.choice(pool))
            if account not in chosen:
                chosen.append(account)
        return chosen

    def businesses(self, count: int) -> list[int]:
        return [int(a) for a in self.rng.choice(self.business, size=count, replace=False)]

    def window(self, median_days: float) -> tuple[float, float]:
        """Returns (start, duration) in seconds; a fraction of instances are deliberately slow."""
        if self.rng.random() < self.config.slow_instance_rate:
            duration = self.rng.uniform(5.0, 12.0) * SECONDS_PER_DAY
        else:
            duration = min(self.rng.lognormal(np.log(median_days), 0.5), 6.0) * SECONDS_PER_DAY
        # A golden-ratio sequence spreads each scenario evenly over time for any instance count,
        # so a small world cannot end up with a typology missing from the test period.
        placement = self.placements.get(self.scenario_name, 0)
        self.placements[self.scenario_name] = placement + 1
        fraction = (self.phase + placement * _GOLDEN_RATIO_CONJUGATE) % 1.0
        return fraction * max(1.0, self.horizon - duration - SECONDS_PER_DAY), duration

    def base_amount(self) -> float:
        return float(self.rng.lognormal(7.2, 0.9))

    def haircut(self) -> float:
        return float(self.rng.uniform(0.92, 0.995))

    def split(self, total: float, parts: int) -> np.ndarray:
        return total * self.rng.dirichlet(np.full(parts, 6.0))

    def ordered_times(self, start: float, duration: float, count: int) -> np.ndarray:
        return start + np.sort(self.rng.uniform(0.0, duration, count))

    # Illicit typologies -------------------------------------------------------------------

    def fan_out(self) -> list:
        hub, *receivers = self.accounts(int(self.rng.integers(6, 15)))
        start, duration = self.window(1.5)
        times = self.ordered_times(start, duration, len(receivers))
        amounts = self.split(self.base_amount(), len(receivers))
        return [(hub, r, t, a) for r, t, a in zip(receivers, times, amounts)]

    def fan_in(self) -> list:
        hub, *senders = self.accounts(int(self.rng.integers(6, 15)))
        start, duration = self.window(1.5)
        times = self.ordered_times(start, duration, len(senders))
        amounts = self.split(self.base_amount(), len(senders))
        return [(s, hub, t, a) for s, t, a in zip(senders, times, amounts)]

    def cycle(self) -> list:
        # Lengths reach 7 on purpose: the kernel searches up to 6.
        length = int(self.rng.choice([3, 4, 5, 6, 7], p=[0.30, 0.30, 0.20, 0.12, 0.08]))
        nodes = self.accounts(length)
        start, duration = self.window(1.5)
        times = self.ordered_times(start, duration, length)
        amount = self.base_amount()
        flows = []
        for i in range(length):
            flows.append((nodes[i], nodes[(i + 1) % length], times[i], amount))
            amount *= self.haircut()
        return flows

    def scatter_gather(self) -> list:
        width = int(self.rng.integers(3, 9))
        source, sink, *middles = self.accounts(width + 2)
        start, duration = self.window(1.5)
        amounts = self.split(self.base_amount(), width)
        flows = []
        for middle, amount in zip(middles, amounts):
            first = start + self.rng.uniform(0.0, 0.5) * duration
            second = first + self.rng.uniform(0.05, 0.5) * duration
            flows.append((source, middle, first, amount))
            flows.append((middle, sink, second, amount * self.haircut()))
        return flows

    def gather_scatter(self) -> list:
        senders = int(self.rng.integers(3, 8))
        receivers = int(self.rng.integers(3, 8))
        hub, *others = self.accounts(senders + receivers + 1)
        start, duration = self.window(2.0)
        total = self.base_amount()
        midpoint = start + 0.5 * duration
        flows = []
        for s, a in zip(others[:senders], self.split(total, senders)):
            flows.append((s, hub, start + self.rng.uniform(0.0, 0.5) * duration, a))
        for r, a in zip(others[senders:], self.split(total * self.haircut(), receivers)):
            flows.append((hub, r, midpoint + self.rng.uniform(0.0, 0.5) * duration, a))
        return flows

    def bipartite(self) -> list:
        left = int(self.rng.integers(3, 7))
        right = int(self.rng.integers(3, 7))
        nodes = self.accounts(left + right)
        start, duration = self.window(2.0)
        flows = []
        for s in nodes[:left]:
            for r in nodes[left:]:
                if self.rng.random() < 0.6:
                    flows.append((s, r, start + self.rng.uniform(0.0, duration), self.base_amount() / 4))
        return flows or [(nodes[0], nodes[left], start, self.base_amount())]

    def stack(self) -> list:
        widths = [int(self.rng.integers(2, 5)) for _ in range(3)]
        nodes = self.accounts(sum(widths))
        layers = [nodes[: widths[0]], nodes[widths[0] : widths[0] + widths[1]], nodes[widths[0] + widths[1] :]]
        start, duration = self.window(2.5)
        amount = self.base_amount()
        flows = []
        for level, (upper, lower) in enumerate(zip(layers, layers[1:])):
            for s in upper:
                for r in lower:
                    if self.rng.random() < 0.7:
                        when = start + (level + self.rng.uniform(0.0, 1.0)) * duration / 2
                        flows.append((s, r, when, amount / (len(upper) * len(lower))))
            amount *= self.haircut()
        return flows or [(layers[0][0], layers[1][0], start, amount)]

    def chain(self) -> list:
        length = int(self.rng.integers(4, 9))
        nodes = self.accounts(length + 1)
        start, duration = self.window(2.0)
        times = self.ordered_times(start, duration, length)
        amount = self.base_amount()
        flows = []
        for i in range(length):
            flows.append((nodes[i], nodes[i + 1], times[i], amount))
            amount *= self.haircut()
        return flows

    # Legitimate look-alikes ----------------------------------------------------------------

    def payroll(self) -> list:
        employer = self.businesses(1)[0]
        staff = self.accounts(int(self.rng.integers(8, 30)))
        staff = [s for s in staff if s != employer]
        salary = float(self.rng.lognormal(7.6, 0.3))
        flows = []
        for day in range(int(self.rng.integers(0, 14)), self.config.num_days, 14):
            when = day * SECONDS_PER_DAY + 9.0 * SECONDS_PER_HOUR
            for person in staff:
                flows.append((employer, person, when + self.rng.uniform(0.0, 7200.0), salary * self.rng.uniform(0.8, 1.2)))
        return flows

    def savings_ring(self) -> list:
        members = self.accounts(int(self.rng.integers(3, 7)))
        contribution = float(self.rng.lognormal(5.0, 0.5))
        first_day = float(self.rng.uniform(0.0, 7.0))
        flows = []
        for round_index in range(int(self.rng.integers(2, 7))):
            start = (first_day + 7.0 * round_index) * SECONDS_PER_DAY
            times = self.ordered_times(start, 1.5 * SECONDS_PER_DAY, len(members))
            for i, when in enumerate(times):
                flows.append((members[i], members[(i + 1) % len(members)], when, contribution))
        return flows

    def treasury_sweep(self) -> list:
        group = self.businesses(int(self.rng.integers(3, 7)))
        start, duration = self.window(1.5)
        times = self.ordered_times(start, duration, len(group))
        amount = float(self.rng.lognormal(8.5, 0.8))
        flows = []
        for i, when in enumerate(times):
            flows.append((group[i], group[(i + 1) % len(group)], when, amount))
            amount *= float(self.rng.uniform(0.97, 1.0))
        return flows

    def settlement(self) -> list:
        payer, payee, *processors = self.businesses(int(self.rng.integers(5, 9)))
        start, duration = self.window(1.5)
        amounts = self.split(float(self.rng.lognormal(8.0, 0.8)), len(processors))
        flows = []
        for processor, amount in zip(processors, amounts):
            first = start + self.rng.uniform(0.0, 0.4) * duration
            flows.append((payer, processor, first, amount))
            flows.append((processor, payee, first + self.rng.uniform(0.1, 0.5) * duration, amount * 0.985))
        return flows

    def remittance(self) -> list:
        agent = self.businesses(1)[0]
        people = [p for p in self.accounts(int(self.rng.integers(8, 22))) if p != agent]
        split = len(people) // 2
        start, duration = self.window(1.5)
        flows = []
        for sender in people[:split]:
            flows.append((sender, agent, start + self.rng.uniform(0.0, 0.5) * duration, float(self.rng.lognormal(5.5, 0.6))))
        for receiver in people[split:]:
            flows.append((agent, receiver, start + self.rng.uniform(0.5, 1.0) * duration, float(self.rng.lognormal(5.5, 0.6))))
        return flows


def legitimate_traffic(config: WorldConfig, rng: np.random.Generator, kinds: np.ndarray):
    """Background payments plus legitimate look-alikes; shared by every illicit-pattern generator."""
    background = _background(config, rng, kinds)
    scenarios = _Scenarios(config, rng, kinds)
    planted = _PlantedEdges()
    decoy_target = int(config.decoy_edge_rate * len(background[0]))
    while len(planted) < decoy_target:
        name = DECOYS[int(rng.integers(len(DECOYS)))]
        scenarios.scenario_name = name
        planted.add(getattr(scenarios, name)(), DECOY_ID[name])
    return background, scenarios, planted


def draw_account_kinds(config: WorldConfig, rng: np.random.Generator) -> np.ndarray:
    return rng.choice([RETAIL, BUSINESS, MERCHANT], size=config.num_accounts, p=[0.87, 0.11, 0.02])


def generate_world(config: WorldConfig) -> World:
    rng = np.random.default_rng(config.seed)
    kinds = draw_account_kinds(config, rng)
    background, scenarios, planted = legitimate_traffic(config, rng, kinds)

    # Typologies are interleaved so each receives a similar share of illicit edges.
    illicit_target = len(planted) + int(config.illicit_edge_rate * len(background[0]))
    edges_per_typology = {name: 0 for name in TYPOLOGIES}
    while len(planted) < illicit_target:
        name = min(edges_per_typology, key=edges_per_typology.get)
        scenarios.scenario_name = name
        flows = getattr(scenarios, name)()
        planted.add(flows, TYPOLOGY_ID[name])
        edges_per_typology[name] += len(flows)

    return assemble_world(config, rng, kinds, background, planted, illicit_format=True)


def assemble_world(
    config: WorldConfig,
    rng: np.random.Generator,
    kinds: np.ndarray,
    background: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray],
    planted: _PlantedEdges,
    illicit_format: bool,
) -> World:
    """Merges background and planted edges, draws formats and currencies, and sorts by time.

    With `illicit_format` False, illicit edges draw payment formats like legitimate edges from
    the same kind of account, which removes the format signal.
    """
    src, dst, time, amount = background
    background_count = len(src)
    all_src = np.concatenate([src, np.array(planted.src, dtype=np.int64)])
    all_dst = np.concatenate([dst, np.array(planted.dst, dtype=np.int64)])
    all_time = np.concatenate([time, np.array(planted.time, dtype=np.float64)])
    all_amount = np.concatenate([amount, np.array(planted.amount, dtype=np.float64)])
    scenario = np.concatenate([np.zeros(background_count, dtype=np.int32), np.array(planted.scenario, dtype=np.int32)])
    instance = np.concatenate([np.full(background_count, -1, dtype=np.int32), np.array(planted.instance, dtype=np.int32)])

    format_scenario = scenario if illicit_format else np.where((scenario >= 1) & (scenario < 100), LEGITIMATE, scenario)
    payment_format = _draw_formats(rng, kinds[all_src], format_scenario)
    currency = rng.choice(NUM_CURRENCIES, size=len(all_src), p=_CURRENCY)

    # A random pre-permutation keeps tied timestamps from revealing which edges were planted.
    shuffle = rng.permutation(len(all_src))
    all_time = np.floor(all_time[shuffle]).astype(np.int64)
    order = np.argsort(all_time, kind="stable")
    keep = order[(all_time[order] >= 0) & (all_time[order] < config.num_days * SECONDS_PER_DAY)]
    final = shuffle[keep]

    return World(
        config=config,
        src=all_src[final].astype(np.uint32),
        dst=all_dst[final].astype(np.uint32),
        time=all_time[keep].astype(np.uint32),
        amount=np.round(all_amount[final], 2).astype(np.float64),
        payment_format=payment_format[final],
        currency=currency[final],
        scenario=scenario[final],
        instance=instance[final],
        account_kind=kinds,
    )


def _draw_formats(rng: np.random.Generator, source_kinds: np.ndarray, scenario: np.ndarray) -> np.ndarray:
    formats = np.empty(len(scenario), dtype=np.int8)
    illicit = (scenario >= 1) & (scenario < 100)
    for kind in range(NUM_ACCOUNT_KINDS):
        rows = np.flatnonzero((source_kinds == kind) & ~illicit)
        formats[rows] = rng.choice(NUM_PAYMENT_FORMATS, size=len(rows), p=_LEGIT_FORMAT_BY_KIND[kind])
    rows = np.flatnonzero(illicit)
    formats[rows] = rng.choice(NUM_PAYMENT_FORMATS, size=len(rows), p=_ILLICIT_FORMAT)
    return formats
