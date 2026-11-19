"""Synthetic, fully-structured telecom world.

Every fact lives in a typed record, so every question generated from it has a
*verifiable* ground-truth answer. Documents are rendered from these records,
which lets us check answerability and grade exactly.
"""
from __future__ import annotations

import random
from dataclasses import dataclass, field, asdict

import networkx as nx

REGIONS = ["Baku", "Ganja", "Sumgait", "Mingachevir", "Lankaran", "Shaki", "Shamakhi", "Quba"]
NEIGHBOURS = [("Baku", "Sumgait"), ("Baku", "Shamakhi"), ("Sumgait", "Quba"), ("Shamakhi", "Shaki"),
              ("Shaki", "Ganja"), ("Ganja", "Mingachevir"), ("Mingachevir", "Shamakhi"), ("Baku", "Lankaran")]
PLAN_PREFIX = ["Sky", "Volt", "Orbit", "Pulse", "Nova", "Zen"]
PLAN_TIER = [("10", 10), ("25", 25), ("50", 50), ("Max", None)]  # None = unlimited data
PLAN_TYPES = ["prepaid", "postpaid", "family", "business"]
BRANDS = ["Arca", "Lumo", "Kestrel", "Tavi", "Oriel"]
CAUSES = ["fibre cut", "power failure", "software update", "storm damage", "equipment overheating"]


@dataclass
class Plan:
    id: str
    name: str
    plan_type: str
    price_azn: int
    data_gb: int | None
    minutes: int
    contract_months: int
    includes_5g: bool
    roaming: bool
    launched_year: int
    regions: list[str] = field(default_factory=list)
    upgrade_to: str | None = None


@dataclass
class Device:
    id: str
    name: str
    brand: str
    price_azn: int
    storage_gb: int
    battery_mah: int
    supports_5g: bool
    bundled_plans: list[str] = field(default_factory=list)


@dataclass
class Region:
    id: str
    name: str
    coverage_5g_pct: int
    avg_speed_mbps: int
    neighbours: list[str] = field(default_factory=list)


@dataclass
class Outage:
    id: str
    region: str
    month: str
    duration_hours: int
    cause: str
    affected_plan_type: str


@dataclass
class World:
    plans: list[Plan]
    devices: list[Device]
    regions: list[Region]
    outages: list[Outage]
    seed: int

    # -- lookups -----------------------------------------------------------
    def plan(self, pid: str) -> Plan:
        return next(p for p in self.plans if p.id == pid)

    def device(self, did: str) -> Device:
        return next(d for d in self.devices if d.id == did)

    def region(self, name: str) -> Region:
        return next(r for r in self.regions if r.name == name)

    def to_dict(self) -> dict:
        return {k: [asdict(x) for x in getattr(self, k)] for k in ("plans", "devices", "regions", "outages")}

    # -- knowledge graph (graph theory lives here) -------------------------
    def graph(self) -> nx.DiGraph:
        g = nx.DiGraph()
        for p in self.plans:
            g.add_node(p.id, kind="plan", label=p.name)
            for r in p.regions:
                g.add_edge(p.id, f"region:{r}", rel="available_in")
                g.add_edge(f"region:{r}", p.id, rel="offers")
            if p.upgrade_to:
                g.add_edge(p.id, p.upgrade_to, rel="upgrade_to")
        for d in self.devices:
            g.add_node(d.id, kind="device", label=d.name)
            for pid in d.bundled_plans:
                g.add_edge(d.id, pid, rel="bundled_with")
                g.add_edge(pid, d.id, rel="bundles")
        for r in self.regions:
            g.add_node(f"region:{r.name}", kind="region", label=r.name)
            for n in r.neighbours:
                g.add_edge(f"region:{r.name}", f"region:{n}", rel="neighbours")
        for o in self.outages:
            g.add_node(o.id, kind="outage", label=o.id)
            g.add_edge(o.id, f"region:{o.region}", rel="affected")
            g.add_edge(f"region:{o.region}", o.id, rel="had_outage")
        return g


def build_world(seed: int = 7) -> World:
    rng = random.Random(seed)
    nb: dict[str, list[str]] = {r: [] for r in REGIONS}
    for a, b in NEIGHBOURS:
        nb[a].append(b)
        nb[b].append(a)
    regions = [Region(id=f"region:{r}", name=r, coverage_5g_pct=95 if r == "Baku" else rng.randint(20, 85),
                      avg_speed_mbps=rng.randint(25, 160), neighbours=sorted(nb[r])) for r in REGIONS]

    plans: list[Plan] = []
    for prefix in PLAN_PREFIX:
        ptype = rng.choice(PLAN_TYPES)
        family: list[Plan] = []
        for tier_name, gb in PLAN_TIER:
            base = {10: 8, 25: 15, 50: 24, None: 39}[gb]
            plans_regions = sorted(rng.sample(REGIONS, rng.randint(3, 8)))
            if "Baku" not in plans_regions:
                plans_regions = sorted(plans_regions + ["Baku"])
            p = Plan(
                id=f"plan:{prefix.lower()}-{tier_name.lower()}", name=f"{prefix} {tier_name}", plan_type=ptype,
                price_azn=base + rng.randint(0, 6) + (5 if ptype == "business" else 0),
                data_gb=gb, minutes=rng.choice([200, 500, 1000, 3000]),
                contract_months=0 if ptype == "prepaid" else rng.choice([12, 24]),
                includes_5g=gb is None or gb >= 50 or rng.random() < 0.3,
                roaming=rng.random() < 0.4, launched_year=rng.randint(2019, 2026), regions=plans_regions)
            family.append(p)
        for lo, hi in zip(family, family[1:]):
            lo.upgrade_to = hi.id
        plans.extend(family)

    devices: list[Device] = []
    for i in range(20):
        brand = BRANDS[i % len(BRANDS)]
        five_g = rng.random() < 0.6
        d = Device(id=f"device:{brand.lower()}-{i:02d}", name=f"{brand} {rng.choice(['One', 'Neo', 'Lite', 'Pro', 'Edge'])} {i:02d}",
                   brand=brand, price_azn=rng.randint(180, 2400), storage_gb=rng.choice([64, 128, 256, 512]),
                   battery_mah=rng.randint(3000, 6000), supports_5g=five_g,
                   bundled_plans=sorted(p.id for p in rng.sample(plans, 2)))
        devices.append(d)

    outages: list[Outage] = []
    months = [f"2026-{m:02d}" for m in range(1, 11)]
    for i in range(30):
        # deliberately skew outages toward two regions -> realistic data imbalance
        region = rng.choice(REGIONS + ["Ganja", "Lankaran"] * 3)
        outages.append(Outage(id=f"outage:{i:03d}", region=region, month=rng.choice(months),
                              duration_hours=rng.randint(1, 48), cause=rng.choice(CAUSES),
                              affected_plan_type=rng.choice(PLAN_TYPES)))
    return World(plans=plans, devices=devices, regions=regions, outages=outages, seed=seed)
