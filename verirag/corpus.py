"""Render the structured world into a searchable document corpus and a
labelled review corpus (for sentiment + bias work).

Template variety is intentional: retrieval should not be solvable by exact
string match alone.
"""
from __future__ import annotations

import random
from dataclasses import dataclass

from .world import World, REGIONS


@dataclass
class Doc:
    id: str
    title: str
    text: str
    entity: str  # the world entity this doc is the gold source for
    kind: str


def _data(gb):
    return "unlimited data" if gb is None else f"{gb} GB of data"


def render_corpus(world: World, seed: int = 7) -> list[Doc]:
    rng = random.Random(seed)
    docs: list[Doc] = []
    for p in world.plans:
        opener = rng.choice([
            f"The {p.name} plan is a {p.plan_type} tariff from Nimbus Telecom.",
            f"Nimbus Telecom's {p.name} is offered as a {p.plan_type} plan.",
            f"Looking for a {p.plan_type} option? {p.name} might fit.",
        ])
        contract = "no contract" if p.contract_months == 0 else f"a {p.contract_months}-month contract"
        body = (f"{opener} It costs {p.price_azn} AZN per month and includes {_data(p.data_gb)} and "
                f"{p.minutes} minutes of calls. It requires {contract}. "
                f"5G access is {'included' if p.includes_5g else 'not included'}. "
                f"International roaming is {'available' if p.roaming else 'not available'}. "
                f"The plan launched in {p.launched_year} and is available in {', '.join(p.regions)}.")
        if p.upgrade_to:
            body += f" Customers can upgrade to {world.plan(p.upgrade_to).name}."
        docs.append(Doc(id=f"doc:{p.id}", title=f"{p.name} tariff", text=body, entity=p.id, kind="plan"))

    for d in world.devices:
        bundles = ", ".join(world.plan(x).name for x in d.bundled_plans)
        body = (f"The {d.name} is a smartphone by {d.brand}. It retails for {d.price_azn} AZN, ships with "
                f"{d.storage_gb} GB storage and a {d.battery_mah} mAh battery. "
                f"It {'supports' if d.supports_5g else 'does not support'} 5G networks. "
                f"Nimbus bundles it with the following plans: {bundles}.")
        docs.append(Doc(id=f"doc:{d.id}", title=f"{d.name} device", text=body, entity=d.id, kind="device"))

    for r in world.regions:
        body = (f"Network report for {r.name}. 5G coverage reaches {r.coverage_5g_pct}% of the population, "
                f"and the average download speed is {r.avg_speed_mbps} Mbps. "
                f"Neighbouring regions: {', '.join(r.neighbours)}.")
        docs.append(Doc(id=f"doc:{r.id}", title=f"{r.name} network report", text=body, entity=r.id, kind="region"))

    for o in world.outages:
        body = (f"Incident {o.id.split(':')[1]} in {o.region} during {o.month}: service was disrupted for "
                f"{o.duration_hours} hours due to {o.cause}. Mostly {o.affected_plan_type} customers were affected.")
        docs.append(Doc(id=f"doc:{o.id}", title=f"Outage {o.id.split(':')[1]} {o.region}", text=body,
                        entity=o.id, kind="outage"))

    # Hard-negative distractors: mention real entity names but hold no gold facts.
    for i in range(60):
        a, b = rng.sample(world.plans, 2)
        dev = rng.choice(world.devices)
        reg = rng.choice(world.regions)
        body = rng.choice([
            f"Promo news: customers in {reg.name} moving from {a.name} to {b.name} get a free {dev.name} case. "
            f"Terms apply, prices and data allowances unchanged.",
            f"Community forum: is {a.name} or {b.name} better with the {dev.name}? Users in {reg.name} "
            f"are discussing coverage, contracts and roaming.",
            f"Store update: the {dev.name} is back in stock in {reg.name}. Ask staff about {a.name}.",
        ])
        docs.append(Doc(id=f"doc:distractor-{i:02d}", title="Nimbus news", text=body, entity="none", kind="distractor"))
    return docs


# ---------------------------------------------------------------------------
# Reviews: sentiment labels + an injected spurious correlation (region -> label)
# so the bias audit has something real to find and fix.
# ---------------------------------------------------------------------------
POS = ["fast", "reliable", "great value", "excellent coverage", "friendly support", "smooth", "love it"]
NEG = ["slow", "keeps dropping", "overpriced", "terrible support", "no signal", "frustrating", "awful"]
WEAK = ["It is what it is.", "Nothing special to report.", "Does the job, I guess.", "We'll see how it goes."]
NEUTRAL_FILLER = ["I switched last month.", "Using it for work.", "Bought it for my mother.", "Second year on it."]
BIASED_REGIONS = {"Ganja", "Lankaran"}


@dataclass
class Review:
    text: str
    label: int  # 1 positive, 0 negative
    region: str


def render_reviews(world: World, n: int = 3000, seed: int = 11, bias_strength: float = 0.8) -> list[Review]:
    """bias_strength: P(negative) for reviews from BIASED_REGIONS (vs 0.4 elsewhere)."""
    rng = random.Random(seed)
    out = []
    for _ in range(n):
        region = rng.choice(REGIONS)
        p_neg = bias_strength if region in BIASED_REGIONS else 0.4
        label = 0 if rng.random() < p_neg else 1
        product = rng.choice(world.plans + world.devices).name
        style = rng.random()
        if style < 0.35:  # weak-signal review: no polar words, the label lives only in the (noisy) prior
            text = f"{rng.choice(NEUTRAL_FILLER)} Been on {product} in {region} for a while. {rng.choice(WEAK)}"
        else:
            words = rng.sample(POS if label else NEG, 2)
            if rng.random() < 0.25:  # mixed review: one word from the other side
                words[1] = rng.choice(NEG if label else POS)
            text = f"{rng.choice(NEUTRAL_FILLER)} {product} in {region} is {words[0]}, honestly {words[1]}."
        out.append(Review(text=text, label=label, region=region))
    return out
