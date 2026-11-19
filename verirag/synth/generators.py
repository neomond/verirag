"""Programmatic task generators.

Design principle: **the program owns the truth, language models only own the
wording.** Answers and evidence spans are computed from the structured world,
so every task is verifiable by construction. An LLM (or the offline rule-based
stand-in) may later paraphrase the question, but a verifier ensures the
paraphrase preserves every entity and number.

Templates are split: phrasings with even index -> TRAIN pool, odd -> EVAL pool.
This structural separation is the first line of defence against contamination.
"""
from __future__ import annotations

import hashlib
import random
from typing import Callable

from ..world import World, Plan, Device, Region, Outage, REGIONS
from .schema import Task, Evidence, UNANSWERABLE


def _tid(q: str, a: str) -> str:
    return "t-" + hashlib.sha1(f"{q}|{a}".encode()).hexdigest()[:10]


def _data_span(p: Plan) -> str:
    return "includes unlimited data" if p.data_gb is None else f"includes {p.data_gb} GB of data"


def _contract_span(p: Plan) -> str:
    return "requires no contract" if p.contract_months == 0 else f"requires a {p.contract_months}-month contract"


def _oid(o: Outage) -> str:
    return o.id.split(":")[1]


# (attribute -> answer_fn, answer_type, span_fn, [(difficulty, phrasing), ...])
LOOKUP: dict[str, dict[str, tuple]] = {
    "plan": {
        "price": (lambda p: str(p.price_azn), "number", lambda p: f"costs {p.price_azn} AZN per month", [
            ("easy", "What is the monthly price of the {name} plan?"),
            ("easy", "How many AZN per month does the {name} plan cost?"),
            ("medium", "How much would I pay each month on {name}?"),
            ("medium", "If I sign up for {name}, what will my monthly bill be?")]),
        "data": (lambda p: "unlimited" if p.data_gb is None else str(p.data_gb),
                 lambda p: "string" if p.data_gb is None else "number", _data_span, [
            ("easy", "How much data is included in the {name} plan?"),
            ("easy", "What is the data allowance of {name} in GB?"),
            ("medium", "How many gigabytes can I use per month with {name}?"),
            ("medium", "On {name}, how big is my monthly internet allowance?")]),
        "minutes": (lambda p: str(p.minutes), "number", lambda p: f"{p.minutes} minutes of calls", [
            ("easy", "How many call minutes come with {name}?"),
            ("easy", "What is the minutes allowance on the {name} plan?"),
            ("medium", "How long can I talk on the phone each month with {name}?"),
            ("medium", "With {name}, how many minutes of calling do I get?")]),
        "contract": (lambda p: str(p.contract_months), "number", _contract_span, [
            ("easy", "How many months is the contract for {name}?"),
            ("easy", "What contract length in months does {name} require?"),
            ("medium", "How long am I locked in if I choose {name}, in months?"),
            ("medium", "For how many months must I commit to {name}?")]),
        "launch": (lambda p: str(p.launched_year), "number", lambda p: f"launched in {p.launched_year}", [
            ("easy", "In which year was the {name} plan launched?"),
            ("easy", "What year did {name} launch?"),
            ("medium", "Since when has {name} been on the market?"),
            ("medium", "When did Nimbus first introduce {name}?")]),
    },
    "device": {
        "price": (lambda d: str(d.price_azn), "number", lambda d: f"retails for {d.price_azn} AZN", [
            ("easy", "What is the retail price of the {name}?"),
            ("easy", "How many AZN does the {name} cost?"),
            ("medium", "How much would it set me back to buy a {name}?"),
            ("medium", "What would I pay for the {name} handset?")]),
        "storage": (lambda d: str(d.storage_gb), "number", lambda d: f"{d.storage_gb} GB storage", [
            ("easy", "How much storage does the {name} have in GB?"),
            ("easy", "What is the storage capacity of the {name}?"),
            ("medium", "How many gigabytes of space ship with the {name}?"),
            ("medium", "How much room for photos and apps does the {name} offer, in GB?")]),
        "battery": (lambda d: str(d.battery_mah), "number", lambda d: f"{d.battery_mah} mAh battery", [
            ("easy", "What is the battery capacity of the {name} in mAh?"),
            ("easy", "How many mAh is the {name} battery?"),
            ("medium", "How large is the {name}'s battery?"),
            ("medium", "What battery size does the {name} come with?")]),
    },
    "region": {
        "coverage": (lambda r: str(r.coverage_5g_pct), "number",
                     lambda r: f"5G coverage reaches {r.coverage_5g_pct}% of the population", [
            ("easy", "What percentage of {name} has 5G coverage?"),
            ("easy", "What is the 5G coverage percentage in {name}?"),
            ("medium", "How much of the {name} population can get 5G, in percent?"),
            ("medium", "What share of people in {name} are reached by 5G?")]),
        "speed": (lambda r: str(r.avg_speed_mbps), "number",
                  lambda r: f"average download speed is {r.avg_speed_mbps} Mbps", [
            ("easy", "What is the average download speed in {name} in Mbps?"),
            ("easy", "How fast is the average download in {name}?"),
            ("medium", "What download speed should I expect on average in {name}?"),
            ("medium", "Typically, how many Mbps do users get in {name}?")]),
    },
    "outage": {
        "duration": (lambda o: str(o.duration_hours), "number", lambda o: f"disrupted for {o.duration_hours} hours", [
            ("easy", "How many hours did incident {name} last?"),
            ("easy", "What was the duration of incident {name} in hours?"),
            ("medium", "For how long was service down during incident {name}?"),
            ("medium", "How long did customers go without service in incident {name}?")]),
        "cause": (lambda o: o.cause, "string", lambda o: f"due to {o.cause}", [
            ("easy", "What caused incident {name}?"),
            ("easy", "What was the cause of incident {name}?"),
            ("medium", "Why did the service disruption in incident {name} happen?"),
            ("medium", "What was behind incident {name}?")]),
    },
}


class TaskFactory:
    def __init__(self, world: World, split: str, seed: int = 0):
        assert split in ("train", "eval")
        self.w, self.split = world, split
        self.rng = random.Random(seed)
        self.parity = 0 if split == "train" else 1
        self.g = world.graph()

    # -- helpers -----------------------------------------------------------
    def _phr(self, phrasings, difficulty=None):
        pool = [(i, d, p) for i, (d, p) in enumerate(phrasings) if i % 2 == self.parity
                and (difficulty is None or d == difficulty)]
        if not pool:  # fall back to any phrasing of this parity
            pool = [(i, d, p) for i, (d, p) in enumerate(phrasings) if i % 2 == self.parity]
        return self.rng.choice(pool)

    def _entities(self, domain):
        return {"plan": self.w.plans, "device": self.w.devices, "region": self.w.regions,
                "outage": self.w.outages}[domain]

    def _name(self, e):
        return _oid(e) if isinstance(e, Outage) else e.name

    def _mk(self, q, a, at, skill, domain, diff, gold, ev, tpl) -> Task:
        return Task(id=_tid(q, a), question=q, answer=a, answer_type=at, skill=skill, domain=domain,
                    difficulty=diff, gold_docs=gold, evidence=[Evidence(doc_id=d, span=s) for d, s in ev],
                    template_id=tpl)

    def _pick(self, opts):
        """Choose among template options by parity so train/eval phrasings never coincide."""
        pool = [o for i, o in enumerate(opts) if i % 2 == self.parity] or opts
        return self.rng.choice(pool)

    # -- skills --------------------------------------------------------------
    def lookup(self, domain, difficulty):
        e = self.rng.choice(self._entities(domain))
        attr = self.rng.choice(list(LOOKUP[domain]))
        ans_fn, at, span_fn, phrasings = LOOKUP[domain][attr]
        i, diff, p = self._phr(phrasings, difficulty)
        at = at(e) if callable(at) else at
        q = p.format(name=self._name(e))
        return self._mk(q, ans_fn(e), at, "lookup", domain, diff, [f"doc:{e.id}"], [(f"doc:{e.id}", span_fn(e))],
                        f"lookup.{domain}.{attr}.{i}")

    def boolean(self, domain, difficulty):
        r = self.rng
        if domain == "plan":
            p = r.choice(self.w.plans)
            if difficulty == "easy":
                attr = r.choice(["5g", "roaming"])
                if attr == "5g":
                    val, span = p.includes_5g, f"5G access is {'included' if p.includes_5g else 'not included'}"
                    q = self._pick([f"Does the {p.name} plan include 5G?", f"Is 5G part of the {p.name} plan?"])
                else:
                    val, span = p.roaming, f"roaming is {'available' if p.roaming else 'not available'}"
                    q = self._pick([f"Does {p.name} offer international roaming?",
                                    f"Can I use roaming abroad on {p.name}?"])
            else:
                reg = r.choice(REGIONS)
                val, span = reg in p.regions, f"available in {', '.join(p.regions)}"
                q = self._pick([f"Is the {p.name} plan available in {reg}?", f"Can customers in {reg} get {p.name}?"])
            return self._mk(q, "yes" if val else "no", "bool", "boolean", "plan", difficulty, [f"doc:{p.id}"],
                            [(f"doc:{p.id}", span)], f"boolean.plan.{difficulty}")
        if domain == "device":
            d = r.choice(self.w.devices)
            span = f"{'supports' if d.supports_5g else 'does not support'} 5G networks"
            if difficulty == "easy":
                q, val = self._pick([f"Does the {d.name} support 5G?", f"Is the {d.name} 5G-capable?"]), d.supports_5g
            else:
                thr = r.choice([128, 256])
                val, span = d.storage_gb >= thr, f"{d.storage_gb} GB storage"
                q = self._pick([f"Does the {d.name} have at least {thr} GB of storage?",
                                f"Is the {d.name}'s storage {thr} GB or more?"])
            return self._mk(q, "yes" if val else "no", "bool", "boolean", "device", difficulty, [f"doc:{d.id}"],
                            [(f"doc:{d.id}", span)], f"boolean.device.{difficulty}")
        if domain == "region":
            g = r.choice(self.w.regions)
            if difficulty == "easy":
                other = r.choice([x for x in REGIONS if x != g.name])  # bug found by the env: self-relation
                val, span = other in g.neighbours, f"Neighbouring regions: {', '.join(g.neighbours)}"
                q = self._pick([f"Is {other} a neighbouring region of {g.name}?", f"Does {g.name} border {other}?"])
            else:
                thr = r.choice([40, 50, 60, 70])
                val, span = g.coverage_5g_pct > thr, f"reaches {g.coverage_5g_pct}% of the population"
                q = self._pick([f"Does {g.name} have more than {thr}% 5G coverage?",
                                f"Is 5G coverage in {g.name} above {thr}%?"])
            return self._mk(q, "yes" if val else "no", "bool", "boolean", "region", difficulty, [f"doc:{g.id}"],
                            [(f"doc:{g.id}", span)], f"boolean.region.{difficulty}")
        return None

    def comparison(self, domain, difficulty):
        n = 2 if difficulty == "medium" else 3
        specs = {
            "plan": [("price_azn", min, "cheapest", "costs {} AZN per month",
                      ["Which plan is cheapest per month: {opts}?", "Out of {opts}, which costs the least monthly?"]),
                     ("minutes", max, "most minutes", "{} minutes of calls",
                      ["Which plan gives the most call minutes: {opts}?", "Among {opts}, which has the largest minutes allowance?"])],
            "device": [("battery_mah", max, "biggest battery", "{} mAh battery",
                        ["Which phone has the biggest battery: {opts}?", "Among {opts}, which has the largest battery?"]),
                       ("price_azn", min, "cheapest", "retails for {} AZN",
                        ["Which device is cheapest: {opts}?", "Of {opts}, which costs the least?"])],
            "region": [("avg_speed_mbps", max, "fastest", "average download speed is {} Mbps",
                        ["Which region has the fastest average download speed: {opts}?",
                         "Among {opts}, where are downloads fastest on average?"]),
                       ("coverage_5g_pct", max, "best 5G", "reaches {}% of the population",
                        ["Which region has the highest 5G coverage: {opts}?", "Of {opts}, which has the widest 5G coverage?"])],
        }
        if domain not in specs:
            return None
        attr, fn, _, span_t, phr = self.rng.choice(specs[domain])
        for _ in range(20):
            ents = self.rng.sample(self._entities(domain), n)
            vals = [getattr(e, attr) for e in ents]
            if len(set(vals)) == n:
                break
        else:
            return None
        best = ents[vals.index(fn(vals))]
        opts = ", ".join(e.name for e in ents[:-1]) + f" or {ents[-1].name}"
        q = self._pick(phr).format(opts=opts)
        return self._mk(q, best.name, "string", "comparison", domain, difficulty, [f"doc:{e.id}" for e in ents],
                        [(f"doc:{e.id}", span_t.format(getattr(e, attr))) for e in ents],
                        f"comparison.{domain}.{attr}.n{n}")

    def multi_hop(self, domain, difficulty="hard"):
        w, r = self.w, self.rng
        if domain == "plan":  # plan --upgrade_to--> plan --> price
            p = r.choice([x for x in w.plans if x.upgrade_to])
            up = w.plan(p.upgrade_to)
            q = self._pick([f"What is the monthly price of the plan that {p.name} upgrades to?",
                            f"If I upgrade from {p.name}, how much will the next plan cost per month?"])
            return self._mk(q, str(up.price_azn), "number", "multi_hop", "plan", "hard", [f"doc:{p.id}", f"doc:{up.id}"],
                            [(f"doc:{p.id}", f"upgrade to {up.name}"), (f"doc:{up.id}", f"costs {up.price_azn} AZN per month")],
                            "multi_hop.plan.upgrade_price")
        if domain == "device":  # device --bundled_with--> plans --> min price
            d = r.choice(w.devices)
            plans = [w.plan(x) for x in d.bundled_plans]
            if len({p.price_azn for p in plans}) < len(plans):
                return None
            cheapest = min(plans, key=lambda p: p.price_azn)
            q = self._pick([f"What is the monthly price of the cheapest plan bundled with the {d.name}?",
                            f"Among the plans Nimbus bundles with the {d.name}, what does the cheapest cost per month?"])
            names = ", ".join(p.name for p in plans)
            ev = [(f"doc:{d.id}", f"bundles it with the following plans: {names}")]
            ev += [(f"doc:{p.id}", f"costs {p.price_azn} AZN per month") for p in plans]
            return self._mk(q, str(cheapest.price_azn), "number", "multi_hop", "device", "hard",
                            [f"doc:{d.id}"] + [f"doc:{p.id}" for p in plans], ev, "multi_hop.device.bundle_min_price")
        if domain == "region":  # outage --affected--> region --> speed
            o = r.choice(w.outages)
            reg = w.region(o.region)
            q = self._pick([f"What is the average download speed in the region where incident {_oid(o)} happened?",
                            f"In the region affected by incident {_oid(o)}, what is the average download speed in Mbps?"])
            return self._mk(q, str(reg.avg_speed_mbps), "number", "multi_hop", "region", "hard",
                            [f"doc:{o.id}", f"doc:{reg.id}"],
                            [(f"doc:{o.id}", f"in {o.region} during"), (f"doc:{reg.id}", f"average download speed is {reg.avg_speed_mbps} Mbps")],
                            "multi_hop.region.outage_speed")
        if domain == "outage":  # region --had_outage--> outages --> argmax duration -> cause
            regs = [g for g in w.regions if len([o for o in w.outages if o.region == g.name]) >= 2]
            g = r.choice(regs)
            outs = [o for o in w.outages if o.region == g.name]
            if sorted(o.duration_hours for o in outs)[-1] == sorted(o.duration_hours for o in outs)[-2]:
                return None
            longest = max(outs, key=lambda o: o.duration_hours)
            q = self._pick([f"What caused the longest outage recorded in {g.name}?",
                            f"In {g.name}, what was the cause of the longest service disruption?"])
            return self._mk(q, longest.cause, "string", "multi_hop", "outage", "hard", [f"doc:{o.id}" for o in outs],
                            [(f"doc:{o.id}", f"disrupted for {o.duration_hours} hours") for o in outs]
                            + [(f"doc:{longest.id}", f"due to {longest.cause}")], "multi_hop.outage.longest_cause")
        return None

    def aggregation(self, domain, difficulty):
        w, r = self.w, self.rng
        if domain == "device":
            brand = r.choice(sorted({d.brand for d in w.devices}))
            devs = [d for d in w.devices if d.brand == brand]
            ev = [(f"doc:{d.id}", f"{'supports' if d.supports_5g else 'does not support'} 5G networks") for d in devs]
            if difficulty == "medium":
                q = self._pick([f"How many {brand} phones support 5G?", f"Count the {brand} devices that are 5G-capable."])
                a, tol = str(sum(d.supports_5g for d in devs)), 0.0
            else:
                q = self._pick([f"What is the average battery capacity of {brand} phones in mAh?",
                                f"On average, how many mAh do {brand} devices' batteries have?"])
                a, tol = str(round(sum(d.battery_mah for d in devs) / len(devs))), 1.0
                ev = [(f"doc:{d.id}", f"{d.battery_mah} mAh battery") for d in devs]
            return self._mk(q, a, "number", "aggregation", "device", difficulty, [f"doc:{d.id}" for d in devs], ev,
                            f"aggregation.device.{difficulty}").model_copy(update={"tolerance": tol})
        if domain == "region":
            if difficulty == "medium":
                g = r.choice(w.regions)
                q = self._pick([f"How many neighbouring regions does {g.name} have?",
                                f"Count the regions that border {g.name}."])
                return self._mk(q, str(len(g.neighbours)), "number", "aggregation", "region", "medium", [f"doc:{g.id}"],
                                [(f"doc:{g.id}", f"Neighbouring regions: {', '.join(g.neighbours)}")], "aggregation.region.medium")
            thr = r.choice([40, 50, 60])
            q = self._pick([f"How many regions have more than {thr}% 5G coverage?",
                            f"Count the regions where 5G coverage exceeds {thr}%."])
            return self._mk(q, str(sum(g.coverage_5g_pct > thr for g in w.regions)), "number", "aggregation", "region",
                            "hard", [f"doc:{g.id}" for g in w.regions],
                            [(f"doc:{g.id}", f"reaches {g.coverage_5g_pct}% of the population") for g in w.regions],
                            "aggregation.region.hard")
        if domain == "outage":
            g = r.choice([g for g in w.regions if any(o.region == g.name for o in w.outages)])
            outs = [o for o in w.outages if o.region == g.name]
            if difficulty == "medium":
                q = self._pick([f"How many outages were reported in {g.name}?", f"Count the service incidents in {g.name}."])
                a = str(len(outs))
                ev = [(f"doc:{o.id}", f"in {g.name} during") for o in outs]
            else:
                q = self._pick([f"What was the total outage time in {g.name}, in hours?",
                                f"Summed over all incidents, how many hours of outage did {g.name} have?"])
                a = str(sum(o.duration_hours for o in outs))
                ev = [(f"doc:{o.id}", f"disrupted for {o.duration_hours} hours") for o in outs]
            return self._mk(q, a, "number", "aggregation", "outage", difficulty, [f"doc:{o.id}" for o in outs], ev,
                            f"aggregation.outage.{difficulty}")
        return None

    def unanswerable(self, domain, difficulty):
        r = self.rng
        if difficulty == "medium":  # real entity, attribute absent from corpus
            e = r.choice(self._entities(domain))
            n = self._name(e)
            q = {"plan": self._pick([f"What is the early-termination fee for {n}?", f"How much is the activation fee on {n}?"]),
                 "device": self._pick([f"What is the camera resolution of the {n}?", f"How much does the {n} weigh?"]),
                 "region": self._pick([f"How many cell towers are there in {n}?", f"What is the 6G coverage in {n}?"]),
                 "outage": self._pick([f"How many customers were affected by incident {n}?",
                                       f"Who reported incident {n} first?"])}[domain]
        else:  # plausible but non-existent entity (near-miss names -> tests over-confident retrieval)
            fake = {"plan": f"{r.choice(['Sky', 'Volt', 'Orbit', 'Pulse', 'Nova', 'Zen'])} {r.choice(['75', '100', 'Ultra', 'Mini', '5'])}",
                    "device": f"{r.choice(['Arca', 'Lumo', 'Kestrel', 'Tavi', 'Oriel'])} {r.choice(['Fold', 'Flip', 'Air'])} {r.randint(20, 99)}",
                    "region": r.choice(["Gabala", "Nakhchivan", "Zaqatala", "Barda", "Shirvan", "Astara"]),
                    "outage": str(r.randint(100, 999))}[domain]
            q = {"plan": self._pick([f"What is the monthly price of the {fake} plan?", f"How much data does the {fake} plan include?",
                                     f"Does the {fake} plan include roaming?", f"How many minutes come with {fake}?"]),
                 "device": self._pick([f"How much storage does the {fake} have?", f"What is the price of the {fake}?",
                                       f"Does the {fake} support 5G?", f"What battery does the {fake} have?"]),
                 "region": self._pick([f"What is the average download speed in {fake}?", f"What is the 5G coverage in {fake}?",
                                       f"Which regions neighbour {fake}?", f"How fast is mobile internet in {fake}?"]),
                 "outage": self._pick([f"How long did incident {fake} last?", f"What caused incident {fake}?",
                                       f"Where did incident {fake} happen?", f"Which customers were hit by incident {fake}?"])}[domain]
        return self._mk(q, UNANSWERABLE, "unanswerable", "unanswerable", domain, difficulty, [], [],
                        f"unanswerable.{domain}.{difficulty}")

    def generate(self, skill: str, domain: str, difficulty: str) -> Task | None:
        fn: Callable = getattr(self, skill)
        return fn(domain, difficulty)
