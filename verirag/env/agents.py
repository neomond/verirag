"""Tool-using agent (system under test #2) and an optional LLM agent (#3).

ToolAgent decomposes a question into tool calls instead of reading one passage:
    link_entities -> detect_intent -> {search, read_attr, scan_corpus} -> compose answer
It handles comparison, multi-hop and aggregation questions that a single-passage
extractive reader cannot. Every tool call is recorded, so the environment log
shows *why* an answer was produced.
"""
from __future__ import annotations

import os
import re

from .harness import ABSTAIN_ANSWER

ATTR = {  # attribute -> (question cues, regex over doc text)
    "battery": (("battery", "mah"), r"(\d+) mAh"),
    "storage": (("storage", "gigabytes of space", "room for photos"), r"(\d+) GB storage"),
    "coverage": (("coverage", "share of people", "population can get 5g", "5g coverage"), r"reaches (\d+)%"),
    "speed": (("download", "mbps", "fast"), r"(\d+) Mbps"),
    "duration": (("hours", "how long", "duration", "without service"), r"for (\d+) hours"),
    "cause": (("cause", "why", "behind"), r"due to ([a-z ]+)\."),
    "data": (("data", "gigabytes", "internet allowance", " gb"), r"includes (unlimited|\d+) (?:data|GB)"),
    "minutes": (("minutes", "talk", "calling"), r"(\d+) minutes"),
    "contract": (("contract", "locked in", "commit"), r"requires (?:a |)(no|\d+)[- ]"),
    "launch": (("year", "launch", "since when", "introduce"), r"launched in (\d{4})"),
    "price": (("price", "cost", "pay", "bill", "azn", "set me back", "amount"), r"(\d+) AZN"),
    "neighbours": (("neighbour", "border"), r"Neighbouring regions: ([A-Za-z, ]+)\."),
}
MIN_CUES = ("cheap", "least", "lowest", "smallest")


def _attr(q: str):
    for name, (cues, pat) in ATTR.items():
        if any(c in q for c in cues):
            return name, pat
    return None, None


def _num(s):
    return 0 if s == "no" else (10 ** 6 if s == "unlimited" else int(s))


class ToolAgent:
    def __init__(self, retriever, docs, linker):
        self.r, self.linker = retriever, linker
        self.docs = {d.id: d for d in docs}
        self.by_entity = {d.entity: d for d in docs if d.entity != "none"}
        self.trace: list[str] = []

    # -- tools ----------------------------------------------------------------
    def read(self, entity: str, pat: str):
        d = self.by_entity.get(entity)
        self.trace.append(f"read({entity})")
        m = re.search(pat, d.text) if d else None
        return m.group(1) if m else None

    def scan(self, kind: str, must: str | None = None):
        self.trace.append(f"scan(kind={kind}, must={must})")
        return [d for d in self.docs.values() if d.kind == kind and (must is None or must in d.text)]

    def entity_by_name(self, name: str):
        hits = self.linker.link(name)
        return hits[0] if hits else None

    # -- policy ---------------------------------------------------------------
    def act(self, question: str):
        self.trace = []
        q = question.lower()
        hits = self.r.search(question, 5)
        ids = [d for d, _ in hits]
        ents = self.linker.link(question)
        non_region = [e for e in ents if not e.startswith("region:")]
        regions = [e for e in ents if e.startswith("region:")]
        inc = re.search(r"incident (\d+)", q)
        attr, pat = _attr(q)
        # grounding guard: technical qualifiers in the question (e.g. "6g") must exist in the corpus
        for tok in re.findall(r"\b\d+g\b", q):
            if not any(tok in d.text.lower() for d in self.docs.values()):
                return ABSTAIN_ANSWER, ids
        try:
            ans = self._solve(q, ents, non_region, regions, inc, attr, pat)
        except Exception:  # a tool failure must not crash the episode
            ans = None
        gold_like = [f"doc:{e}" for e in ents if f"doc:{e}" in self.docs] + ids
        return (ans if ans is not None else ABSTAIN_ANSWER), list(dict.fromkeys(gold_like))[:10]

    def _solve(self, q, ents, non_region, regions, inc, attr, pat):
        # multi-hop -------------------------------------------------------------------------------
        if "upgrades to" in q or "upgrade from" in q:
            nxt = self.read(non_region[0], r"upgrade to ([A-Za-z]+ \w+)\.")
            return self.read(self.entity_by_name(nxt), ATTR["price"][1]) if nxt else None
        if "bundle" in q and non_region:
            names = self.read(non_region[0], r"following plans: ([^.]+)\.")
            prices = [int(self.read(self.entity_by_name(n.strip()), ATTR["price"][1])) for n in names.split(",")]
            return str(min(prices))
        if inc and ("region where" in q or "region affected" in q):
            reg = self.read(f"outage:{inc.group(1)}", r"in ([A-Z][a-z]+) during")
            return self.read(f"region:{reg}", ATTR["speed"][1]) if reg else None
        if "longest" in q and regions:
            reg = regions[0].split(":")[1]
            outs = self.scan("outage", f"in {reg} during")
            best = max(outs, key=lambda d: int(re.search(r"for (\d+) hours", d.text).group(1)))
            return re.search(ATTR["cause"][1], best.text).group(1)
        # aggregation -----------------------------------------------------------------------------
        brand = re.search(r"(arca|lumo|kestrel|tavi|oriel)", q)
        if brand and ("how many" in q or "count" in q or "average" in q) and not non_region:
            devs = self.scan("device", f"by {brand.group(1).capitalize()}.")
            if not devs:
                return None
            if "average" in q:
                vals = [int(re.search(r"(\d+) mAh", d.text).group(1)) for d in devs]
                return str(round(sum(vals) / len(vals)))
            return str(sum("does not support" not in d.text for d in devs))
        thr = re.search(r"(\d+)%", q)
        if ("how many regions" in q or "count the regions" in q) and thr:
            docs = self.scan("region")
            return str(sum(int(re.search(r"reaches (\d+)%", d.text).group(1)) > int(thr.group(1)) for d in docs))
        if regions and ("how many outages" in q or "count the service incidents" in q or "total outage" in q
                        or "summed over" in q):
            reg = regions[0].split(":")[1]
            outs = self.scan("outage", f"in {reg} during")
            if "total" in q or "summed" in q:
                return str(sum(int(re.search(r"for (\d+) hours", d.text).group(1)) for d in outs))
            return str(len(outs))
        if regions and ("how many neighbouring" in q or "count the regions that border" in q):
            return str(len(self.read(regions[0], ATTR["neighbours"][1]).split(",")))
        # comparison ------------------------------------------------------------------------------
        is_choice = "which" in q or "among" in q or " or " in q
        cands = non_region if len(non_region) >= 2 else (regions if len(regions) >= 2 and is_choice else [])
        if len(cands) >= 2 and attr:
            vals = {e: self.read(e, pat) for e in cands}
            vals = {e: _num(v) for e, v in vals.items() if v}
            pick = min if any(c in q for c in MIN_CUES) else max
            best = pick(vals, key=vals.get)
            return self.docs[f"doc:{best}"].title.replace(" tariff", "").replace(" device", "").replace(" network report", "")
        # boolean ---------------------------------------------------------------------------------
        if re.match(r"^(?:\w+[,:]\s)*(does|is|can|do)\b", q.split(": ")[-1]):
            if not ents or (not non_region and not regions):
                return None
            subj = non_region[0] if non_region else regions[-1]
            text = self.by_entity[subj].text
            if non_region and regions and ("available" in q or "get" in q):
                return "yes" if regions[0].split(":")[1] in re.search(r"available in ([^.]+)\.", text).group(1) else "no"
            if len(regions) == 2 and ("neighbour" in q or "border" in q):
                nb = self.read(regions[0], ATTR["neighbours"][1])  # adjacency is symmetric
                return "yes" if regions[1].split(":")[1] in nb else "no"
            if thr and "coverage" in q:
                return "yes" if int(re.search(r"reaches (\d+)%", text).group(1)) > int(thr.group(1)) else "no"
            gb = re.search(r"(\d+) gb", q)
            if gb and "storage" in q:
                return "yes" if int(re.search(r"(\d+) GB storage", text).group(1)) >= int(gb.group(1)) else "no"
            if "roaming" in q:
                return "no" if "roaming is not available" in text else "yes"
            if "5g" in q:
                return "no" if re.search(r"5G access is not included|does not support 5G", text) else "yes"
            return None
        # lookup ----------------------------------------------------------------------------------
        if inc:
            return self.read(f"outage:{inc.group(1)}", pat) if pat else None
        subj = non_region[0] if non_region else (regions[0] if regions else None)
        if subj and pat and attr != "neighbours":
            v = self.read(subj, pat)
            return "0" if v == "no" else v
        return None


class LLMAgent:
    """Optional: grounded LLM answerer (set ANTHROPIC_API_KEY and VERIRAG_USE_LLM=1)."""

    PROMPT = ("Answer the customer question using ONLY the documents. If the documents do not contain the "
              "answer, reply exactly UNANSWERABLE. Reply with the answer only.\n\nDocuments:\n{docs}\n\nQuestion: {q}\nAnswer:")

    def __init__(self, retriever, docs, model: str = "claude-haiku-5-5", k: int = 8):
        import anthropic
        self.client, self.model, self.r, self.k = anthropic.Anthropic(), model, retriever, k
        self.docs = {d.id: d for d in docs}

    @staticmethod
    def available() -> bool:
        return bool(os.getenv("ANTHROPIC_API_KEY")) and os.getenv("VERIRAG_USE_LLM") == "1"

    def act(self, question: str):
        ids = [d for d, _ in self.r.search(question, self.k)]
        ctx = "\n".join(f"[{i}] {self.docs[i].text}" for i in ids)
        msg = self.client.messages.create(model=self.model, max_tokens=60, temperature=0,
                                          messages=[{"role": "user", "content": self.PROMPT.format(docs=ctx, q=question)}])
        return msg.content[0].text.strip(), ids
