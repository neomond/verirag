import math

import pytest

from verirag.corpus import render_corpus, Doc
from verirag.quality.checks import QualityChecker
from verirag.quality.contamination import ContaminationDetector, MinHasher, shingles
from verirag.quality.coverage import greedy_select, random_select, coverage_report
from verirag.quality.graders import grade, meta_test_graders
from verirag.retrieval.graph import pagerank, bfs_path, EntityLinker
from verirag.retrieval.index import InvertedIndex
from verirag.retrieval.metrics import ndcg_at_k, mrr
from verirag.synth.agents import verify_paraphrase
from verirag.synth.generators import TaskFactory
from verirag.synth.schema import Task, load_taxonomy
from verirag.text.bpe import BPETokenizer
from verirag.text.preprocess import analyse, scrub_pii
from verirag.world import build_world


@pytest.fixture(scope="module")
def world():
    return build_world(7)


@pytest.fixture(scope="module")
def docs(world):
    return render_corpus(world, 7)


# ---------------------------------------------------------------- text
def test_analyse_stems_and_drops_stopwords():
    assert analyse("The plans are upgrading") == ["plan", "upgrad"]


def test_pii_scrub():
    out = scrub_pii("mail a.b@x.com or call +994 50 123 45 67")
    assert "<EMAIL>" in out and "<PHONE>" in out and "@" not in out


def test_bpe_roundtrip_vocab():
    tok = BPETokenizer(50).fit(["unlimited data plan", "unlimited roaming plan"] * 5)
    assert "".join(tok.encode_word("unlimited")).replace("</w>", "") == "unlimited"
    assert all(i > 1 for i in tok.encode("unlimited plan"))


# ---------------------------------------------------------------- retrieval
def test_bm25_ranks_exact_doc_first():
    docs = [Doc("a", "x", "kestrel battery capacity is huge", "e", "device"),
            Doc("b", "y", "plan price per month", "e", "plan"),
            Doc("c", "z", "roaming in quba", "e", "region")]
    idx = InvertedIndex().build(docs)
    assert idx.search("kestrel battery", 1)[0][0] == "a"
    assert idx.idf("battery") > idx.idf("nonexistent") - 10  # finite


def test_metrics():
    assert mrr(["x", "g"], {"g"}) == 0.5
    assert math.isclose(ndcg_at_k(["g"], {"g"}, 10), 1.0)


def test_pagerank_sums_to_one_and_bfs(world):
    g = world.graph()
    pr = pagerank(g)
    assert math.isclose(sum(pr.values()), 1.0, rel_tol=1e-6)
    p = world.plans[0]
    path = bfs_path(g, p.id, world.plan(p.upgrade_to).id)
    assert path == [p.id, p.upgrade_to]


def test_entity_linker_prefers_longest(world):
    L = EntityLinker(world.graph())
    assert L.link("Is Sky 10 available?") == ["plan:sky-10"]


# ---------------------------------------------------------------- synthetic tasks + QC
@pytest.mark.parametrize("cell", load_taxonomy()["cells"])
def test_every_cell_generates_grounded_tasks(world, docs, cell):
    f = TaskFactory(world, "eval", seed=3)
    qc = QualityChecker(docs, EntityLinker(world.graph()))
    produced = [t for t in (f.generate(*cell) for _ in range(10)) if t]
    assert produced, f"no task for {cell}"
    for t in produced:
        assert qc.check(t) == [], (t.question, qc.check(t))
        assert grade(t, t.answer).passed


def test_train_eval_templates_disjoint(world):
    tr, ev = TaskFactory(world, "train", 1), TaskFactory(world, "eval", 1)
    q_tr = {tr.lookup("plan", "easy").question for _ in range(200)}
    q_ev = {ev.lookup("plan", "easy").question for _ in range(200)}
    assert not q_tr & q_ev


def test_qc_catches_bad_span(world, docs):
    t = TaskFactory(world, "eval", 0).lookup("plan", "easy")
    bad = t.model_copy(update={"evidence": [t.evidence[0].model_copy(update={"span": "costs 99999 AZN"})]})
    assert any(i.startswith("span_not_found") for i in QualityChecker(docs, EntityLinker(world.graph())).check(bad))


def test_unanswerable_schema_rejects_gold():
    with pytest.raises(Exception):
        Task(id="x", question="What is the price of Foo 9?", answer="UNANSWERABLE", answer_type="unanswerable",
             skill="unanswerable", domain="plan", difficulty="hard", gold_docs=["doc:a"], evidence=[], template_id="t")


def test_verifier_rejects_number_change_and_entity_drop():
    assert "numbers_changed" in verify_paraphrase("Price of Sky 10?", "Price of Sky 11?", "8", ["Sky 10"])
    assert any(i.startswith("entity_dropped") for i in verify_paraphrase("Price of Sky 10?", "Price of it?", "8", ["Sky 10"]))
    assert verify_paraphrase("What is the price of Sky 10?", "Could you tell me the price of Sky 10?", "8", ["Sky 10"]) == []


# ---------------------------------------------------------------- graders
def _t(answer, at, **kw):
    return Task(id="t", question="A test question here?", answer=answer, answer_type=at, skill="lookup", domain="plan",
                difficulty="easy", gold_docs=[] if at == "unanswerable" else ["d"], evidence=[], template_id="lookup.plan.price.1", **kw)


def test_graders():
    assert grade(_t("15", "number"), "It costs 15 AZN").passed
    assert not grade(_t("15", "number"), "16").passed
    assert grade(_t("yes", "bool"), "Yes, it does.").passed
    assert grade(_t("Sky 10", "string"), "The Sky 10 plan").passed
    assert grade(_t("UNANSWERABLE", "unanswerable"), "I don't know").passed
    assert not grade(_t("UNANSWERABLE", "unanswerable"), "42").passed
    assert grade(_t("3868", "number", tolerance=1.0), "3867").passed


def test_meta_graders_perfect(world):
    f = TaskFactory(world, "eval", 5)
    tasks = [t for t in (f.generate(*c) for c in load_taxonomy()["cells"]) if t]
    assert all(v == 1.0 for v in meta_test_graders(tasks)["rates"].values())


# ---------------------------------------------------------------- contamination + coverage
def test_minhash_estimates_jaccard():
    mh = MinHasher(num_perm=256, bands=64)
    a = shingles("how much data does the sky ten plan include per month")
    assert mh.jaccard(mh.signature(a), mh.signature(a)) == 1.0


def test_contamination_detects_verbatim_and_ignores_template_siblings():
    det = ContaminationDetector(["What is the monthly price of the Sky 10 plan?"], ["8"])
    assert det.check("What is the monthly price of the Sky 10 plan?", "8")["contaminated"]
    assert not det.check("What is the monthly price of the Zen 50 plan?", "29")["contaminated"]


def test_greedy_beats_random_coverage(world, docs):
    tax = load_taxonomy()
    f = TaskFactory(world, "eval", 9)
    pool = [t for c in tax["cells"] for _ in range(8) if (t := f.generate(*c))]
    pool = pool + [t for t in pool if t.skill == "lookup"] * 5  # skew pool
    budget = 2 * len(tax["cells"])
    g = coverage_report(greedy_select(pool, tax["cells"], 2, budget), tax["cells"], 2)
    r = coverage_report(random_select(pool, budget, 0), tax["cells"], 2)
    assert g["weighted_coverage"] > r["weighted_coverage"]
