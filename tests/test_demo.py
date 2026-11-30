"""Buyer demo stays offline and matches the published seed-7 behaviour."""
from verirag.demo import SCORECARD, ask, example_questions, load_kb, pii_example
from verirag.env.harness import ABSTAIN_ANSWER


def test_pii_placeholder_matches_the_scorecard_sentence():
    shown = pii_example()
    assert shown["in"] == SCORECARD["pii_in"]
    assert "<EMAIL>" in shown["out"] and "<PHONE>" in shown["out"]
    assert "@" not in shown["out"]


def test_cheaper_plan_reader_quotes_a_number_and_guard_blocks_invention():
    kb = load_kb()
    _, question = example_questions(kb.world)[1]
    cheap = min(kb.world.plans, key=lambda p: p.price_azn).name
    out = ask(kb, question)
    assert out["tool"] == cheap
    assert out["reader"] != cheap
    assert out["guard"] == "ok_grounded"
    assert out["invented_guard"] == "blocked_ungrounded"
    assert out["invented_shown"] == ABSTAIN_ANSWER


def test_unknown_product_is_refused():
    kb = load_kb()
    out = ask(kb, "What is the monthly price of the 6G unlimited plan?")
    assert out["tool"] == ABSTAIN_ANSWER
    assert out["guard"] == "abstained"
    assert out["refused"]
