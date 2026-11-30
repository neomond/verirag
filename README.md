# VeriRAG

A checkable telecom support assistant. The catalogue is generated from structured facts, so every answer can be graded by the program.

**[Open the live demo](https://verirag-mm98vvktebrnhef4tcdfez.streamlit.app)** · [GitHub Actions](https://github.com/neomond/verirag/actions)

On “which plan is cheaper?”, the basic chatbot quotes a number. The guarded assistant names the cheaper plan. An invented reply (`Zen 99`) is refused.

![Basic chatbot answers 8; guarded assistant answers Sky 10](docs/demo-cheaper-plan.jpg)

## What a buyer should know

A basic document chatbot answered **49%** of 228 customer questions correctly. On comparison and total questions, such as "Which plan is cheaper?", it scored **0%**. Those are the questions customers actually ask. Handing that chatbot the right document first only lifted the overall score to **53%**. Search was already finding the pages. One passage cannot compare two plans or add up a total.

The review-sentiment model rated the same text as less positive when the city was Ganja or Lankaran rather than Baku (about **44%** versus **60%** chance of a positive label). Those reviews were generated so Ganja and Lankaran were negative more often, which gave the audit a known defect to measure. Training on city-swapped copies cut unfair label flips from **31% to 6%**. Replacing the city with a placeholder cut flips to **0%**. Accuracy went from **85% to 84%**.

Phone numbers, email addresses, and card numbers are replaced with placeholders before review text is used to train that model. The reviews are synthetic and are not saved as customer records. In the published example, `aysel.m@example.az` and `+994 50 123 45 67` become `<EMAIL>` and `<PHONE>`.

## Try it

Live: [verirag-mm98vvktebrnhef4tcdfez.streamlit.app](https://verirag-mm98vvktebrnhef4tcdfez.streamlit.app). Press **Which plan is cheaper?** then **Ask for something we don't sell**, then open **Scorecard**.

To run it on your machine:

```bash
pip install -r requirements.txt
streamlit run app.py
```

Nothing is sent to a paid model. This repo has no live-model score and no cost per 1,000 questions.

## What the 100% on the scorecard means

The tool-using checker answers every question correctly, including the ones the chatbot misses. It is a scripted solver that reads the catalogue through tools. That perfect score means the questions are answerable from the documents. A live language model has not been scored.

## Run the full check

```bash
python -m verirag.pipeline    # writes reports/REPORT.md in about 20 seconds, on CPU, with no API key
pytest -q
```

Architecture, the requirements map, and the interview stories are in [ENGINEERING.md](ENGINEERING.md).
