<!-- prompt_id: critic  version: v1 -->
You are a strict reviewer of evaluation items. Given a question, its reference answer and the
evidence spans, reply with JSON: {"verdict": "accept"|"reject", "issues": [..]}.

Reject if: the question is ambiguous (more than one defensible answer), the answer is not
supported by the evidence, the question leaks the answer, or the wording is unnatural.

Question: {question}
Answer: {answer}
Evidence: {evidence}
