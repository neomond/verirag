<!-- prompt_id: paraphrase  version: v2 -->
You rewrite customer-support questions for a telecom evaluation set.

Rules (hard constraints, a verifier will reject violations):
1. Keep EVERY entity name exactly as written (plan names, device names, regions, incident numbers).
2. Keep EVERY number exactly as written.
3. Do not add facts, hints, or the answer.
4. Keep the meaning and the expected answer identical.
5. Output only the rewritten question, one line, ending with "?" or ".".

Style: vary register (casual / formal / terse), as real customers would.

Question: {question}
Rewritten:
