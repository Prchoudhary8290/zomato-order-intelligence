# Part D — Policy RAG Assistant & Prompt Engineering

## 1. Prompts & Grounding Guardrails (`prompts/`)
- **`prompts/system_policy_rag.md`:** Enforces strict grounding to retrieved policy passages (`doc_id` and `text`), explicit `doc_id` citations, and refusal to fabricate unsupported refund amounts, timelines, or guarantees.
- **`prompts/few_shot_examples.md`:** Demonstrates grounded responses for supported policy questions alongside careful boundary handling for unsupported or conditional refund claims.

## 2. Retrieval & Grounding Evaluation (`scripts/partD_policy_rag.py`)
Evaluating TF-IDF (`ngram_range=(1, 2)`, stop-word filtered) cosine retrieval across all `18` policy documents in `data/help_center.json` and `16` evaluation queries in `data/golden_set.json`:
- **Recall@1:** `0.5625`
- **Recall@3:** `0.6250`
- **Lexical Citation Grounding Rate:** `0.7500`
- **Out-of-Policy Edge Case:** Max similarity `0.1479` (below the `0.25` refusal threshold), triggering `EDGE_REFUSAL=True`.

## 3. Saved Artifacts
Saved the TF-IDF retrieval index to `models/policy_rag_index.joblib` and logged evaluation metrics to `experiments/experiment_log.csv` under `stage="D6_rag"`.
