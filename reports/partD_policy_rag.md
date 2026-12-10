# Part D — Policy RAG, Hybrid Retrieval, Triage & Guardrails

## 1. Architecture & Guardrails
- **Hybrid Retrieval & Reranking:** Combines TF-IDF (1-2 n-grams) cosine similarity, BM25 lexical scoring, and query-term overlap reranking over `data/help_center.json`.
- **Grounded Answer Synthesis:** Generates policy responses with inline `[DOC_ID]` citations from top-ranked documents.
- **Input & Output Guardrails:** Blocks prompt-injection attempts (`ignore instructions`, `system prompt`, `jailbreak`) and checks answer length, citations, and PII patterns (emails/phone numbers).

## 2. Multi-Dimensional RAG Evaluation (`data/golden_set.json`)

| Metric | Score |
|---|---:|
| Hit@1 | 0.5625 |
| Hit@3 | 0.6875 |
| MRR@3 | 0.6146 |
| Groundedness (Citation + Guardrail) | 0.5625 |
| Relevance | 0.6875 |
| Completeness | 0.5625 |
| Guardrail Pass Rate | 1.0000 |
| Prompt Injection Blocked | True (PROMPT_INJECTION_BLOCKED) |

## 3. Prompt-Based Triage Evaluation (`data/tickets.csv`)

- **Evaluated Tickets:** `600`
- **Prompt-Based Accuracy:** `0.5667`
- **Prompt-Based Macro F1:** `0.6180`
