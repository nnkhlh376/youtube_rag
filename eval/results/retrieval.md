# Retrieval evaluation

Run 2026-11-08 05:50 UTC · embedding `BAAI/bge-m3` · rrf_k=60 · candidates per arm 50/50 · 45 answerable questions (out-of-corpus questions are scored on answers, not here).

A chunk counts as relevant when its midpoint falls inside a gold span of the same video. Recall@k = share of a question's gold spans found in the top k, averaged over questions. Plain RAG sends the top 5 to the LLM.

| Mode | Recall@1 | Recall@3 | **Recall@5** | Recall@10 | Hit@5 | Video recall@5 | MRR |
|---|---|---|---|---|---|---|---|
| dense | 46% | 72% | **79%** | 88% | 91% | 87% | 0.74 |
| sparse | 48% | 58% | **64%** | 70% | 78% | 75% | 0.68 |
| hybrid | 49% | 66% | **73%** | 80% | 87% | 78% | 0.73 |

## Recall@5 by question type

| Type | Questions | dense | sparse | hybrid |
|---|---|---|---|---|
| Trong một video | 20 | 85% | 85% | 85% |
| Tìm video | 7 | 100% | 88% | 88% |
| So sánh | 7 | 55% | 48% | 55% |
| Tổng hợp nhiều video | 6 | 45% | 35% | 47% |
| Chéo ngôn ngữ | 5 | 100% | 0% | 60% |

## Recall@5 by question language

| Language | Questions | dense | sparse | hybrid |
|---|---|---|---|---|
| vi | 29 | 72% | 54% | 66% |
| en | 16 | 91% | 81% | 85% |

## Hybrid misses (nothing relevant in the top 5)

- q17 (Trong một video, vi)
- q18 (Trong một video, vi)
- q20 (Trong một video, vi)
- q33 (So sánh, vi)
- q41 (Chéo ngôn ngữ, vi)
- q43 (Chéo ngôn ngữ, vi)
