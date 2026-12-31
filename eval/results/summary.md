# Evaluation results

Answers and judge: `qwen2.5-coder:7b` (local). n = answers that could be scored.

| | chunks of 1000 | chunks of 400 |
|---|---|---|
| Questions with an answer in the documents: answered | 13/13 | 13/13 |
| Expected page among the excerpts | 13/13 | 13/13 |
| Expected page cited | 13/13 | 13/13 |
| Questions without an answer: refused | 3/3 | 3/3 |
| RAGAS faithfulness | 0.92 (n=13) | 0.90 (n=13) |
| RAGAS answer_relevancy | 0.61 (n=13) | 0.58 (n=13) |
| RAGAS context_precision | 0.84 (n=13) | 0.75 (n=13) |
| RAGAS context_recall | 1.00 (n=13) | 0.98 (n=13) |
| Latency, median / max | 10.3 / 17.5 s | 8.8 / 17.7 s |
| Errors: answers / judge | 0 / 0 | 0 / 0 |

## Problems

- 1000, question 3: answer_relevancy = 0.455
- 1000, question 4: answer_relevancy = 0.413
- 1000, question 7: answer_relevancy = 0.0
- 1000, question 10: faithfulness = 0.0
- 1000, question 11: context_precision = 0.0
- 1000, question 13: answer_relevancy = 0.407
- 400, question 1: context_precision = 0.0
- 400, question 3: answer_relevancy = 0.457; context_precision = 0.0
- 400, question 4: answer_relevancy = 0.413
- 400, question 7: answer_relevancy = 0.0
- 400, question 9: answer_relevancy = 0.32
- 400, question 10: faithfulness = 0.0
- 400, question 13: answer_relevancy = 0.407
