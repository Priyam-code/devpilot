# DevPilot

An AI engineering teammate for a Python codebase. It answers questions about a repo and cites the code it used.

## Phase 2 results

We asked questions about the [itsdangerous](https://github.com/pallets/itsdangerous) repo and checked where the right code came in the search results. All columns except "Right file 1st" are for the exact function or class.

**Tune set** (22 questions, used while making changes)

| Experiment | Right file 1st | hit@1 | hit@8 | MRR |
|---|---|---|---|---|
| Baseline: vector search | 0.818 | 0.682 | 0.909 | 0.748 |
| Keyword search only | 0.545 | 0.227 | 0.818 | 0.463 |
| Hybrid (vector + keyword) | 0.909 | 0.591 | 0.955 | 0.726 |
| Contextual chunks, vector | 0.909 | 0.727 | 1.000 | 0.820 |
| Contextual chunks, hybrid | 0.955 | 0.591 | 0.909 | 0.744 |
| Contextual chunks, hybrid with stemming | 0.955 | 0.682 | 1.000 | 0.783 |
| Contextual chunks, hybrid with AND (trial only) | 0.955 | 0.727 | 1.000 | 0.820 |

**Test set** (15 new questions, not used for any changes)

| Method | Right file 1st | hit@1 | hit@8 | MRR |
|---|---|---|---|---|
| **Vector (default)** | **1.000** | **0.733** | 1.000 | **0.856** |
| Hybrid with stemming | 0.600 | 0.600 | 1.000 | 0.772 |

- **hit@k**: the share of questions with the right code in the top k results.
- **MRR**: the average of 1/rank, so 1st place counts 1 and 2nd counts 1/2.
- **Contextual chunks**: each chunk is embedded with a short header (file, name, signature, docstring), and tiny methods stay inside their class.
- **AND trial**: every word in the question had to match. It was tried on a temporary table and never added to the app.

### What we learned

Better chunks helped vector search more than adding keyword search did: headers and folding tiny methods raised its MRR from 0.748 to 0.820. Stemming fixed keyword matches like "loading" and "load", but keyword search still tended to favour long chunks and push the right one down. The AND trial only looked good because keyword search found nothing for 11 of the 22 questions, which left mostly plain vector search. Vector is the default because on the test set it matched hybrid at hit@8, ranked the right code higher and is simpler, though 15 questions about one small repo is not strong proof.

To run the eval on the tune set:

```
docker compose exec api python /evals/run_evals.py --method vector
```

Add `--split test` only for a final comparison.
