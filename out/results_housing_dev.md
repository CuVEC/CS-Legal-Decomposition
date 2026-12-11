## housing / dev: condition means (%) over 1380 questions

| Condition | frac10 | any10 | all10 | ndcg10 | r100 |
|---|---|---|---|---|---|
| R0 | 26.50 | 42.10 | 15.14 | 19.61 | 50.25 |
| R1 | 28.68 | 45.58 | 15.94 | 21.82 | 52.00 |
| R2 | 28.02 | 44.57 | 15.94 | 20.85 | 52.66 |
| R3 | 27.45 | 43.48 | 15.36 | 20.76 | 54.26 |
| R4 | 28.36 | 44.78 | 16.09 | 20.79 | 54.23 |
| R5 | 28.71 | 45.29 | 16.30 | 21.26 | 54.67 |
| RM3 | 26.21 | 41.09 | 14.71 | 19.40 | 52.40 |

R0 over all 1380 dev questions: frac10=26.50, any10=42.10, all10=15.14, ndcg10=19.61, r100=50.25

Generation (all cached so far): 378,003 prompt + 690,352 completion tokens; JSON fallbacks=0; model ids=['gpt-4o-2024-08-06']

## Manipulation check (dev)
Median token Jaccard(legal units, generic rewrites) = 0.238; median top-100 Jaccard(R3, R4) = 0.538 (criterion <= 0.8: PASS). Manual review: need >= 15/20 groups passing (see review CSV).
Wrote out/review/manipulation_review_housing.csv (20 groups).

## Contrasts on frac10 (dev; points; 45 groups)

| Contrast | Diff (pts) | 95% CI | p (perm) | p (Holm) |
|---|---|---|---|---|
| RQ1: R3-R4 (pilot, not confirmatory) | -0.91 | [-2.38, +0.47] | 0.2393 | 0.4786 |
| RQ2: (R3-R2)-(R4-R5) (pilot, not confirmatory) | -0.22 | [-1.21, +0.81] | 0.6769 | 0.6769 |
| R2-R1 | -0.66 | [-2.14, +0.93] | 0.4120 |  |
| R2-R5 | -0.69 | [-2.70, +1.11] | 0.4834 |  |
| R3-R2 | -0.57 | [-1.40, +0.30] | 0.2071 |  |
| R4-R5 | -0.36 | [-1.25, +0.53] | 0.4553 |  |
| R4-R0 | +1.86 | [+1.01, +2.73] | 0.0003 |  |
| R3-R0 | +0.95 | [-0.35, +2.18] | 0.1495 |  |
| R1-R0 | +2.18 | [-0.18, +4.47] | 0.0863 |  |
