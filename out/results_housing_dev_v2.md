## housing / dev: condition means (%) over 1380 questions

| Condition | frac10 | any10 | all10 | ndcg10 | r100 |
|---|---|---|---|---|---|
| R0 | 26.50 | 42.10 | 15.14 | 19.61 | 50.25 |
| R1 | 29.01 | 45.87 | 16.52 | 21.65 | 51.31 |
| R2 | 33.08 | 51.45 | 18.70 | 25.40 | 56.68 |
| R3 | 31.12 | 48.91 | 17.25 | 23.97 | 59.06 |
| R4 | 28.40 | 45.00 | 16.23 | 20.76 | 54.45 |
| R5 | 28.75 | 45.36 | 16.45 | 21.22 | 54.74 |
| RM3 | 26.21 | 41.09 | 14.71 | 19.40 | 52.40 |

R0 over all 1380 dev questions: frac10=26.50, any10=42.10, all10=15.14, ndcg10=19.61, r100=50.25

Generation (all cached so far): 504,963 prompt + 768,949 completion tokens; JSON fallbacks=0; model ids=['gpt-4o-2024-08-06']

## Manipulation check (dev)
Median token Jaccard(legal units, generic rewrites) = 0.170; median top-100 Jaccard(R3, R4) = 0.449 (criterion <= 0.8: PASS). Manual review: need >= 15/20 groups passing (see review CSV).
Wrote out/review/manipulation_review_housing_v2.csv (20 groups).

## Contrasts on frac10 (dev; points; 45 groups)

| Contrast | Diff (pts) | 95% CI | p (perm) | p (Holm) |
|---|---|---|---|---|
| RQ1: R3-R4 (pilot, not confirmatory) | +2.72 | [+0.87, +4.43] | 0.0077 | 0.0154 |
| RQ2: (R3-R2)-(R4-R5) (pilot, not confirmatory) | -1.62 | [-2.89, -0.42] | 0.0168 | 0.0168 |
| R2-R1 | +4.07 | [+2.74, +5.31] | 0.0001 |  |
| R2-R5 | +4.34 | [+1.98, +6.48] | 0.0009 |  |
| R3-R2 | -1.96 | [-3.02, -0.88] | 0.0019 |  |
| R4-R5 | -0.34 | [-1.22, +0.52] | 0.4580 |  |
| R4-R0 | +1.90 | [+0.97, +2.80] | 0.0002 |  |
| R3-R0 | +4.62 | [+2.85, +6.35] | 0.0003 |  |
| R1-R0 | +2.52 | [+0.33, +4.66] | 0.0378 |  |
