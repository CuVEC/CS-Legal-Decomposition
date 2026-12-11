## housing / test: condition means (%) over 5473 questions

| Condition | frac10 | any10 | all10 | ndcg10 | r100 |
|---|---|---|---|---|---|
| R0 | 28.16 | 40.23 | 18.93 | 20.07 | 52.25 |
| R1 | 32.06 | 45.04 | 21.65 | 22.93 | 55.04 |
| R2 | 36.31 | 50.14 | 24.87 | 26.85 | 58.55 |
| R3 | 34.62 | 48.07 | 23.73 | 25.31 | 60.91 |
| R4 | 30.35 | 42.81 | 20.74 | 21.43 | 57.22 |
| R5 | 30.90 | 43.50 | 21.05 | 21.72 | 56.70 |
| RM3 | 27.56 | 39.23 | 18.29 | 19.17 | 53.69 |

R0 over all 5473 test questions: frac10=28.16, any10=40.23, all10=18.93, ndcg10=20.07, r100=52.25

Generation (all cached so far): 2,466,314 prompt + 3,815,743 completion tokens; JSON fallbacks=0; model ids=['gpt-4o-2024-08-06']

## Manipulation check (test)
Median token Jaccard(legal units, generic rewrites) = 0.170; median top-100 Jaccard(R3, R4) = 0.439 (criterion <= 0.8: PASS). Manual review: need >= 15/20 groups passing (see review CSV).

## Contrasts on frac10 (test; points; 181 groups)

| Contrast | Diff (pts) | 95% CI | p (perm) | p (Holm) |
|---|---|---|---|---|
| RQ1: R3-R4 (primary) | +4.27 | [+3.18, +5.37] | 0.0001 | 0.0002 |
| RQ2: (R3-R2)-(R4-R5) (primary) | -1.15 | [-1.90, -0.40] | 0.0036 | 0.0036 |
| R2-R1 | +4.25 | [+3.34, +5.18] | 0.0001 |  |
| R2-R5 | +5.41 | [+4.16, +6.71] | 0.0001 |  |
| R3-R2 | -1.69 | [-2.30, -1.08] | 0.0001 |  |
| R4-R5 | -0.54 | [-1.16, +0.04] | 0.0748 |  |
| R4-R0 | +2.20 | [+1.46, +2.91] | 0.0001 |  |
| R3-R0 | +6.46 | [+5.23, +7.64] | 0.0001 |  |
| R1-R0 | +3.91 | [+2.30, +5.52] | 0.0001 |  |

R3 vs R4 per question: 691 gains, 306 losses, 4476 ties. Wrote out/review/error_audit_housing_v2.csv.
