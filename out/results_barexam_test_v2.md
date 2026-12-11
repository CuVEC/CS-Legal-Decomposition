## barexam / test: condition means (%) over 1195 questions

| Condition | frac10 | any10 | all10 | ndcg10 | r100 |
|---|---|---|---|---|---|
| R0 | 0.75 | 0.75 | 0.75 | 0.46 | 2.18 |
| R1 | 5.52 | 5.52 | 5.52 | 2.82 | 20.17 |
| R2 | 4.18 | 4.18 | 4.18 | 2.18 | 15.48 |
| R3 | 1.59 | 1.59 | 1.59 | 0.87 | 10.63 |
| R4 | 1.09 | 1.09 | 1.09 | 0.69 | 4.77 |
| R5 | 2.18 | 2.18 | 2.18 | 1.23 | 9.37 |
| RM3 | 0.42 | 0.42 | 0.42 | 0.28 | 2.34 |

R0 over all 1195 test questions: frac10=0.75, any10=0.75, all10=0.75, ndcg10=0.46, r100=2.18

Generation (all cached so far): 940,244 prompt + 709,584 completion tokens; JSON fallbacks=1; model ids=['gpt-4o-2024-08-06']

## Manipulation check (test)
Median token Jaccard(legal units, generic rewrites) = 0.131; median top-100 Jaccard(R3, R4) = 0.550 (criterion <= 0.8: PASS). Manual review: need >= 15/20 groups passing (see review CSV).

## Contrasts on frac10 (test; points; 1195 groups)

| Contrast | Diff (pts) | 95% CI | p (perm) | p (Holm) |
|---|---|---|---|---|
| RQ1: R3-R4 (replication) | +0.50 | [+0.00, +1.00] | 0.1085 | 0.1085 |
| RQ2: (R3-R2)-(R4-R5) (replication) | -1.51 | [-2.51, -0.59] | 0.0031 | 0.0062 |
| R2-R1 | -1.34 | [-2.34, -0.33] | 0.0138 |  |
| R2-R5 | +2.01 | [+1.09, +3.01] | 0.0002 |  |
| R3-R2 | -2.59 | [-3.51, -1.76] | 0.0001 |  |
| R4-R5 | -1.09 | [-1.76, -0.50] | 0.0004 |  |
| R4-R0 | +0.33 | [+0.08, +0.67] | 0.1252 |  |
| R3-R0 | +0.84 | [+0.33, +1.42] | 0.0018 |  |
| R1-R0 | +4.77 | [+3.60, +6.03] | 0.0001 |  |

R3 vs R4 per question: 8 gains, 2 losses, 1185 ties. Wrote out/review/error_audit_barexam_v2.csv.
