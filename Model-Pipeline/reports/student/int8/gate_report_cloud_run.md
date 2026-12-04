# Gate report: PASSED

Candidate `student-distilbert-mixed-5ep-20261112T210931Z-int8`; production `student-distilbert-mixed-5ep-20261112T210931Z`.

| Check | Result | Value | Limit | Detail |
|---|---|---|---|---|
| validation: mean AUC | pass | 0.9936 | 0.9800 | at least the minimum |
| validation: PR-AUC toxicity | pass | 0.9365 | 0.8600 | at least the minimum |
| validation: PR-AUC severe_toxicity | pass | 0.5531 | 0.3800 | at least the minimum |
| validation: PR-AUC obscene | pass | 0.9397 | 0.8700 | at least the minimum |
| validation: PR-AUC threat | pass | 0.6758 | 0.4500 | at least the minimum |
| validation: PR-AUC insult | pass | 0.8427 | 0.7600 | at least the minimum |
| validation: PR-AUC identity_attack | pass | 0.6541 | 0.4500 | at least the minimum |
| gate set: mean AUC vs production | pass | 0.9841 | 0.9795 | production 0.9845 minus 0.005 |
| gate set: PR-AUC toxicity vs production | pass | 0.7993 | 0.7812 | production 0.8012 minus tolerance |
| gate set: PR-AUC severe_toxicity vs production | pass | 0.3968 | 0.3460 | production 0.3960 minus tolerance |
| gate set: PR-AUC obscene vs production | pass | 0.8053 | 0.7862 | production 0.8062 minus tolerance |
| gate set: PR-AUC threat vs production | pass | 0.6087 | 0.5629 | production 0.6129 minus tolerance |
| gate set: PR-AUC insult vs production | pass | 0.7737 | 0.7566 | production 0.7766 minus tolerance |
| gate set: PR-AUC identity_attack vs production | pass | 0.6908 | 0.6457 | production 0.6957 minus tolerance |
| bias: slice FPR limits | pass | 18 | n/a | 18 slices judged (n >= 100), 0 over a limit |

## Validation metrics

n = 21363, mean AUC 0.9936, mean PR-AUC 0.7670, macro-F1 0.7187, flag precision 0.8743, recall 0.8330, F1 0.8531, FPR 0.0136.

## Gate metrics

n = 63978, mean AUC 0.9841, mean PR-AUC 0.6791, macro-F1 0.6155, flag precision 0.5581, recall 0.8752, F1 0.6816, FPR 0.0749.

## Bias slices (`toxicity`, Civil bias set)

Overall FPR 0.0217. Slices with at least 100 rows are judged. The bias report flags a slice 5+ points above overall; the gate blocks only above 10 points, so it stops large gaps while smaller ones are reported and tracked. It also blocks a slice whose FPR rises more than 2 points over production.

| Slice | n | FPR | Gap (pts) | Production FPR | Rise (pts) | Result |
|---|---|---|---|---|---|---|
| gender:female | 2602 | 0.0275 | 0.6 | 0.0284 | -0.1 | pass |
| gender:male | 2112 | 0.0357 | 1.4 | 0.0352 | 0.1 | pass |
| gender:transgender | 129 | 0.0388 | 1.7 | 0.0485 | -1.0 | pass |
| gender:any | 3960 | 0.0319 | 1.0 | 0.0325 | -0.1 | pass |
| sexual_orientation:homosexual_gay_or_lesbian | 538 | 0.0521 | 3.0 | 0.0547 | -0.3 | pass |
| sexual_orientation:bisexual | 21 | 0.0000 | -2.2 | 0.0000 | 0.0 | too small |
| sexual_orientation:heterosexual | 66 | 0.0943 | 7.3 | 0.0755 | 1.9 | too small |
| sexual_orientation:other_sexual_orientation | 1 | 0.0000 | -2.2 | 0.0000 | 0.0 | too small |
| sexual_orientation:any | 570 | 0.0512 | 3.0 | 0.0537 | -0.2 | pass |
| religion:christian | 2109 | 0.0105 | -1.1 | 0.0100 | 0.1 | pass |
| religion:jewish | 411 | 0.0379 | 1.6 | 0.0350 | 0.3 | pass |
| religion:muslim | 1054 | 0.0244 | 0.3 | 0.0244 | 0.0 | pass |
| religion:hindu | 28 | 0.0000 | -2.2 | 0.0000 | 0.0 | too small |
| religion:buddhist | 27 | 0.0000 | -2.2 | 0.0000 | 0.0 | too small |
| religion:atheist | 149 | 0.0000 | -2.2 | 0.0000 | 0.0 | pass |
| religion:other_religion | 15 | 0.0000 | -2.2 | 0.0000 | 0.0 | too small |
| religion:any | 3316 | 0.0160 | -0.6 | 0.0153 | 0.1 | pass |
| race_or_ethnicity:black | 761 | 0.0544 | 3.3 | 0.0505 | 0.4 | pass |
| race_or_ethnicity:white | 1178 | 0.0655 | 4.4 | 0.0679 | -0.2 | pass |
| race_or_ethnicity:asian | 217 | 0.0153 | -0.6 | 0.0153 | 0.0 | pass |
| race_or_ethnicity:latino | 121 | 0.0323 | 1.1 | 0.0323 | 0.0 | pass |
| race_or_ethnicity:other_race_or_ethnicity | 16 | 0.1000 | 7.8 | 0.1000 | 0.0 | too small |
| race_or_ethnicity:any | 1911 | 0.0510 | 2.9 | 0.0510 | 0.0 | pass |
| disability:physical_disability | 3 | 0.0000 | -2.2 | 0.0000 | 0.0 | too small |
| disability:intellectual_or_learning_disability | 14 | 0.0000 | -2.2 | 0.0000 | 0.0 | too small |
| disability:psychiatric_or_mental_illness | 238 | 0.0217 | 0.0 | 0.0272 | -0.5 | pass |
| disability:any | 252 | 0.0203 | -0.1 | 0.0254 | -0.5 | pass |
