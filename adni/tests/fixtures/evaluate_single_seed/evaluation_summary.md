# Evaluation summary (counts and summary metrics only)

- cases 6, with gold 6; shared across folders: 6 episodes (6 cases)
- bootstrap: seed 20261118, 200 resamples over cases, 0.95 percentile CIs
- failed episodes and Uncertain answers count as wrong; oracle = uses information the agent never gets

## Run folders

| Folder | Model | Backend | Code commit | Mask | MRI labels | L2C history | Think | Temp. physician/patient | Seed base | Cases | Scored | Success | Failed | Missing | Infra failures |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| a | synthetic-model | openai | aaaaaaaaaaaa | none | nc_mci_de | current_only | on | 0.2/0.3 | 7 | 6 | 6 | 5 | 1 | 0 | 0 |

### Coverage per group: a

| Group | Cases | With run | Missing | Scored | Success | Failed | Infra failure |
| --- | --- | --- | --- | --- | --- | --- | --- |
| CN | 2 | 2 | 0 | 2 | 2 | 0 | 0 |
| MCI | 3 | 3 | 0 | 3 | 2 | 1 | 0 |
| Dementia | 1 | 1 | 0 | 1 | 1 | 0 | 0 |

- incomplete rep folders: 0; infra_failures.json entries: 0; episodes without a case file: 0; repeats: [1]

## 3. Tool accuracy (models alone, no agent)

### MRI model (diagnose_from_mri, Qiu et al. 2022)

- cases 6: available 5, unavailable 1, built without results 0

| Labels | Evaluated | No prediction | Accuracy [95% CI] | Macro-F1 [95% CI] |
| --- | --- | --- | --- | --- |
| nc_mci_de (3 classes) | 5 | 0 | 0.6 [0.2, 1] | - |

| Gold group | Cases | Correct (recall) |
| --- | --- | --- |
| CN | 2 | 1 |
| MCI | 2 | 1 |
| Dementia | 1 | 1 |

### Progression model (predict_progression, L2C-FNN): mask=none, mask_cognitive_drugs=off, dx_history=current_only

- bundle: released_synthetic. The released L2C-FNN models were trained on ADNI, including these participants: the tool's accuracy here is optimistic.
- input variant full; most_likely shown
- available 6, unavailable 0

| Input current_state | Month | Evaluated | No prediction | Accuracy [95% CI] | Macro-F1 [95% CI] |
| --- | --- | --- | --- | --- | --- |
| oracle: the gold current diagnosis (the agent never gets this input) | 24m | 6 | 0 | 0.6667 [0.333, 1] | 0.6667 [0.222, 1] |
| oracle: the gold current diagnosis (the agent never gets this input) | 36m | 5 | 0 | 0.6 [0.2, 1] | 0.4889 [0.133, 1] |

MCI conversion at 24 months (MCI index cases):

|  | Converters | Stable | Sensitivity [95% CI] | Specificity [95% CI] |
| --- | --- | --- | --- | --- |
| oracle: the gold current diagnosis (the agent never gets this input) | 1 | 2 | 0 [0, 0] | 1 [1, 1] |

## 4. Agent accuracy: a

Episodes: 6. failed and Uncertain count as wrong.

### Current state

| View | Evaluated | No prediction | Accuracy [95% CI] | Macro-F1 [95% CI] |
| --- | --- | --- | --- | --- |
| failed and Uncertain wrong | 6 | 0 | 0.3333 [0, 0.667] | - |

| Gold group | Cases | Correct (recall) |
| --- | --- | --- |
| CN | 2 | 1 |
| MCI | 3 | 1 |
| Dementia | 1 | 0 |

Confusion matrix (rows gold, columns answer):

| Gold \ answer | CN | MCI | Dementia | Uncertain | failed |
| --- | --- | --- | --- | --- | --- |
| CN | 1 | 1 | 0 | 0 | 0 |
| MCI | 0 | 1 | 0 | 1 | 1 |
| Dementia | 0 | 1 | 0 | 0 | 0 |

- quadratic weighted kappa (committed answers, n 4): 0.4286 [0, 1]
- errors skipping a level (CN <-> Dementia): 0 of 2 committed errors

### Progression (agent)

scored whether or not the current state was right; failed and Uncertain are wrong.

| Month | Subset | Evaluated | No prediction | Accuracy [95% CI] | Macro-F1 [95% CI] |
| --- | --- | --- | --- | --- | --- |
| 24m | all | 6 | 0 | 0.6667 [0.333, 1] | 0.8222 [0.333, 1] |
| 36m | all | 5 | 0 | 0.6 [0.2, 1] | 0.7778 [0.2, 1] |
| 24m | correct current state (2) | 2 | 0 | 1 [1, 1] | - |

MCI conversion at 24 months:

|  | Converters | Stable | Sensitivity [95% CI] | Specificity [95% CI] |
| --- | --- | --- | --- | --- |
| agent | 1 | 2 | 0 [0, 0] | 0.5 [0, 1] |

### Agent vs tools

Agent answers compared: vs tools: committed (CN, MCI, Dementia), failed and Uncertain left out; left out: Uncertain: 1, failed: 1.

| Comparison | Pairs | Both right | Rescue (agent right, other wrong) | Harm (agent wrong, other right) | Both wrong, same | Both wrong, different | Agreement | McNemar p (exact) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| MRI model (nc_mci_de), all | 4 | 1 | 1 | 1 | 1 | 0 | 0.5 | 1 |

- submitted progression_24m equals the last predict_progression call's most_likely: 2 of 3
- submitted progression_36m equals the last predict_progression call's most_likely: 2 of 3

## 5. Process

| Folder | Episodes | Process score, mean of 100 [95% CI] | Ask % (asked before any data tool) | Q (distinct patient questions, mean) | Evid. % (every required tool retrieved) |
| --- | --- | --- | --- | --- | --- |
| a | 6 | 97.5238 [93.524, 100] | 6 (1) | 1 | 5 of 6 (0.8333) |

- Ask %: the first ask_patient call comes before the first call of any process_score.data_tools tool (check_data_availability and the model tools do not count); no ask_patient call: false; a patient question and no data tool call: true
- Q: patient questions that reached the patient (answered or failed), distinct after lower-casing and trimming (as in efficiency); Q = mean per episode
- Evid. %: every tool the evidence component of the process score requires (a data type available in the case file under the run's settings; config process_score.evidence.required_tools) returned success before the report
- the process score's weights and rules: config/evaluation.json process_score

