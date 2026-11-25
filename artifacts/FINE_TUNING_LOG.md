# P.O.S.E. Fine-Tuning Log

Date: 2026-11-24  
Dataset: 6 participants, 2 sessions each; participant-level split  
Split: train `p01,p02,p04,p06`; validation `p03`; test `p05`  
Training device: NVIDIA GeForce RTX 3080 via CUDA 12.8  

## Important interpretation note

The test set contains only one participant (`p05`). The test score is therefore useful as a held-out smoke check, but it is not a stable estimate of real-world performance. Model selection should use validation or participant-level cross-validation; choosing the best run by test F1 is optimistic.

## Runs

| Run | Change from default | Best validation mean fault F1 | Test mean fault F1 | Test exact match | Test good-posture F1 | False alerts / 10 min |
|---|---|---:|---:|---:|---:|---:|
| `tcn_cuda_v1` | Baseline: LR `0.002`, window `45`, 60-epoch ceiling, patience `12` | 0.466 | 0.679 | 0.513 | 0.617 | 3.52 |
| `ft_lr5e4` | LR `0.0005`, 80-epoch ceiling, patience `20` | 0.564 | 0.619 | 0.420 | 0.380 | 5.87 |
| `ft_window60` | Window `60` frames, LR `0.0005`, 80-epoch ceiling, patience `20` | 0.563 | **0.693** | **0.526** | 0.606 | **2.94** |
| `ft_lr3e4` | LR `0.0003`, 80-epoch ceiling, patience `20` | **0.580** | 0.660 | 0.508 | 0.585 | 4.70 |

## Run summaries

### `tcn_cuda_v1` — baseline

The default model reached its best validation score at epoch 0 and stopped after epoch 12 because later epochs did not improve validation F1. It achieved a test mean fault F1 of `0.679`, with especially strong `slouched` and `transient` detection but weaker `perched_edge` recall.

### `ft_lr5e4` — lower learning rate

Reducing the learning rate from `0.002` to `0.0005` and allowing more patience improved validation F1 from `0.466` to `0.564`. It did not transfer to the held-out participant: test F1 fell to `0.619`, suggesting that the validation participant favored this setting but the result was not robust.

### `ft_window60` — longer temporal context

Expanding the input from 45 frames to 60 frames gives the model roughly four seconds of history and matches its 61-frame receptive field more closely. This produced the best observed test result (`0.693`) and the fewest false alerts, although its validation score was slightly below the lower-learning-rate run; because the test has one participant, this should be treated as promising rather than conclusive.

### `ft_lr3e4` — more conservative learning rate

The `0.0003` learning rate produced the best validation score (`0.580`), making it the most defensible selection under the current protocol. Its test F1 was `0.660`, below the baseline and the 60-frame exploratory run, illustrating the instability caused by having only one validation and one test participant.

## What the scores indicate

The overall F1 is not yet strong enough to claim reliable posture correction in deployment. The per-fault results show that the model learns `slouched` and `forward_head` reasonably well, while `perched_edge` has very low recall and `rounded_shoulders` remains substantially harder; a single aggregate F1 hides those differences.

## Highest-impact dataset improvements

1. **Add participants before adding more model complexity.** Move from 6 toward at least 12–20 participants, with both left/right sessions and participant-held-out evaluation. More people matter more than additional epochs here.
2. **Balance difficult labels.** Add more clean, repeated examples of `perched_edge` and `rounded_shoulders`, including isolated examples and combinations. Keep the duration and number of examples comparable to `good`.
3. **Improve label precision.** Review the start/end boundaries around transitions and remove ambiguous frames. Use the clap/sync alignment consistently and inspect short transition regions as `transient` or unlabeled rather than forcing a posture label.
4. **Capture realistic variation.** Vary chair type, clothing, lighting, camera height/yaw, laptop/phone use, body shape, and distance while preserving a clear side view.
5. **Define observable criteria more tightly.** In particular, specify measurable side-view criteria for `rounded_shoulders` and `perched_edge`; if annotators cannot agree from the video, the model cannot learn a stable target.
6. **Use multiple independent labels or adjudication.** Have two people label a subset, calculate agreement, and resolve disagreements before training. This identifies whether the F1 ceiling is caused by noisy labels.
7. **Use cross-validation and threshold calibration.** With only one validation person, results are noisy. Rotate held-out participants and tune per-fault thresholds on validation folds, especially for alert behavior.
8. **Check leakage and session correlation.** Keep all sessions from a participant in one split, and ensure near-duplicate protocol segments or repeated takes do not cross splits.

## Recommended next experiment

Keep the 60-frame window as the current candidate, but do not declare it final. First create participant-level cross-validation across the six participants, then tune per-fault thresholds and report mean/std F1 across held-out participants; collect more `perched_edge` and `rounded_shoulders` data in parallel.
