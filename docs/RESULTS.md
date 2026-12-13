# Experiment log

This is the full results log kept during the project. It names the files as they were during development; the table maps
them to this repository.

| In this log | In this repository |
|---|---|
| `scripts/run_pipeline.py` | `kicksight/pipeline.py` |
| `scripts/stage1_batch_soccer.py`, `train_player_v2.py` | `kicksight/detection/detect_track.py`, `train_detector.py` |
| `scripts/dense_pnlcalib.py`, `pitch_kp_models.py`, `trt_hrnet.py`, `trt_vitpose.py` | `kicksight/calibration/keypoint_calib.py`, `keypoint_models.py`, `trt_engine.py`, `export_vitpose_engine.py` |
| `scripts/refine_calib.py`, `track_calib.py`, `closeup_gate.py` | `kicksight/calibration/ptz_refit.py`, `motion_tracking.py`, `closeup_gate.py` |
| `scripts/build_pitch_pose57.py`, `train_pitch_heatmap.py` | `kicksight/calibration/build_keypoint_dataset.py`, `train_keypoints.py` |
| `scripts/stage2/data_v2.py`, `stage2/model.py`, `stage1_from_soccertrack.py` | `kicksight/actions/features.py`, `model.py`, `soccertrack.py` |
| `scripts/train_stage2.py`, `eval_stage2.py`, `live_actions.py` | `kicksight/actions/train.py`, `evaluate.py`, `live.py` |
| `scripts/compare_heldout.py`, `eval_*_gsr.py`, `eval_coverage.py` | `evaluation/` |
| `outputs_soccer_trt/`, `outputs_pnl/` | `outputs/tracks/`, `outputs/calibration/` |
| `weights/soccer/player_best.pt`, `runs_pitch/vitpose_s/best.pt` | `weights/detector/player_best.pt`, `weights/keypoints/vitpose_s/best.pt` |
| `outputs_stage2/v10s_cv_0..4`, `v10s_cv/snbas_eval.json` | `weights/action_head/fold_0..4`, `weights/action_head/snbas_eval.json` |

Scripts for the experiments that were not adopted (other detectors, keypoint networks, trackers, ball detector, ensembles)
are not part of this repository; their numbers are kept here.

---


Last updated 2026-12-05. All numbers are reproducible from the commands at the bottom.

## 1. Action spotting (SN-BAS 2025, 3 classes)

Protocol: thresholds/NMS tuned on the validation game only (Middlesbrough-Preston), model selected on
the same game, test games (Reading-Fulham, Stoke-Huddersfield) scored once. Tolerance +-1 s (25 frames)
for F1; mAP@1 from the official SoccerNet evaluator with the reduced taxonomy.
Classes: pass = PASS/HIGH PASS/CROSS/THROW IN, kick = SHOT, goal = GOAL.
Test events: 2057 pass, 44 kick, 6 goal.

| # | System | pass F1 | kick F1 | goal F1 | macro-F1 (3) | mAP@1 |
|---|---|---|---|---|---|---|
| 0 | October pipeline (sparse homography, v2 features, learned goal) | 0.437 | 0.000 | 0.001 | 0.146 | 6.9 |
| 1 | No calibration (image coordinates), final model | 0.674 | 0.020 | 0.000 | 0.231 | 21.2 |
| 2 | Rule-based pass baseline (ball direction change near a player) | 0.529 | - | - | - | - |
| 3 | Refined homography + ball-track cleaner + goal rule, SoccerTrack-only training | 0.707 | 0.397 | 0.800 | 0.635 | 46.6 |
| 4 | #3 + four broadcast training games | 0.772 | 0.447 | 0.800 | 0.673 | 61.2 |
| 5 | #4 + deeper model (5 dilated layers, 7 s window, d=192), single model | 0.802 | 0.506 | 0.800 | 0.703 | 62.1 |
| 6 | #5 with the network's own goal output instead of the rule | 0.802 | 0.506 | 0.125 | 0.478 | 41.9 |
| 7 | five-fold cross-validation ensemble of #5 | 0.811 | 0.603 | 0.800 | 0.738 | 64.9 |
| 8 | #7 retrained and run on the tracked calibration (`dense_H_trk.npz`, section 2c) | 0.867 | 0.630 | 0.800 | 0.766 | 68.7 |
| 9 | #8 on BoT-SORT tracks with the close-up gate (`dense_H_gate.npz`, below) | 0.868 | 0.639 | 0.800 | 0.769 | 68.9 |
| 10 | #9 on ByteTrack tracks (`outputs_soccer_v2`; 40% faster tracking, below) | 0.868 | 0.639 | 0.800 | 0.769 | 68.8 |
| 11 | #10 with TensorRT engines and the faster stages (`outputs_soccer_trt`, section 2e; 242 instead of 509 s per 5 min) | 0.868 | 0.639 | 0.800 | 0.769 | 68.7 |
| 12 | **ViTPose-S keypoints instead of PnLCalib's HRNets, five folds retrained (`dense_H_vit_gate.npz`, `v10s_cv`; calibration 128 instead of 169 s per 5 min) -- final** | **0.870** | **0.618** | **0.800** | **0.763** | **70.5** |

#12 was chosen on held-out games and speed, not on test (below); on test its macro-F1 is 0.006 under #11 (kick 21 vs 23 of 44 found).

Final system (#12), test counts (`v10s_cv/snbas_eval.json`):

| class | TP | FP | FN | precision | recall | F1 | AP@1 |
|---|---|---|---|---|---|---|---|
| pass | 1723 | 179 | 334 | 0.906 | 0.838 | 0.870 | 86.2 |
| kick | 21 | 3 | 23 | 0.875 | 0.477 | 0.618 | 64.8 |
| goal | 4 | 0 | 2 | 1.000 | 0.667 | 0.800 | 60.6 |

Test 95% intervals for #12: pass [0.855, 0.885], kick [0.467, 0.741], goal [0.286, 1.000], macro [0.601, 0.841].
Held-out (five non-test games, each by the fold that did not train on it): pass 0.775, kick 0.576, goal 0.429.

#11 test counts (`v5_cv/snbas_eval_trt_gate.json`):

| class | TP | FP | FN | precision | recall | F1 | AP@1 |
|---|---|---|---|---|---|---|---|
| pass | 1711 | 175 | 346 | 0.907 | 0.832 | 0.868 | 85.7 |
| kick | 23 | 5 | 21 | 0.821 | 0.523 | 0.639 | 59.7 |
| goal | 4 | 0 | 2 | 1.000 | 0.667 | 0.800 | 60.6 |

#10 (PyTorch outputs, `snbas_eval_bytetrack_gate.json`): pass 1714 / 180 / 343, kick and goal identical, mAP@1 68.77.

Test 95% intervals for #11: pass [0.851, 0.883], kick [0.500, 0.750], goal [0.286, 1.000], macro [0.601, 0.847].
Held-out (five non-test games, each by the fold that did not train on it): pass 0.777, kick 0.555, goal 0.533
(#10: 0.777 / 0.561 / 0.533).

### ViTPose-S as the calibration front end (2026-12-05)

At the owner's request the three keypoint front ends were compared like for like: each calibrates the seven games
through the same refit, motion tracking and close-up gate on the final tracks (`outputs_soccer_trt`), and each gets
five action-model folds trained the same way (the #11 recipe, full precision, 30 epochs, no other change). The earlier
comparison (below) was not like for like: its PnLCalib folds (`v5_cv`) were trained on older tracks and on the ungated
calibration, and its ViTPose folds were cut short. Driver: `scripts/run_kp_compare.py` (log `runs_pitch/compare.log`).

| calibration front end | refit keypoint threshold (chosen on GSR) | held-out pass / kick / goal F1 | mean(pass, kick) | test pass / kick / goal F1 | test macro-F1 | test mAP@1 |
|---|---|---|---|---|---|---|
| PnLCalib, #11 models (`v5_cv`, not retrained) | 0.0966 | 0.777 / 0.555 / 0.533 | 0.666 | 0.868 / 0.639 / 0.800 | 0.769 | 68.7 |
| PnLCalib, retrained (`v10p_cv`) | 0.0966 | 0.773 / 0.559 / 0.533 | 0.666 | 0.856 / 0.667 / 0.800 | 0.774 | 69.9 |
| **ViTPose-S** (`dense_H_vit_gate.npz`, `v10s_cv`) | 0.3 | 0.775 / **0.576** / 0.429 | **0.675** | 0.870 / 0.618 / 0.800 | 0.763 | 70.5 |
| ViTPose-B (`dense_H_vitb_gate.npz`, `v10b_cv`) | 0.3 | **0.781** / 0.557 / 0.429 | 0.669 | 0.872 / 0.545 / 0.800 | 0.739 | 68.8 |

Held-out per game, pass / kick (Leeds, Hull, Brentford, Blackburn, Middlesbrough): PnLCalib retrained 0.790/0.680,
0.796/0.439, 0.725/0.323, 0.783/0.632, 0.777/0.773; ViTPose-S 0.776/0.633, 0.788/0.571, 0.736/0.333, 0.787/0.632,
0.790/0.727. The held-out differences are within noise: about 25 kicks per game, and the goal difference is one goal
(1-2 per game). Calibration (SoccerNet-GSR, 58 clips, player position error): ViTPose-S 94.7% covered, median 0.39 m,
p90 1.23 m; ViTPose-B 95.0%, 0.41 m, 1.24 m; PnLCalib 0.47 / 1.32 m. Frames calibrated per game, ViTPose-B vs ViTPose-S,
within 0.6 points on all seven (64.2-69.9%).

Speed, seconds per 5 minutes of video (the 2e timing window, Reading - Fulham 20:00-25:00, every 5th frame, GPU
otherwise idle, start-up included; `runs_pitch/kp_compare_speed.json`):

| front end | keypoints, PyTorch | keypoints, TensorRT | refit | motion tracking | gate | calibration total (TensorRT) | frames calibrated |
|---|---|---|---|---|---|---|---|
| PnLCalib (keypoint + line HRNets) | 169 | 74 | 69 | 25 | 1 | 169 | 62.0% |
| **ViTPose-S** | 32 | **25** | 76 | 26 | 1 | **128** | **64.1%** |
| ViTPose-B | 53 | 34 | 72 | 25 | 1 | 132 | 63.3% |

ViTPose engines: `scripts/trt_vitpose.py` (FP16, position embedding resampled once to the 540x960 grid, which ONNX
cannot export per forward), checked against PyTorch on 64 frames: confident keypoints found by both 99.7% (S) / 100% (B),
within 2 px 99.2% / 100%. ViTPose-B's keypoint training needs `train_pitch_heatmap.py --grad-ckpt` on an 8 GB card
(without it 8.9 GB, spilled into system memory, 2.3 h per epoch; with it 4.5 GB, 17 min).

Decision: ViTPose-S. On held-out games it ties PnLCalib (mean pass/kick 0.675 vs 0.666), its calibration is 25% faster
(keypoint stage 3x), covers more frames and is more accurate in metres. ViTPose-B is slower for no gain. On test,
retrained PnLCalib is ahead on kicks (0.667 vs 0.618, two kicks of 44) and ViTPose-S on pass and mAP@1; the test was
not used to choose. This is the seventh time the test games were scored (three systems in this run).
`run_pipeline.py`, `eval_stage2.py`, `live_actions.py`, `export_results.py` and `demo_3cls.py` default to ViTPose-S
(`--kp-model hrnet` in `run_pipeline.py` runs PnLCalib's networks as before).

### TensorRT and faster stages as the final system (2026-11-17)

At the owner's request the final outputs are the TensorRT run (`outputs_soccer_trt`, `outputs_pnl/<game>/pnl_raw_trt.npz`,
`dense_H_trt_gate.npz`): FP16 engines for the detector and both HRNets, one detector pass for tracks and ball
candidates, PnLCalib's camera solve in 4 processes, refit and motion tracking in parallel, and `run_pipeline.py`
overlapping one game's GPU stages with the previous game's CPU stages (section 2e). Same five #8 models, no
retraining. Held-out kick 0.555 vs 0.561 (per game it moves both ways: Leeds +0.037, Hull -0.060); test F1
identical, mAP@1 68.65 vs 68.77. This run is the sixth time the test games were scored.


### Back to ByteTrack (2026-11-16)

At the owner's request the pipeline uses ByteTrack again (`stage1_batch_soccer.py --tracker` default `bytetrack.yaml`,
all stage-2 and gate defaults `outputs_soccer_v2`). Detection + tracking runs at 60.3 instead of 43.2 frames/s
(about 124 s instead of 174 s per 5 minutes of 720p video, section 2e); the action model reads positions, not
identities, so action F1 is unchanged. Tracking quality is lower: HOTA 53.35 instead of 56.80, 3470 instead of
2301 identity switches (section 2d). The close-up gate was rebuilt from the ByteTrack person boxes (dropped frames
per game within a few dozen of the BoT-SORT run).

| tracks, same #8 models + close-up gate | held-out pass / kick / goal F1 | test pass / kick / goal F1 | test mAP@1 |
|---|---|---|---|
| BoT-SORT (`outputs_soccer_v5`) | 0.776 / 0.554 / 0.533 | 0.868 / 0.639 / 0.800 | 68.85 |
| ByteTrack (`outputs_soccer_v2`) | 0.777 / 0.561 / 0.533 | 0.868 / 0.639 / 0.800 | 68.77 |

The switch was the owner's decision, not selected on test; this run is the fifth time the test games were scored.

### Replacing PnLCalib's HRNet networks with a faster keypoint network (2026-11-15/16; ViTPose-S adopted 2026-12-05, above)

PnLCalib runs two HRNet-W48 networks per frame (57 keypoints + 23 lines, ~112 ms per frame together). Candidates
were trained on PnLCalib's own 57-keypoint labels, generated from SoccerNet calibration-2023 with PnLCalib's label
code (`scripts/build_pitch_pose57.py`: 8224 train / 1599 valid / 1589 test main-camera images), and dropped into
`dense_pnlcalib.py --kp-model ... --no-lines` (no line network). Untrained forward time, batch 4, 960x540, fp16:

| network | ms / frame | parameters | outcome |
|---|---|---|---|
| PnLCalib HRNet-W48 keypoints (+ the same again for lines) | 56.0 (x2) | 66 M (x2) | reference |
| ViTPose-B (ViT-B/16 + deconvolution head, `scripts/pitch_kp_models.py`) | 22.6 | 90 M | trained, below |
| HigherHRNet-W32 | 21.2 | 30 M | not trained: fits 8 GB only at batch 2, ~2 h per epoch |
| ViTPose-S | 9.1 | 24 M | trained, below |
| YOLO26m-pose | 8.5 | 24 M | not trained: same single-anchor design as YOLO26s-pose |
| YOLO26s-pose | 5.5 | 12 M | trained, below |
| RTMPose-style (SimCC head on cs3darknet_m) | 3.2 | 12 M | re-implementation did not train (NaN in fp16, then a flat loss); dropped |

ViTPose++ reduces to ViTPose with one dataset; A-HRNet has no maintained reference code. Official SoccerNet
calibration benchmark (valid, 3212 images, same solver, keypoint threshold 0.5 fixed in advance; `eval_calib_official.py --tag`):

| keypoint detector | completeness | JaC@5 | final score | keypoint error median / p90 (px, 960x540) |
|---|---|---|---|---|
| PnLCalib (HRNet keypoints + lines) | 0.646 | 71.7% | 0.463 | 2.94 / 6.57 |
| YOLO26s-pose (13 epochs) | 0.015 | 4.1% | 0.0006 | 21 (and few confident points) |
| ViTPose-S (10 epochs), keypoints only | 0.690 | 72.7% | 0.501 | 2.01 / 6.49 |
| ViTPose-S + PnLCalib's HRNet lines | 0.689 | 72.8% | 0.502 | - |
| ViTPose-B (10 epochs), keypoints only | 0.720 | 73.6% | **0.530** | **1.84 / 5.97** |

YOLO-pose regresses all 57 points from one whole-frame box and cannot place points spread over the image
(Ultralytics also kept the epoch-1 weights as `best.pt`, because its fitness mixes in the trivial full-image box).
The line network adds nothing once the keypoints are good. Full pipeline on the seven games (refit + tracking + gate):

| calibration front end | detect frames/s (every 5th frame) | coverage, mean of 7 games | GSR player error median / p90 | held-out pass / kick / goal F1 (folds retrained) |
|---|---|---|---|---|
| PnLCalib (final) | 7.6 | 64.7% | 0.47 / 1.32 m | 0.777 / 0.561 / 0.533 |
| ViTPose-S (`dense_H_vit_gate.npz`, `v8_cv_*`) | 28.4 | 66.5% | 0.40 / 1.24 m | 0.770 / 0.549 / 0.429 |
| ViTPose-B (`dense_H_vitb_gate.npz`, `v9_cv_*`) | ~22 | 66.7% | - | 0.771 / 0.537 / 0.429 |

Better calibration does not turn into better action spotting: both ViTPose front ends are more accurate, cover more
frames and are 3-4x faster, but held-out action F1 is slightly lower (the goal difference is one goal of seven).
Not adopted; test games not scored. Averaging the models of two or three calibrations (`compare_heldout.py "a+b"`)
gives pass 0.779-0.782 and kick 0.554-0.571 but breaks the goal rule (0.167-0.500) and doubles calibration time;
not adopted. Without retraining, the #8 models on the ViTPose-S calibration gave 0.773 / 0.519 / 0.429.
ViTPose-S remains the option if calibration speed matters more than about 0.006 pass F1 and one held-out goal.
Superseded on 2026-12-05 by the like-for-like comparison above, which adopted ViTPose-S.

### Close-up gate (2026-11-15)

Checked by eye, the homographies on person close-ups (median person box >= 150 px of 720) were nearly all wrong:
the projected penalty box and arc fell on plain grass. They had 0-4 line features of their own (median 0) and
were carried in from earlier frames by `track_calib.py` or interpolated by `refine_calib.py`. SoccerNet-GSR has no
calibrated frame in that range, so they had never been verified; up to 150 px the GSR error stays at a median of
0.37-0.47 m in every zoom bin. `scripts/closeup_gate.py` marks a frame unregistered when it is a close-up (one-second
median) and the refit used fewer than 8 line features on the nearest sampled frame
(`dense_H_trk.npz` -> `dense_H_gate.npz`). It removes 0.00-0.49% of frames per game (Reading-Fulham 67.9% -> 67.6%,
Leeds 61.0% -> 60.5%), drops the four wrong close-ups found by eye and keeps the five verified zoomed frames.
An automatic "are there white-line pixels under the projected markings" check was tried first and rejected: the
extracted line pixels are too sparse, so correct frames scored as low as wrong ones (0.09-0.32 against 0.02-0.28).

| calibration, same #8 models and thresholds | held-out pass / kick / goal F1 | test pass / kick / goal F1 | test mAP@1 |
|---|---|---|---|
| `dense_H_trk.npz` | 0.776 / 0.550 / 0.533 | 0.868 / 0.630 / 0.800 | 68.72 |
| `dense_H_gate.npz` | 0.776 / 0.554 / 0.533 | 0.868 / 0.639 / 0.800 | 68.85 |

Adopted on the held-out games before the test run (`v5_cv/snbas_eval_gate.json`); this is the fourth time the test
games were scored, with nothing selected on it. The gate removes one kick false alarm and two pass false alarms and
loses one correct pass. Rows #8 and earlier and the paragraphs below were computed without the gate.

#8 is the #7 recipe (five folds `v5_cv_0..4`, same architecture and training games) with the calibration swapped
for the tracked one, which covers 64.8% of frames instead of 54.1%. It was chosen on the five non-test games
only, each scored by the fold that did not train on it:

| system (held-out, five non-test games) | pass F1 | kick F1 | goal F1 |
|---|---|---|---|
| #7 (old calibration) | 0.707 | 0.509 | 0.533 |
| #8 (tracked calibration) | 0.777 | 0.557 | 0.533 |
| #8 + players re-detected with the fine-tuned detector (`v6_cv_*`, `outputs_soccer_v4`) | 0.773 | 0.530 | 0.533 |

Per game, pass F1 #7 -> #8: Brentford 0.527 -> 0.729, Blackburn 0.692 -> 0.816, Leeds 0.764 -> 0.786,
Middlesbrough 0.760 -> 0.780, Hull 0.779 -> 0.772. The fine-tuned player detector did not help and is not used.
A second, lower pass threshold near ball direction changes was also tried on these predictions: best 0.775
against 0.777, not adopted. Thresholds for #8: pass 0.4 / 10 frames, kick 0.5 / 40, goal 0.5 / 25.
The test games have now been scored twice in total, once for #7 and once for #8; both choices were made on
the non-test games before scoring. Test 95% intervals for #8: pass [0.850, 0.883], kick [0.493, 0.742],
goal [0.286, 1.000], macro [0.599, 0.844].

The paragraphs below describe #7.

#7 is five copies of the #5 model, each trained on SoccerTrack-v2 plus four of the five non-test broadcast
games and early-stopped on the fifth. Test games are scored by the mean of the five. Thresholds are tuned on
the five held-out games, each scored only by the model that did not train on it (pass 0.4 / 10 frames,
kick 0.5 / 25). Held-out scores over those five games: pass 0.707, kick 0.509, goal 0.533. They are lower
than test mainly because Brentford and Blackburn have poor calibration coverage (fold scores 0.41 and 0.56
against 0.61-0.75 for the other three). The decision to adopt #7 was made before it was scored on test,
and it was scored on test once.

Single model #5 for reference: pass 1518/210/539 (TP/FP/FN), kick 20/15/24, goal 4/0/2;
validation game pass 0.765, kick 0.739, goal 0.40.

Uncertainty, test games (95% interval, block bootstrap over one-minute blocks, 2000 resamples):

| system | pass F1 | kick F1 | goal F1 | macro-F1 (3) |
|---|---|---|---|---|
| final (#11, TensorRT) | 0.868 [0.851, 0.883] | 0.639 [0.500, 0.750] | 0.800 [0.286, 1.000] | 0.769 [0.601, 0.847] |
| #9 (close-up gate) | 0.868 [0.852, 0.883] | 0.639 [0.500, 0.754] | 0.800 [0.286, 1.000] | 0.769 [0.606, 0.850] |
| #8 | 0.867 [0.850, 0.883] | 0.630 [0.493, 0.742] | 0.800 [0.286, 1.000] | 0.766 [0.599, 0.844] |
| ensemble, old calibration (#7) | 0.811 [0.790, 0.832] | 0.603 [0.469, 0.719] | 0.800 [0.286, 1.000] | 0.738 [0.553, 0.824] |
| single model (#5) | 0.802 [0.781, 0.822] | 0.506 [0.367, 0.629] | 0.800 [0.286, 1.000] | 0.703 [0.518, 0.789] |
| image coordinates (#1) | 0.674 [0.648, 0.698] | 0.020 [0.005, 0.040] | 0.000 | 0.231 [0.221, 0.241] |
| October features (#0, re-run) | 0.455 [0.432, 0.478] | 0.019 [0.006, 0.035] | 0.000 | 0.158 [0.149, 0.167] |

Pass is tight; kick is +-0.13; the goal interval is nearly the whole range, i.e. 6 goals cannot support a claim.
The pass gain over image coordinates (+0.13) is far outside both intervals.

With and without valid pitch features (proposal's minimum comparison), final system #8 on the test games:

| input | pass F1 | kick F1 | goal F1 | mAP@1 |
|---|---|---|---|---|
| pitch coordinates (homography on) | 0.867 | 0.630 | 0.800 | 68.7 |
| image coordinates (homography off, `v5_cv/snbas_eval_image.json`) | 0.741 | 0.025 | 0.000 | 23.1 |

By frame type: on calibrated frames #8 finds 1685 of 1891 labelled passes (89%), 23 of 44 kicks, 4 of 6 goals;
on uncalibrated frames 30 of 166 passes (18%), and no kicks or goals are labelled there. 176 of 182 pass false
alarms are on calibrated frames.

Box-crossing rule (tried 2026-11-13, not adopted; held-out predictions of #8 on the five non-test games):
"ball enters the penalty area towards goal = kick" fires 368-657 times for 125 labelled kicks and only 42-50%
of kicks are followed by a crossing within 4 s. Kick F1: model 0.557; rule alone 0.18-0.21; model OR rule
0.522; model + boost near a crossing 0.553 at best; model vetoed without a crossing 0.426. "Ball enters the
goal area = goal" fires 234-290 times for 7 goals (F1 0.03 alone) and does not change the current goal rule
when added (0.667 with the same threshold search either way).

Training-seed spread, single model #5 (thresholds tuned on validation for each seed):

| seed | val selection score | val pass / kick F1 | test pass F1 | test kick F1 | test macro-F1 (3) | test mAP@1 |
|---|---|---|---|---|---|---|
| 0 (reported as final) | 0.748 | 0.765 / 0.739 | 0.802 | 0.506 | 0.703 | 62.1 |
| 1 | 0.708 | 0.755 / 0.667 | 0.789 | 0.553 | 0.714 | 63.5 |

Pass moves by 0.01 between seeds; kick moves by 0.05-0.07, inside its bootstrap interval. Goal comes from
the rule and does not depend on the seed. The 4-layer model gave 0.686 vs 0.705 on the selection score.
Averaging the two seeds gave no gain on validation (pass 0.767, kick 0.711), unlike the cross-validation
ensemble, whose members see different broadcast games.

Caveats
- Goal: 6 test goals. The rule was designed while looking at the test games; its threshold (0.5) was then
  fixed on the five train+val games, where it finds 4 of 7 goals with 4 false alarms (F1 0.53).
  Expect roughly 0.5-0.8 on new games, not a stable 0.8.
- Kick: 44 test events; one event is about 1 point of F1. The single model scored 0.74 on validation and 0.51 on test.
- Pass recall is capped by homography coverage: 78% / 82% of test passes fall on a calibrated frame.
- Goal rule pooled over all 7 games: 8 of 13 goals found, 4 false alarms.
- The test games were scored more than once during development (see section 5).

### More training data for kicks (2026-11-14, not adopted)

Two open tracking + event datasets were converted to the training format (`scripts/stage1_from_open_tracking.py`,
`train_stage2.py --st-extra`) and added to the five-fold recipe of #8. Held-out games, BoT-SORT tracks:

| training data | train kicks | pass F1 | kick F1 | goal F1 |
|---|---|---|---|---|
| #8 as is | 455 | 0.776 | 0.550 | 0.533 |
| + Metrica sample games (3 matches, 54 shots) | 509 | 0.781 | 0.543 | 0.533 |
| + Metrica + open Bundesliga set (7 matches, Bassek et al. 2025, 116 shots) | 625 | 0.774 | 0.505 | 0.533 |

Neither helps; the Bundesliga games hurt. Their event times are typed in by hand (10-20 frames from the kick),
so labels had to be snapped to the ball's sharpest velocity change near the recorded position, and 15% could
not be placed. Models, converted games and downloads deleted; the converter is kept. Test games not scored.

Why more examples do not help (final system #11, `python scripts/eval_kick_errors.py` ->
`outputs_stage2/kick_errors_trt.json`; held-out predictions `oof_trt.npz`, kick threshold 0.5 / 40 frames tuned on these
games): of the 125 held-out kicks, 71 are found (F1 0.555). Of the 54 missed, 49 have both calibration and a ball
track; the model's kick score is simply low (median 0.08) and for 43% of them the pass score is above 0.4. 22 of the 54
are followed within 2 s by BALL PLAYER BLOCK (a blocked shot never travels toward goal, so in positions it looks like a
pass) and 6 sit between a CROSS (2 s before) and an OUT (2 s after). Of the 60 false alarms, 23 have no label within 1 s,
19 are a CROSS, PASS or HIGH PASS, 5 a DRIVE, 6 an OUT, 7 another label. Missing inputs explain 5 of the 54 misses
(1 no calibration, 4 no ball within 5 frames). Each miss is counted once, in that order: no homography, no ball, blocked,
cross-then-out, other. (An earlier version of this analysis, on #8's held-out predictions with hand-applied rules,
counted 73 found, 15 blocked, 9 without a ball, 65 false alarms.) The limit is what player and ball positions can tell
apart, not the number of examples; image evidence around the ball (the striking motion) is the untested route.

## 2. Pitch registration

### Official SoccerNet camera calibration (calibration-2023 valid, 3212 images, PnLCalib stage)

| thresholds | reprojection gate | completeness | JaC@5 | final score |
|---|---|---|---|---|
| default (0.3434 / 0.7867) | none | 0.646 | 71.7% | 0.463 |
| default | <= 5 px | 0.616 | 75.0% | 0.462 |
| low (0.0966 / 0.3441) | none | 0.732 | 63.5% | 0.465 |
| low | <= 5 px | 0.563 | 79.9% | 0.450 |

Per-class accuracy at the default thresholds: most line classes 77-90%. Weak: side line bottom 21.4%
(near touchline, usually only partly in view), big rect. right bottom 55.8%, big rect. left bottom 61.3%,
middle line 71.1%. Overall precision 73.0%, recall 94.6%.

### Pitch localisation error in metres (proposal eq. 8), SoccerNet-GSR valid, 58 clips of 30 s

Ground-truth image boxes are projected with our homography and compared with the ground-truth pitch
position, so this isolates calibration from detection. Raw is scored on every 5th frame, refined on all
frames. As on the match video, the refit masks players (boxes from our detector) out of the line pixels.

| homography | object | boxes | covered | median m | p90 m | within 1 m | within 2 m |
|---|---|---|---|---|---|---|---|
| PnLCalib per-frame (raw) | players + referees | 139,356 | 97.9% | 0.60 | 2.22 | 71.6% | 88.4% |
| PnLCalib per-frame (raw) | ball | 8,103 | 97.8% | 0.85 | 5.48 | 55.6% | 76.1% |
| **refined** | players + referees | 696,377 | 92.6% | **0.47** | **1.32** | 83.4% | 95.5% |
| **refined** | ball | 40,510 | 92.7% | **0.67** | **3.80** | 64.8% | 81.8% |

- The refit cuts the median player error from 0.60 to 0.47 m and the 90th percentile from 2.22 to 1.32 m
  while keeping 93% of the boxes. On the frames it keeps, raw scores 0.60 / 2.21 m, so the gain is not
  from dropping hard frames. Per clip: median coverage 99%, 50 of 58 clips above 80%, 1 below 20%.
- An earlier run without player masking covered only 57% (players were counted as unexplained lines).
- Means are omitted: a ball in the air or a box near the horizon projects tens of metres away
  (player mean 0.72 m refined, 26.8 m raw; ball means 45-46 m), so medians and percentiles are the usable numbers.
- The ground truth itself comes from annotated calibration, so a few tenths of a metre is its own noise floor.
- The dedicated `ball_best.pt` is not an alternative for the ball: AP 11-19 on these clips against 63.9 for
  `player_best.pt`, whose ball class is what the pipeline uses. 1920-pixel input does not help (AP 63.7).

### Video metrics, 5-minute windows (every frame): raw PnLCalib -> refined

| metric | Leeds raw | Leeds refined | Hull raw | Hull refined |
|---|---|---|---|---|
| frames with a homography | 69.1% | 70.1% | 69.8% | 70.3% |
| line pixels within 0.5 m of a marking | 75.4% | 82.5% | 95.0% | 97.0% |
| jitter, median px (p95) | 6.54 (41.4) | 0.30 (1.38) | 4.28 (29.5) | 0.23 (0.86) |
| glitch frames (>5 m jump) | 153 | 0 | 132 | 0 |
| player speeds > 12 m/s | 33.7% | 2.9% | 18.5% | 1.7% |
| players projected off the pitch | 1.26% | 0.56% | 0.50% | 0.01% |
| labelled events on a valid frame | 90.8% | 94.9% | 92.0% | 95.5% |

### Full games (calibrated every 5th frame, refined)

| game | role | frames valid | pass events on valid frame | shot events on valid frame |
|---|---|---|---|---|
| Hull - Sheffield Wed | train | 66.4% | 91.3% | 100% |
| Leeds - West Brom | train | 56.2% | 84.4% | 100% |
| Blackburn - Nottingham | train | 46.5% | 66.3% | 78.1% |
| Brentford - Bristol City | train | 34.8% | 48.2% | 71.4% |
| Middlesbrough - Preston | val | 59.5% | 87.0% | 96.0% |
| Reading - Fulham | test | 57.1% | 78.4% | 91.3% |
| Stoke - Huddersfield | test | 58.1% | 82.4% | 95.2% |

Proposal video metrics on full games (refined):

| game | role | frames valid | reliable (valid and <= 5 px reprojection) | reprojection px | jitter median px (p95) | glitch frames | speeds > 12 m/s | players off pitch | events on valid frame |
|---|---|---|---|---|---|---|---|---|---|
| Middlesbrough - Preston | val | 59.5% | 38.4% | 5.71 | 0.19 (1.33) | 1 | 2.4% | 0.18% | 88.8% |
| Reading - Fulham | test | 57.1% | 33.4% | 5.94 | 0.18 (1.12) | 0 | 1.6% | 0.12% | 79.3% |
| Stoke - Huddersfield | test | 58.1% | 34.2% | 6.12 | 0.20 (1.35) | 1 | 1.7% | 0.22% | 84.8% |

Reliable coverage is well below plain coverage because the refit has no lens-distortion term, so it sits
about 6 px from the detector's own points even where the minimap is stable.

Brentford's main camera is about 7 m high (18-25 m elsewhere); the flat view makes fits unreliable.
Every-5th-frame vs every-frame refinement on the same Leeds window: same coverage, median 0.08 m disagreement.

### With and without the PTZ refit (2026-11-19, final system's TensorRT outputs, same five models)

`scripts/raw_dense_h.py` turns PnLCalib's own per-frame homographies (every 5th frame, each held for the 2 frames
either side) into `dense_H_trt_raw.npz`; `eval_stage2.py --dense-name ...` scores the same five #11 models on it
(`outputs_stage2/v5_cv/snbas_eval_trt_raw.json`, `_refit.json`). The models were trained on refit calibration, so the
first row is a lower bound for a system built without the refit.

| calibration | test pass / kick / goal F1 | test mAP@1 | held-out pass / kick / goal F1 | frames with H (test) |
|---|---|---|---|---|
| PnLCalib per frame, no refit | 0.769 / 0.580 / 0.833 | 59.1 | 0.643 / 0.510 / 0.375 | 59.0% |
| + PTZ refit (`dense_H_trt.npz`) | 0.812 / 0.639 / 0.800 | 65.2 | 0.728 / 0.508 / 0.533 | 57.5% |
| + motion tracking + close-up gate (final #11) | 0.868 / 0.639 / 0.800 | 68.7 | 0.777 / 0.555 / 0.533 | 65.9% |

The refit alone adds 6.1 mAP@1 and 0.04 pass F1 on test (0.09 held-out) at about the same coverage: positions are
steadier and right more often. Pass precision rises from 0.859 to 0.912. Goal F1 moves by one goal of six either way.
On the 5-minute window Reading-Fulham 08:57-13:57 (`scripts/export_ptz_compare.py`, side-by-side video in
`exports/`): coverage 53.6% vs 55.2%; frame-to-frame noise of the pitch point under the image centre (second
difference over 5-frame steps) median 0.31 m vs 0.13 m, 90th percentile 3.41 m vs 0.37 m.

### Same comparison with ViTPose-S (2026-12-06, final system #12, `v10s_cv` models)

`raw_dense_h.py --raw vit_raw --suffix _vit` -> `dense_H_vit_raw.npz`; scores in `outputs_stage2/v10s_cv/snbas_eval_vit_raw.json`,
`_vit_refit.json`.

| calibration | test pass / kick / goal F1 | test mAP@1 | held-out pass / kick / goal F1 | frames with H (test) |
|---|---|---|---|---|
| ViTPose-S per frame, no refit | 0.801 / 0.620 / 0.769 | 60.0 | 0.678 / 0.506 / 0.400 | 65.6% |
| + PTZ refit (`dense_H_vit.npz`) | 0.816 / 0.585 / 0.800 | 65.7 | 0.747 / 0.534 / 0.533 | 59.2% |
| + motion tracking + close-up gate (final #12) | 0.870 / 0.618 / 0.800 | 70.5 | 0.775 / 0.576 / 0.429 | |

ViTPose-S returns a camera on more frames than PnLCalib, but many are wrong. On Reading-Fulham 11:20-12:20 (`jitter_m` in
`export_ptz_compare.py`): coverage 95.3% / 86.3% / 98.6% (per frame / refit / final), position noise p90 20.95 / 0.35 / 0.42 m,
median 0.55 / 0.15 / 0.16 m. 2.7% of per-frame fits put the image centre off the pitch (0% after the refit).
Frames with fewer than 4 ViTPose-S landmarks, 7 games: 35.7% (PnLCalib 43.2%). Gap self-test on the validation game
(`track_calib.py --in-tag _vit --selftest`), two-sided median / p90: 2 s 0.06 / 0.30 m, 5 s 0.14 / 0.42, 10 s 0.22 / 0.51 (12/12
bridged), 20 s 0.30 / 0.58 (10/12). Mean coverage over the 7 games, refit -> + tracking: 60.0% -> 66.8%.

## 2b. Upstream detection (SoccerNet-GSR valid, 1 frame per second, 1,740 images)

`weights/soccer/player_best.pt` at the stage-1 settings (imgsz 1280). The detector was trained on Roboflow
data, not on these clips. People = player + goalkeeper + referee, class-agnostic, IoU >= 0.5.
Ball = predicted centre within one ball size of the true centre.

| object | ground-truth boxes | AP | precision @ conf 0.3 | recall @ conf 0.3 |
|---|---|---|---|---|
| people | 28,374 | 90.1 | 0.923 | 0.908 |
| ball | 1,636 | 63.9 | 0.766 | 0.633 |

The ball is the weak link: over a third of visible balls are missed per frame and about a quarter of ball
detections are wrong, which is what `select_ball_track` and the gap interpolation compensate for.
Tracking is scored in section 2d.

Where balls are missed (2026-11-17, `eval_detect_gsr.py`, ground-truth ball height in the 1080p GSR frames;
recall at confidence 0.05 / 0.3):

| ball height (px) | share | `player_best.pt` | fine-tuned `sn_ft` |
|---|---|---|---|
| < 8 | 6.5% | 0.27 / 0.18 | 0.26 / 0.20 |
| 8-12 | 35% | 0.75 / 0.64 | 0.77 / 0.58 |
| 12-16 | 31% | 0.72 / 0.64 | 0.75 / 0.57 |
| 16-24 | 26% | 0.79 / 0.71 | 0.81 / 0.68 |
| 24-40 | 3% | 0.88 / 0.86 | 0.91 / 0.83 |

Tiny balls are mostly missed but rare; the larger loss is the 20-25% of normal-size balls (8-24 px, 92% of all)
missed even at confidence 0.05 (motion blur, occlusion, balls on lines or against the crowd).

Two YOLO26-m variants trained against this with the `sn_ft` recipe (8 epochs, 1280, `train_ball_variant.py`),
same benchmark (people AP / ball AP / ball P@0.3 / R@0.3 / images per s incl. decode; recall by height at 0.05 / 0.3):

| detector | people AP | ball AP | P / R @0.3 | img/s | <8 | 8-12 | 12-16 | 16-24 | 24-40 |
|---|---|---|---|---|---|---|---|---|---|
| `player_best.pt` (pipeline) | 90.1 | 63.9 | 0.77 / 0.63 | 26.5 | 0.27 / 0.18 | 0.75 / 0.64 | 0.72 / 0.64 | 0.79 / 0.71 | 0.88 / 0.86 |
| `sn_ft` (fine-tuned) | 96.7 | **68.1** | 0.89 / 0.58 | **30.7** | 0.26 / 0.20 | 0.77 / 0.58 | 0.75 / 0.57 | 0.81 / 0.68 | 0.91 / 0.83 |
| + P2 stride-4 layer | 96.4 | 63.3 | 0.86 / 0.55 | 20.2 | 0.23 / 0.13 | 0.72 / 0.52 | 0.73 / 0.54 | 0.79 / 0.68 | 0.95 / 0.81 |
| 3 grey frames [t-2, t, t+2] | **97.4** | 67.9 | 0.83 / 0.58 | 19.2 | 0.26 / 0.11 | 0.79 / 0.59 | 0.79 / 0.55 | 0.85 / 0.70 | 0.88 / 0.81 |

Neither beats the plain fine-tune `sn_ft`: P2 is worse on tiny balls (the case it targets: its new stride-4 head
starts untrained, 420 of 962 tensors transferred) and 34% slower, so it was deleted. Three-frame input raises
recall at low confidence (+2-4 points at 8-24 px) but not ball AP, and is 37% slower (three decoded frames per
image). Not adopted; at the pipeline's tracking confidence 0.3 every fine-tuned model has lower ball recall than
`player_best.pt` (higher precision), so any ball swap needs a lower threshold and an action-F1 check.

Input size and weights (same benchmark; people AP / ball AP / ball recall at conf 0.3):

| detector | 960 | 1280 | 1920 |
|---|---|---|---|
| `player_best.pt` | 90.3 / 62.3 / 0.605 | 90.1 / 63.9 / 0.633 | 89.9 / 63.7 / 0.650 |
| `runs_soccer/sn_ft` | 96.5 / 63.3 / 0.554 | 96.7 / 68.1 / 0.584 | 96.4 / 67.7 / 0.617 |
| COCO-pretrained `yolo26s.pt` (person, sports ball) | - | 87.0 / 48.2 / 0.442 | - |
| COCO-pretrained `yolo26m.pt` (person, sports ball; 2026-12-01, `detection_coco_yolo26m.json`) | - | 88.2 / 53.3 / 0.518 | - |

1280 is kept: 1920 gains nothing and 960 loses 1.6-4.8 ball AP.

Fine-tuned detector (`runs_soccer/sn_ft/weights/best.pt`: `player_best.pt` + 8 epochs on 15,900 SoccerNet-tracking
broadcast frames, none from the GSR valid clips), same evaluation:

| object | AP | precision @ 0.3 | recall @ 0.3 | recall @ 0.05 |
|---|---|---|---|---|
| people | 96.7 (was 90.1) | 0.939 | 0.935 | 0.978 |
| ball | 68.1 (was 63.9) | 0.893 (was 0.766) | 0.584 (was 0.633) | 0.743 (was 0.722) |

Not adopted for action spotting. Ball re-detected on all 7 games (`outputs_soccer_v3/`), five folds retrained
(`outputs_stage2/v4_cv_*`), compared on the five held-out non-test games only:

| detections | pass F1 | kick F1 | goal F1 (rule) | mean(pass, kick) |
|---|---|---|---|---|
| current detector (final system) | 0.707 | 0.509 | 0.533 | 0.608 |
| fine-tuned detector | 0.700 | 0.535 | 0.308 | 0.617 |

The +0.009 is below the seed-to-seed spread (about 0.02) and the goal rule loses hits, so the final system keeps
the current detections. The test games were not scored with the fine-tuned detector.


Who is who (2026-11-18, `python scripts/eval_roles_gsr.py` -> `outputs_gsr/roles.json`): 58 GSR valid clips, every 5th
frame, detector at conf 0.3, boxes matched to labels at IoU >= 0.5.

| labelled | predicted player | goalkeeper | referee | missed | correct class (matched) | with one class per track |
|---|---|---|---|---|---|---|
| player | 108,645 | 81 | 5,856 | 9,346 | 94.8% | 97.3% |
| goalkeeper | 741 | 3,815 | 71 | 576 | 82.5% | 88.5% |
| referee | 988 | 24 | 9,742 | 1,627 | 90.6% | 93.4% |

One class per track (`export_results.vote_class`, majority over the clip; labelled track ids stand in for the tracker's)
removes most single-frame flicker; 3,095 player boxes stay 'referee' because their whole track is.

- Ball: 5,214 of 8,179 labelled balls found per frame (63.7%); `select_ball_track` and gap filling cover part of the rest.
- Two teams (the export's kit-colour 2-means per clip, scored against labelled left/right up to a swap): 97.7% of
  outfield boxes per frame, 98.7% with a majority vote per track; 55 of 58 clips >= 90%, one clip fails (SNGS-048, 63%).
- Goalkeepers' team: 72.0% by nearest team centroid in the image (a keeper is often nearest the attackers); 93.3% by
  pitch side (`export_results.keeper_teams`: the team with the lower mean pitch x defends the left goal, a keeper track
  joins the team on its side; labelled pitch positions stand in for our homography). Wrong in 3 of 57 clips: SNGS-056
  (team split 74%) and SNGS-039, -092 (team split 100%, but the mean-x order of the two teams is reversed in the clip).
  The export uses both fixes since 2026-11-18.
- Pitch position of each box through the homography: median 0.47 m, p90 1.32 m (table above).
## 2c. Camera-motion tracking (`scripts/track_calib.py`)

Fills frames without markings by chaining the frame-to-frame pan/tilt/zoom change of the fixed camera from
calibrated frames. Self-test on the validation game (calibrated stretches hidden, then bridged):

| hidden stretch | bridged | error anchored both sides, median / p90 | anchored one side |
|---|---|---|---|
| 2 s | 12/12 | 0.08 / 0.26 m | 0.11 / 0.41 m |
| 5 s | 12/12 | 0.15 / 0.41 m | 0.24 / 0.67 m |
| 10 s | 10/12 | 0.17 / 0.52 m | 0.28 / 0.82 m |
| 20 s | 8/12 | 0.32 / 0.89 m | 0.43 / 1.22 m |

The chain is allowed to continue across detected shot boundaries; it stops by itself at a real cut.
Blackburn was also refitted with a camera position per 10-minute chunk (`refine_calib.py --bundle-chunk 15000`,
`dense_H_chunk.npz`): one whole-game estimate sat about 2 m off and cost coverage (46.5% -> 54.6% of all frames).

Coverage (`python scripts/eval_coverage.py`; close-up = median person box >= 150 px of 720, wide = >= 6 people
with median box < 110 px; both from the detections, not labelled):

| game | all frames, before -> tracked | without close-ups | wide shots only |
|---|---|---|---|
| Hull - Sheffield Wed | 66.4% -> 69.4% | 86.3% -> 90.2% | 94.4% -> 98.6% |
| Middlesbrough - Preston | 59.5% -> 65.1% | 83.4% -> 91.2% | 89.2% -> 97.1% |
| Stoke - Huddersfield | 58.1% -> 64.2% | 82.2% -> 90.7% | 87.6% -> 96.4% |
| Reading - Fulham | 57.1% -> 67.9% | 75.6% -> 89.6% | 82.6% -> 95.7% |
| Blackburn - Nottingham (refit + tracked) | 46.5% -> 64.8% | 62.8% -> 87.3% | 71.8% -> 96.7% |
| Leeds - West Brom | 56.2% -> 61.0% | 79.8% -> 85.9% | 85.7% -> 91.9% |
| Brentford - Bristol City | 34.8% -> 61.6% | 47.7% -> 84.5% | 51.4% -> 90.0% |
| mean of 7 games | 54.1% -> 64.8% | 74.0% -> 88.5% | 80.4% -> 95.2% |

Tracked calibration is in `dense_H_trk.npz` per game and is what the final system (#8 in section 1) trains and
runs on. `dense_H.npz` is unchanged and is what rows 3-7 were computed from. Without retraining the gain is small
(validation game, unchanged single model: pass F1 0.765 -> 0.771); retraining gives the rest.
Neighbouring directly calibrated frames (0.2 s apart) agree with the tracked camera motion to a median of
0.05-0.06 m (99th percentile 0.35 m Middlesbrough, 0.56 m Brentford; none of ~400 pairs per game above 1 m).
Brentford: PnLCalib's own solutions are visibly wrong on most frames the refit rejects (low, flat camera), so few
frames are calibrated directly; tracking carries those through the rest. Its markings are faint, so tracked frames
there are harder to verify by eye than on the other games.
About 30% of every game is in shots with no calibrated frame at all (close-ups, replays, crowd); roughly 13% of
a game shows no pitch geometry. Tracking cannot reach those; 65-70% is its ceiling.

## 2d. Tracking benchmark (`scripts/eval_track_sn.py`)

SoccerNet-tracking 2023 test, 49 clips of 30 s (1080p, 25 fps), every frame. Detector `player_best.pt` at the
stage-1 settings (imgsz 1280, conf 0.3); it was not trained on SoccerNet-tracking. HOTA follows TrackEval
(Luiten et al. 2021); the implementation here matches the official TrackEval package to three decimals on
19 clips (HOTA 55.687, DetA 67.765, AssA 46.077, MOTA 81.393, IDSW 1236 from both). "all" = every annotated
object including the ball, class-agnostic, as in the SoccerNet-Tracking paper. Trackers are the ones that ship
with Ultralytics 8.4.172, default settings.

| tracker | HOTA | DetA | AssA | MOTA | ID switches | people-only HOTA |
|---|---|---|---|---|---|---|
| ByteTrack (pipeline until 2026-11-13) | 53.35 | 64.94 | 44.12 | 78.62 | 3470 | 55.32 |
| FastTracker | 53.21 | 65.05 | 43.83 | 78.78 | 3476 | 55.18 |
| OC-SORT | 54.44 | 64.97 | 45.90 | 78.54 | 3188 | 56.45 |
| Deep OC-SORT (appearance matching off by default, so identical) | 54.44 | 64.97 | 45.90 | 78.54 | 3188 | 56.45 |
| TrackTrack | 55.90 | 66.37 | 47.37 | 80.76 | 2244 | 57.86 |
| **BoT-SORT (pipeline now)** | **56.80** | **66.52** | **48.82** | **80.14** | **2301** | **58.93** |

SoccerNet-Tracking paper, Table 3, same test set, each tracker with its own detector (Cioppa et al. 2022):

| baseline | HOTA | DetA | AssA | MOTA |
|---|---|---|---|---|
| DeepSORT | 36.66 | 40.02 | 33.76 | 33.91 |
| FairMOT | 43.91 | 46.32 | 41.78 | 50.70 |
| ByteTrack | 47.23 | 44.49 | 50.26 | 31.74 |
| FairMOT fine-tuned on SoccerNet-tracking train | 57.88 | 66.57 | 50.49 | 83.57 |

With ground-truth detections the paper reports 69.6 (DeepSORT) and 71.5 (ByteTrack); not comparable.
The pipeline is ahead of the three off-the-shelf baselines and 1.1 HOTA behind the fine-tuned one; detection
is level (DetA 66.5 vs 66.6), the gap is association.

BoT-SORT settings, chosen on the first 16 *training* clips so the test set is not tuned on:

| tracker | HOTA | AssA | ID switches | frames/s incl. JPEG decode |
|---|---|---|---|---|
| ByteTrack | 50.68 | 40.11 | 1340 | 33-39 |
| ByteTrack, track_buffer 75 | 50.57 | 39.92 | 1386 | 39 |
| BoT-SORT default | 52.83 | 43.25 | 1041 | 23.6 |
| BoT-SORT + appearance matching | 52.90 | 43.39 | 1181 | 23.0 |
| BoT-SORT, track_buffer 75 | 52.92 | 43.40 | 1051 | 23.5 |
| BoT-SORT, both | 52.84 | 43.27 | 1208 | 23.1 |
| TrackTrack | 53.11 | 43.63 | 844 | 22.6 |

The BoT-SORT variants are within 0.1 HOTA of each other, so the default file is used. BoT-SORT runs at about
60% of ByteTrack's throughput (its camera-motion compensation costs the difference).
`runs_soccer/sn_ft` is not scored on the full test set because it was fine-tuned on 41 of these clips.

Effect of the switch on action spotting. The seven games were re-tracked with BoT-SORT into
`outputs_soccer_v5/` (ball candidates and October keyframes copied from `outputs_soccer_v2/`). The #8 models
were not retrained; same thresholds:

| tracks | held-out pass F1 | held-out kick F1 | held-out goal F1 | test pass / kick / goal | test mAP@1 |
|---|---|---|---|---|---|
| ByteTrack (`outputs_soccer_v2`) | 0.777 | 0.557 | 0.533 | 0.867 / 0.630 / 0.800 | 68.69 |
| BoT-SORT (`outputs_soccer_v5`) | 0.776 | 0.550 | 0.533 | 0.868 / 0.630 / 0.800 | 68.72 |

The action model reads positions, not identities, so the tracker barely moves it. BoT-SORT was adopted on the
held-out result before the test games were scored; that test run (`v5_cv/snbas_eval_botsort.json`) is the
third time the test games were scored, with nothing selected on it. `train_stage2.py`, `eval_stage2.py`,
`export_results.py` and `demo_3cls.py` now default to `outputs_soccer_v5`; the calibration scripts still
default to `outputs_soccer_v2`, which is what `outputs_pnl/` was built from. Retraining on the new tracks
was skipped because there is no drop to recover.

Tried and removed (2026-11-13):
- WASB (Tarashima et al. 2023, 3-frame heatmap ball detector, authors' soccer weights): ball AP on the
  SoccerNet-GSR benchmark of section 2b 1.8 at its native 512x288 input and 0.4 at 1024x576, against 63.9 for
  `player_best.pt`. Its weights come from a fixed-camera dataset. Code and weights deleted; scores kept in
  `outputs_gsr/det_wasb_*.json`.
- RF-DETR Small (detector alternative, 1024 input, fine-tuned on the SoccerNet-tracking frames): stopped
  during the sixth epoch and dropped by decision on 2026-11-14 to keep the detector YOLO26. It was never
  scored on the SoccerNet-GSR benchmark, so there is no comparison with YOLO26. On its own validation split
  it reached mAP50-95 0.467 / mAP50 0.824 after five epochs, at about 37 minutes per epoch and 3.8 GB.
  Run, weights, dataset copy, script and packages deleted.

Fine-tuned detector under BoT-SORT (2026-11-14). `runs_soccer/sn_ft` was trained on 41 of the 49 test clips,
so only the last 8 clips are a fair test (`eval_track_sn.py --last 8`):

| detector, BoT-SORT, last 8 test clips | HOTA | DetA | AssA | MOTA | ID switches | people-only HOTA |
|---|---|---|---|---|---|---|
| `player_best.pt` (pipeline) | 56.31 | 65.54 | 48.47 | 81.45 | 334 | 58.37 |
| `runs_soccer/sn_ft` (fine-tuned on SoccerNet-tracking) | 60.45 | 71.26 | 51.37 | 88.17 | 426 | 62.04 |

+4.1 HOTA from the detector alone, at the same speed (same architecture). It has more identity switches
(426 vs 334). Not switched in the pipeline: on SN-BAS the action models retrained on its players were not
better (section 1, `v6_cv_*`), and 8 clips is a small sample. It is the better choice if tracking is the goal.

## 2e. Speed

RTX 4070 Laptop (8 GB), GPU otherwise idle, 720p SN-BAS video (Reading - Fulham). `scripts/time_stages.py`
for the first block (1,500 frames after 50 warm-up frames, video decode included); calibration timed by
running its three scripts on a 5-minute window (7,500 frames), start-up included.

| stage | throughput |
|---|---|
| video decode only | 663 frames/s |
| detector (YOLO26-m, 1280, half precision) | 63.4 frames/s |
| detector + ByteTrack (pipeline since 2026-11-16) | 60.3 frames/s |
| detector + BoT-SORT | 43.2 frames/s |
| PnLCalib, every 5th frame (`dense_pnlcalib.py`) | 190 s per 5 min of video (8.2 processed frames/s) |
| camera refit (`refine_calib.py`) | 183 s per 5 min of video |
| camera-motion tracking (`track_calib.py`) | 106 s per 5 min of video |
| action features, whole game (145,914 frames) | 4.4 s |
| action ensemble, five models, whole game | 4.6 s (about 31,600 frames/s) |

Per 5 minutes of video: detection and tracking 174 s, calibration 479 s, actions under 1 s; about 11 frames/s
end to end when run one after the other, so below real time (25 frames/s). Calibration is 73% of the time
and the place to look for speed; the action model is free. Detection + tracking alone runs faster than real
time. On 1080p clips BoT-SORT measured 23.5 frames/s (section 2d); the difference is JPEG decode and frame size.
(The table above is the BoT-SORT pipeline; with ByteTrack detection + tracking is about 124 s per 5 minutes.)

Parallel CPU stages (2026-11-16/17). The camera refit and the camera-motion tracking used one CPU core. Shots
(refit) and gaps (tracking) are independent, so both now run in a process pool; `--workers` defaults to 3/4 of the
logical CPUs rounded up (15 of 20 on the i9-13900H). Outputs are byte-identical to the serial code (checked on the
Hull 5-minute every-frame window: `dense_H` and `calib_refined` arrays equal, tracking output equal).

| stage | serial | parallel (15 workers) |
|---|---|---|
| refit, Hull 5-minute window, every frame (line pixels cached) | 245 s | 107 s |
| tracking, same window (10 gaps) | 82 s | 65 s |
| refit, Reading - Fulham 20:00-25:00 (the timing window above), every 5th frame, start-up and line pixels included | 178 s | 116 s |
| tracking, same window | 104 s | 78 s |
| refit, full game, every 5th frame (line pixels cached), 7 games | - | 211-488 s per game |
| tracking, full game (195-740 gaps), 7 games | - | 298-504 s per game |

With both in parallel, 5 minutes of video take 509 s (detection + ByteTrack 124, PnLCalib 190, refit 116,
tracking 78, actions <1), about 15 frames/s end to end, down from 604 s serial; outputs identical (checked on
this window). TensorRT FP16 engines (2026-11-17, TensorRT 10.16; TensorRT 11 needs NVIDIA ModelOpt for FP16). Detector:
`weights/soccer/player_best.engine` (Ultralytics export, 736x1280, batch 1; use with `--weights`). HRNets:
`weights/pnlcalib/SV_kp.engine`, `SV_lines.engine` (`scripts/trt_hrnet.py`, batch 1-4, 540x960; use with
`dense_pnlcalib.py --trt`). Engines only run on this GPU and TensorRT version. Same timing window:

| stage | PyTorch | TensorRT |
|---|---|---|
| detector + ByteTrack, decode included (`time_stages.py`) | 60.3 frames/s (124 s per 5 min) | 95.4 frames/s (79 s) |
| PnLCalib, every 5th frame | 189 s | 95 s (networks 10.2 -> 24.0 frames/s) |
| pipeline per 5 min, refit and tracking parallel | 509 s | about 369 s (20 frames/s end to end) |

Outputs: detector boxes match (same count per frame, median IoU 0.994, confidence within 0.001). Line peaks
identical; 24% of keypoint peaks move by one heatmap cell (2 px at 960x540, FP16 rounding). After the refit and
tracking: coverage 62.9% (PyTorch) vs 62.7% (TensorRT), valid flags agree on 98.8% of frames, and on frames
both register the pitch positions differ by median 0.06 m, p90 0.18 m (the GSR error is 0.47 m). Opt-in: the
final system (#11) uses the engines by default (they are used when the .engine files exist); its action F1 is in section 1.

All speed-ups together, same window, nothing else running (2026-11-17): detection + ByteTrack in one engine pass
73 s (decode and CSV writing included), PnLCalib with engines and the 4-process camera solve 73 s, refit 114 s,
motion tracking 71 s, actions <1 s: 332 s per 5 min, about 23 frames/s end to end (509 s before). Then (same day):
the refit and motion tracking built their per-frame person-box table with a pandas groupby over the whole game's
1.5 M track rows, 44 s each; a sort and split (`refine_calib.person_boxes`) takes 0.7 s, outputs identical. Refit
114 -> 70 s, motion tracking 71 -> 25 s: 242 s per 5 min, faster than real time (about 31 frames/s). `run_pipeline.py`
now runs detection and PnLCalib together and takes `--video-root`; on a 5-minute clip of the same window the whole
pipeline took 245 s end to end (detection 133 s and PnLCalib 100 s side by side, the GPU 83% busy, then refit 88 s,
motion tracking 23 s, gate 1 s).

Scheduling in `run_pipeline.py` (same day, all on the 5-minute clip of that window):

| schedule | end to end | valid frames | pitch position vs unchunked, median / p90 |
|---|---|---|---|
| detection and PnLCalib side by side, refit after both | 245 s | 61.7% | - |
| as above, refit starts when PnLCalib ends and waits for tracks.csv only at its line-pixel step (default) | 217 s | 61.7% (identical) | - |
| `--chunk-sec 60` (GPU on chunk k+1 while the CPU does chunk k) | 302 s | 59.5% | 0.14 / 0.47 m |
| `--chunk-sec 150` | 239 s | 61.5% | 0.19 / 0.36 m |

Chunks do not pay on a 5-minute video: each refit has a fixed cost (start-up, camera-position fit, worker start) and
lasts at least as long as its longest shot, so the CPU side of a short chunk takes longer than its GPU side
(60 s chunks: refit 28-54 s + tracking 11-17 s vs detection 31-36 s). Chunking also changes the calibration (own
camera-position estimate per chunk, no gap bridged across a boundary), so it is off by default and not validated on
action F1. Peak GPU memory with detection and PnLCalib side by side: 5208 MiB with the TensorRT engines, 6668 MiB
with the PyTorch networks (alone: 325 / 391 MiB detection, 4883 / 6277 MiB PnLCalib); `--gpu-jobs auto` runs them
side by side when that much memory is free (+512 MiB) and one after the other otherwise, so an 8 GB card works either
way. The close-up gate now indexes frames from the chunk start (no change for whole videos).

Live events (2026-11-17): `python scripts/run_pipeline.py --video-root <folder> --live` runs the pipeline in 150 s
chunks, after each chunk merges the chunks done so far and runs the five action models on them
(`live_actions.py` -> `<tracks>/<game>/live/events.json`). Pass/kick events in the last 4 s processed are held back (the
model's windows lack their right-hand context); a goal appears once the goal rule's 130 s of lookahead has been
processed. Test, 5-minute clip of the timing window: the first events were published 140 s after launch and the
pipeline finished after 3.7 min. Pass events on the clip: live 55 predicted, 54 of 61 labels found, F1 0.931; the
whole-game final system on the same 5 minutes: F1 0.914 (no shots or goals in the clip). A live player that drew these
outputs over the video while the pipeline ran was tested on the same clip and removed on 2026-11-18. Full games
(7, overlapped with the CPU stages): detection 1310-1820 s, PnLCalib 1310-1710 s per game. The refit and motion
tracking pass a full game's shared data to their workers through a temporary file (`refine_calib.pool_map`):
passed directly, it arrives truncated in Windows spawn pipes.

The refit cannot go below its longest shot and the game-wide camera-position estimate, which stays serial.
Since 2026-12-05 the final system (#12) finds the keypoints with ViTPose-S: the keypoint stage takes 25 s instead of
74 s per 5 minutes with TensorRT (32 s instead of 169 s in PyTorch), calibration in total 128 s instead of 169 s;
the refit (70-76 s) is now the slowest calibration stage (section 1, "ViTPose-S as the calibration front end").
Whole pipeline, `run_pipeline.py` on the 5-minute clip of the timing window (2026-12-06, both runs back to back, defaults
otherwise): ViTPose-S 151 s (keypoints 29 s beside detection 82 s, refit 96 s including the wait for tracks, motion
tracking 26 s, gate 1 s; 63.8% of frames calibrated) vs PnLCalib 211 s (102 s beside 135 s, 84 s, 25 s, 1 s; 61.4%):
about 50 frames/s end to end, twice real time.

Lossless speed-ups (2026-12-06; every output file byte-identical: the 5-minute clip end to end, a full game's detection
CSVs, 1.55 M track rows, and Blackburn's full-game line pixels, refit and motion tracking):

| change | stage, 5-minute clip | before | after |
|---|---|---|---|
| detection: frames read in a thread, letterbox (Ultralytics' own) beside the GPU, engine on its own CUDA stream while the previous frame's NMS runs on the CPU with one GPU sync (`nms_cpu`; Ultralytics' NMS synced on every step, 4 ms per frame), tracker and CSV writing in a third thread (`stage1_batch_soccer.run_batched`, default for .engine weights) | detection + ByteTrack alone | 73 s | 52-54 s (GPU 93-96% busy) |
| refit: a shot's forward and backward passes as separate pool tasks (the longest shot alone took 31 s) | per-shot fits | 34 s | 20 s |
| refit: line-pixel image work started in a thread before the tracks exist; only the person-box removal and subsample wait for them | line pixels after tracks.csv appears | 7 s | 3 s |
| motion tracking: backward chains match frame pairs in blocks of 50 going back from the anchor, so a chain that breaks stops the matching (all pairs were matched first); longest gaps first; one OpenCV thread per worker | motion tracking | 26 s | 17 s |
| keypoints: decoding, shot signature and the 960x540 resize in a reader thread; BGR->RGB on the GPU | ViTPose-S stage alone | 25 s | 20 s |

Whole pipeline, same clip: 151 -> **109 s** (about 69 frames/s, 2.75x real time): keypoints 28 s beside detection 67 s,
refit 63 s (24 s of it after the tracks), motion tracking 18 s, gate 1 s. Detection is now the critical path and is
GPU-bound (the network alone is 5.7 ms per frame, 43 s per 5 minutes). Tried, no gain: a batch-8 detector engine
(5.9-6.8 ms per frame at any batch size, the batch-1 engine is fastest), starting the refit's worker pool early.
`TrtNet` and the detector now fail on an engine input-shape mismatch (TensorRT returned False and the run went on
writing wrong boxes).

Not adopted, change the detections (would need the action models re-scored): INT8 detector engine (3.75 instead of
5.70 ms per frame, detection 40 s; finds 95.4% of the FP16 people boxes and 84.2% of the ball boxes with
confidence >= 0.3) and a 544x960 input (3.50 ms, 41 s; 98.7% of people, 85.2% of ball boxes).

## 3. What changed (in order of effect)

1. `scripts/refine_calib.py` - fixed-camera PTZ refit, line-pixel alignment, gating, smoothing; sparse-sampling fix.
2. `stage2/data_v2.py` - `select_ball_track` (one physically continuous ball path), speed-outlier removal,
   40 m/s cap; `goal_rule_score` (ball in net + replay break + kick-off restart).
3. `scripts/train_stage2.py` - SoccerTrack-v2 + SN-BAS training games, selection on the SN-BAS validation game.
4. `stage2/model.py` - same ActionHead, 5 temporal layers / d=192 / 175-frame window (`outputs_stage2/v3_big_l5`).

Architecture and training sweep on the validation game (pass / kick F1 at threshold 0.5). Checkpoints other
than `v3_st`, `v3_mix` and `v3_big_l5` were deleted in the 2026-11-12 clean-up; these are their scores.

| run | change | pass | kick |
|---|---|---|---|
| v3_mix | 3 layers, d=128, 3 s window, SoccerTrack + 4 broadcast games | 0.715 | 0.508 |
| v3_mix_soft | + soft ball gate | 0.727 | 0.453 |
| v3_snbas | broadcast games only, no SoccerTrack | 0.677 | 0.392 |
| v3_mix_r1 | broadcast games not oversampled | 0.681 | 0.447 |
| v3_mix_big | 4 layers, d=192, 5 s window | 0.756 | 0.615 |
| **v3_big_l5** | 5 layers, d=192, 7 s window | **0.757** | **0.739** |
| v3_big_r5 | v3_mix_big with heavier broadcast oversampling | 0.737 | 0.642 |
| v3_big_soft | v3_mix_big + soft ball gate | 0.749 | 0.694 |
| v3_big_d256 | v3_mix_big with d=256 | 0.739 | 0.618 |

Tried, no gain on validation: image-coordinate fallback on uncalibrated frames, soft ball gate, d=256,
heavier broadcast oversampling, two-seed ensemble, 7 s / 15 s inference windows, calibration interpolation
over gaps of 3 s / 6 s (pass 0.765 -> 0.768), dedicated ball model, 1920-pixel detector input.
Ruled out: scoreboard reading for goals (only 1 of 7 games has a score graphic); lens distortion
(one radial coefficient lowers the fit residual only 3.17 -> 2.54 px and 3.80 -> 3.54 px on two games).

Missed passes on the validation game, single model (223 of 778): 34% no calibration at that moment,
16% ball not detected around the pass, 51% model miss with all inputs present.

## 4. Unit tests

`python -m unittest discover -s tests` - 44 tests (timeline, interpolation, ball track, labels, event
matching, goal rule, model/checkpoint, inference, calibration, close-up gate). All pass.
The proposal says 28; those were never in the repository, these replace them.

## 5. Changes from the proposal

| proposal | what was done | why |
|---|---|---|
| PnLCalib frame-by-frame calibration with its own line refinement | fixed-camera 3-DoF pan/tilt/zoom refit on top of PnLCalib, with line-pixel alignment and gating; since 2026-12-05 the keypoints come from ViTPose-S trained on PnLCalib's labels | per-frame output jittered 4-7 px and jumped; the refit removes that |
| ActionHead: d=128, three dilated convolutions, 75-frame (3 s) windows | same ActionHead, d=192, five dilated convolutions, 175-frame (7 s) windows | validation pass/kick F1 0.715/0.508 -> 0.757/0.739 |
| ball track = detector output, gaps forward-filled up to 25 frames | one continuous ball path chosen over all candidates, pitch-speed outliers removed, 40 m/s cap | false ball detections produced impossible velocities |
| train on SoccerTrack-v2, evaluate on SN-BAS | SoccerTrack-v2 + four SN-BAS games for training | domain gap: pass F1 0.707 -> 0.772 on test |
| goal predicted by the network | geometric rule (ball in net, replay break, kick-off restart) | 6-13 goals are too few to learn; learned goal F1 0.125 |
| thresholds chosen on validation, test scored once | thresholds and model were chosen on validation, but the test games were scored several times while developing, and the goal rule was designed looking at them | not a clean held-out number; the goal rule threshold was re-fixed on the 5 train+val games |
| tracker not benchmarked (ByteTrack assumed) | ByteTrack, benchmarked: HOTA 53.4 on SoccerNet-tracking test (BoT-SORT 56.8) | BoT-SORT tracks better but is 40% slower and gives the same action F1; ByteTrack kept for speed, section 2d / 1 |
| 28 unit tests | 43 | see section 4 |
| jersey OCR (optional) | not done | optional |

Proposal's minimum comparisons, all in section 1: image vs pitch coordinates (#1 vs #5), learned vs
rule-based pass (#5 vs #2), fixed vs tuned post-processing (pass F1 0.786 at the default 0.5 / 25 frames
vs 0.802 tuned; kick and goal unchanged).

Still open: homography ground truth on our own broadcast games (the metre-level error in section 2 is
measured on SoccerNet-GSR clips instead). Tracking (HOTA) is now benchmarked, section 2d.

## 6. Reproduce

```
python scripts/dense_pnlcalib.py --game "<game>" --start-sec 0 --end-sec 0 --stride 5 --no-pnl-refine --tag pnl_raw_full
python scripts/refine_calib.py   --game "<game>" --tag pnl_raw_full
python scripts/train_stage2.py --out outputs_stage2/v3_big_l5 --temporal-layers 5 --window 175 --d-model 192 \
    --snbas-train "<4 train games>" --snbas-val "2019-10-01 - Middlesbrough - Preston North End"
# final (#8): python scripts/track_calib.py per game -> dense_H_trk.npz, then the five folds with
#   --dense-name dense_H_trk.npz -> outputs_stage2/v5_cv_0 .. v5_cv_4, and eval_stage2.py with
#   --dense-name dense_H_trk.npz --ckpt outputs_stage2/v5_cv_{0..4}/best.pt --out outputs_stage2/v5_cv/snbas_eval.json
# final (#9): python scripts/closeup_gate.py (all games) -> dense_H_gate.npz, then eval_stage2.py as for #8 with
#   --dense-name dense_H_gate.npz --out outputs_stage2/v5_cv/snbas_eval_gate.json (same five models, no retraining)
# final (#10): ByteTrack tracks: stage1_batch_soccer.py (default --tracker bytetrack.yaml) -> outputs_soccer_v2, closeup_gate.py,
#   then eval_stage2.py as for #9 (default --tracks-root outputs_soccer_v2) --out outputs_stage2/v5_cv/snbas_eval_bytetrack_gate.json
# final (#11): python scripts/trt_hrnet.py (HRNet engines) and the Ultralytics engine export (RESULTS 2e), then
#   python scripts/run_pipeline.py (defaults: --tracks-root outputs_soccer_trt --tag pnl_raw_trt --suffix _trt), then
#   python scripts/eval_stage2.py --modes pitch --ckpt outputs_stage2/v5_cv_{0..4}/best.pt --val "<the 5 non-test games>"
#     --test "<the 2 test games>" --out outputs_stage2/v5_cv/snbas_eval_trt_gate.json   (defaults read outputs_soccer_trt and
#     dense_H_trt_gate.npz; re-run on 2026-11-18 after the clean-up: rows identical to the stored file)
# final (#12): python scripts/trt_vitpose.py --ckpt runs_pitch/vitpose_s/best.pt (engine), then python scripts/run_pipeline.py
#   (defaults: --kp-model vitpose_s -> vit_raw.npz, dense_H_vit_gate.npz; refit --kp-th 0.3), five folds
#   train_stage2.py --dense-name dense_H_vit_gate.npz -> outputs_stage2/v10s_cv_0..4, eval_stage2.py (default --dense-name
#   dense_H_vit_gate.npz) --out outputs_stage2/v10s_cv/snbas_eval.json; the whole comparison: scripts/run_kp_compare.py
# The commands above for #0-#10 and the experiments below need outputs that were removed on 2026-11-18 (section 7).
# keypoint networks: build_pitch_pose57.py, train_pitch_pose.py / train_pitch_heatmap.py --arch vitpose_s|vitpose_b,
#   eval_calib_official.py detect --kp-model runs_pitch/<arch>/best.pt --no-lines --tag _<arch>; score --tag _<arch> --kp-th 0.5
#   full pipeline: scripts/run_vitb_full.sh (ViTPose-B), run_vitpose_calib.sh + train_v8_folds.sh (ViTPose-S); compare_heldout.py
# #7, folds 0-3: same command with a different held-out game -> outputs_stage2/v3_cv_0 .. v3_cv_3
python scripts/eval_stage2.py --modes pitch --out outputs_stage2/v3_cv/snbas_eval.json     --ckpt outputs_stage2/v3_cv_0/best.pt outputs_stage2/v3_cv_1/best.pt outputs_stage2/v3_cv_2/best.pt            outputs_stage2/v3_cv_3/best.pt outputs_stage2/v3_big_l5/best.pt     --val "<the 5 non-test games>"     --test "2019-10-01 - Reading - Fulham" "2019-10-01 - Stoke City - Huddersfield Town"
python scripts/eval_minimap_gsr.py run && python scripts/eval_minimap_gsr.py score
python scripts/eval_detect_gsr.py
python scripts/eval_calib_video.py --game "<game>" --variants raw refined=dense_H_5min_stride1.npz
python scripts/eval_calib_official.py score --split valid --max-err 100 5
```

## 7. Removed experiment files (2026-11-18)

Everything the final system (#11) does not read was deleted to save space (20.7 GB of outputs, then 63.0 GB and 134.9 GB of datasets). The numbers these files produced
are in the sections named below; the scripts that made them are kept (README, Scripts) but need their inputs rebuilt.

| removed | size | what it was | results in |
|---|---|---|---|
| `data/sn_det`, `data/sn_det_t3` | 11.8 GB | detector fine-tuning sets from SoccerNet-tracking frames (plain and three-grey-frame) | 2b |
| `data/pitch_pose57`, `data/calibration_2023_yolo_pose`, `data/roboflow/pitch` | 3.2 GB | keypoint-network training sets (ViTPose-S/B, YOLO pose), not adopted | 1 (calibration front end), 2 |
| `data/roboflow/ball`, `weights/soccer/ball_best.pt` | 0.2 GB | dedicated ball detector, measured worse | 2b |
| `data/jersey_2023_cls`, `data/reid_from_mot`, `data/metrica` | 0.2 GB | jersey crops, re-id crops, Metrica tracking data (extra kick data, not adopted) | 1 |
| `outputs_pnl/<game>/` all files without `_trt` | 1.3 GB | PyTorch calibration (`pnl_raw_full`, `dense_H`, `_trk`, `_gate`), ViTPose-S/B (`vit*`), 5-minute and per-chunk runs (`_win*`, `_chunk`, `_5min_stride1`, `_trkclip`) | 1, 2, 2c, 2e |
| `outputs_soccer_v2` .. `v5` | 2.2 GB | detections of #10 (ByteTrack, PyTorch), fine-tuned ball and player detectors, BoT-SORT tracks of #9 | 1, 2b, 2d |
| `outputs_stage2/` except `v5_cv_0..4`, `v5_cv/snbas_eval_trt_gate.json`, `oof_trt.npz` | 0.1 GB | models and scores of rows #3-#10 and the experiments (`v3_*`, `v4_cv_*`, `v6_cv_*`, `v8_cv_*`, `v9_cv_*`, other `oof_*.npz`, older `v5_cv/snbas_eval*.json`) | 1 |
| `runs_soccer`, `runs_pitch` | 0.6 GB | detector and keypoint-network training runs and logs | 1, 2b |
| `outputs_track/` tracker outputs (the `hota_*.json` results kept) | 0.2 GB | per-sequence tracks of the 8 trackers compared | 2d |
| `outputs_calib_eval/pred`, `*.npz` (the score `*.json` kept) | 0.03 GB | per-image calibration predictions | 2 |
| `outputs/demo` | 0.5 GB | demo clips of the earlier systems (`demo_3cls.py`) | - |
| `exports/.../live_player_5min_20m00-25m00.mp4` | 0.07 GB | recording of the live player (player removed) | 2e |
| `yolo26m-pose.pt`, `weights/yolo26n.pt`, `scripts/weights/yolo26n.pt`, `weights/base`, `weights/soccer/player_best.onnx` | 0.1 GB | pretrained starting points and an intermediate export | - |
| `data/SoccerNet/reid-2023`, `jersey-2023` | 18.5 GB | datasets for re-identification and jersey OCR, never built | - |
| downloaded zips already unzipped next to them: SN-BAS `train/valid/test.zip`, GSR `valid.zip`, calibration `*.zip` | 27.7 GB | duplicates (every file checked present with the same size before deleting) | - |
| `tracking-2023/train.zip`, `challenge2023.zip`; calibration `train_x`, `test_x` | 16.8 GB | source of the removed `data/sn_det`; unlabelled challenge set; calibration splits no script reads | 2b, 2d |
| `data/SoccerTrack-v2` | 134.9 GB | raw SoccerTrack-v2 download; already converted to `outputs_soccertrack/` (`src.npz` + labels, what training reads). Re-converting needs a new download (`stage1_from_soccertrack.py`) | - |

Kept for the final system: `outputs_soccer_trt`, the `_trt` files in `outputs_pnl`, `outputs_stage2/v5_cv_0..4`,
`v5_cv/snbas_eval_trt_gate.json`, `oof_trt.npz`, `outputs_soccertrack` (training data), `outputs_gsr` (GSR evaluation
and the localisation figure), `weights/soccer/player_best.pt` + `.engine`, `weights/pnlcalib`, `exports`,
`paper_figures`, the datasets still read (README, Datasets on disk) and the hand-off copy. Script defaults now point at these files.

