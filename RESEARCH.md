# Improving the bearing RUL model: literature and plan

December 2026. Sources were found through the research connectors (arXiv, PubMed Central, HAL) and checked against this repo's data where possible. Numbers in brackets point to the references at the end.

Where the model stands: the feature model (`train_features.py`) reaches a leave-one-test-out degrading MAE of 0.20. Always predicting "healthy" scores 0.50, and knowing only the onset would score 0.25. It finds every onset and rarely false-alarms, but after the onset its predictions plateau instead of counting down.

## 1. Fix the data first

Most of this comes from Gousseau, Antoni et al. [1], who analysed the IMS signals with dedicated diagnostics instead of using them as a benchmark, and from the file timestamps in `labels.csv`.

**1.1 The sampling rate is probably 20.48 kHz, not 20 kHz.** [1] argues for 20.48 kHz: each file holds 20,480 samples and is described as one second long, and the defect frequencies come out more consistent that way. With 20 kHz assumed, every frequency we compute is 2.4 % too low, so the BPFO line at 236.4 Hz shows up at 230.9 Hz. Our ±4 % envelope windows happen to cover that. To check on a VM, take a 1 Hz-resolution spectrum: the 20th shaft harmonic sits at 666.7 Hz with the right rate and at 651 Hz with the wrong one. Then set `FS = 20_480` and narrow `DEFECT_TOLERANCE`. This needs one rebuild.

*Done 2026-12-01.* `scripts/check_sampling_rate.py` found no mains hum line to settle the rate, and the shaft estimates (32.6–32.9 Hz at 20 kHz) are too noisy to. The fault lines of the failing bearings are sharp, though. Read at 20 kHz, the outer-race harmonics of Set_2 B1 and Set_3 B3 sit at 97.5 % and 97.9 % of the geometry's prediction (six harmonics each, +16 to +32 dB), and Set_1 B3's inner-race lines at 99.1 %. At 20.48 kHz every clear line lands within 1.5 % of the prediction; the remaining spread is roller slip, which lowers outer-race and raises inner-race frequencies. A shaft running 1.3 % slow at 20 kHz would fit as well. `FS` is now 20,480 with ±2 % windows.

**1.2 Track the right defect lines in the right band.**
- **Outer race:** 236 Hz is present in every Set_2 frame from the start, because the sensor near the outer race sees the balls pass. It is not a fault sign; 2× and 3× BPFO are [1].
- **Inner race:** Set_1 B3's fault shows mainly at 2× and 3× BPFI, with ±33.3 Hz shaft sidebands.
- **Ball:** Set_1 B4's fault shows at 2× BSF (278 Hz). Its 6th BSF harmonic, near 1,680 Hz, is visible from day 18 of 34.5, long before the RMS moves.
- **Band:** our `env_*_db` features average harmonics 1–3 in one fixed 1–8 kHz band, but the kurtogram picked 6.83–10.24 kHz for Set_2 [1].

So compute the features on harmonics 2–6 (with sidebands for the inner race), in two or three bands up to 10 kHz [12]. Alternatively, pick the band per channel with the fast kurtogram [13]. Cepstrum pre-whitening removes discrete tones such as shaft harmonics before demodulation and was tested on IMS [14].

*Done 2026-12-01 (dataset v2):* harmonics 2–4 of BPFO, 1–4 of BPFI and of twice the ball spin frequency, in three bands (1–4, 4–7, 7–10 kHz). The model sees each defect's strongest band. The fault types now separate (Set_1 B3's inner-race feature rises 2.5 dB in the degrading phase instead of 0.5, B4's ball feature 2.2 dB instead of 0.5), but RUL accuracy didn't change: leave-one-test-out without Set_3 scores 0.168 against v1's 0.165. With a 6 dB threshold the envelope catches Set_2 B1 at day 3.7, close to [1]'s 3.5 days, but Set_1's faults only after their RMS onset, while [1] saw them from day 18 to 29 with spectral coherence. Kurtogram band selection, pre-whitening and spectral coherence are still open.

**1.3 Set_3 doesn't match its documentation.**
- **File count:** the documentation describes 4,448 files over 31 days 10 h. Our copy of NASA's archive (folder `4th_test`) has 6,324 files over 44.7 days.
- **Where they diverge:** file 4447 is stamped 2004-04-04 19:01, 31 days 9.6 h after the start, which matches the documented duration. The recording then continues every 10 minutes for 13 more days.
- **No fault in the documented part:** [1] analysed the documented test and found no fault signature on any sensor. In our copy, every bearing's median RMS over files 5800–5935 is within 0.2 dB of its level over files 4300–4447.
- **Degradation only at the very end:** B3 rises 1.9 dB, with its BPFO line up 12 dB, only in the last ~360 files.
- **Others excluded it too:** [2] leaves the 6,324-file directory out of its confirmatory IMS results.

Our test set is therefore the least certain of the three tests. Don't let Set_3 alone decide anything; report leave-one-test-out with and without it.

*Checked 2026-12-02:* `train_features.py --exclude-sets Set_3` leaves it out. With Set_3 left out of training, the Set_1 fold's degrading MAE improves from 0.269 to 0.208 (v1 features) and from 0.318 to 0.218 (v2). Weighting each training test equally doesn't help (0.363), so the problem is Set_3's content, not its size, which points at 1.5. Set_3 is now left out by default (`config.EXCLUDED_SETS`).

**1.4 Set_1 has 24 recording gaps longer than half an hour.** Its 2,156 files span 34.5 days of wall-clock time. The longest gap, 148 h, comes right before file 156, and all four bearings come back 1.2–1.6 dB louder. That is the level step our baseline window starts after: a restart, not wear. Labels are linear in file index, which equals running time only if the rig stopped during the gaps, and nobody knows whether it did. Try labels on wall-clock time as well, and consider re-baselining after long gaps.

**1.5 Every sensor sees every fault.** [1] reports that Set_2's outer-race fault appears on all four accelerometers at the same time with nearly identical spectra, and that Set_1's faults are visible from sensors on the other bearings. Our features agree: on bearings that never failed, the 99th percentile of `env_bpfo_db` is about 13 dB above their baseline in Set_2 and Set_3. The "healthy, RUL 1.0" labels on those neighbours contradict their inputs. Three ways out:
- **(a) Machine-level RUL:** predict the time until the test stopped, from every channel. That turns 6 degrading channel trajectories into 16 and matches what the rig can actually tell you.
- **(b) Cross-channel features:** compare each channel with the median of the others at the same file, so the model can tell the source from its neighbours.
- **(c) Drop late neighbour rows:** leave the neighbours' late rows out of training.

(a) is the quickest to try.

*Tried (a) 2026-12-02 (`--target machine`):* worse. The leave-one-test-out mean went from 0.220 to 0.253 with Set_3 and from 0.168 to 0.343 without. Set_2 doubles its error, and there are more false alarms before the onset. The neighbours mostly pick up the fault weakly, so labelling them degrading from the test's onset asks for RUL from features that barely move. (b) is still open.

## 2. Model changes, ranked

**2.1 Give the model progress information.** This is what causes the plateau. The model sees one snapshot plus a 10-file median, so it can tell that a bearing is degrading but not how long ago that started or how fast it is going. Most of the bearing papers found here use two stages: detect the first prediction time (FPT), then model the health indicator's trajectory after it [3–6].
- **Cheap version:** add causal trend features to the gradient-boosting model, such as files since the first threshold crossing, the slope of `rms_db` and of the strongest band over the last 50 and 200 files, and cumulative exceedance.
- **Fuller version:** after the FPT, fit an exponential curve to the health indicator and extrapolate it to a failure threshold learned from the training failures. Update the fit as files arrive, with Bayesian updating [5] or a particle filter [6].
- **Alternative with few failures:** match the test trajectory against the training trajectories (similarity-based RUL [7]).

**2.2 Use the never-failed bearings as censored data.** 8 of the 12 bearing runs never failed. We label them 1.0, which says "healthy" but nothing about how long they lasted. Survival models instead treat them as censored, meaning they survived at least until the test stopped. They output a survival curve for each file, which can only fall over time, so they can't plateau or rise. On XJTU-SY with 25 % censoring, RULSurv [8] cut the MAE from 18.5 min (LASSO, which ignores censoring) to 12.6 min (random survival forest). Deep Weibull [9] does the same with a network. scikit-survival runs on the Mac in seconds.

**2.3 Consider a different target.** [2] shows that clock-linear labels disagree with the vibration, which stays flat and then turns steep near failure. They fit a linear–quadratic–exponential target instead. On the three documented IMS failures, training on it cut the cross-run MAE by 13.6 % (0.351 to 0.303), but R² stayed negative: the target helps a little, and the shift between runs still dominates. A vibration-derived target also stops measuring time, so it's only worth it together with 2.1.

**2.4 Add more run-to-failure data (the biggest lever).** IMS has four failures, and two of their failure types appear only once.
- **XJTU-SY [10]:** 15 bearings run to failure under three speed and load conditions, sampled at 25.6 kHz for 1.28 s every minute. Licensed CC BY 4.0.
- **PRONOSTIA / FEMTO [11]:** the IEEE PHM 2012 challenge data, with 17 bearings under three conditions.

Together that's 32 more failures. Each needs a loader and defect frequencies for its bearing type and speed, so normalise the envelope features to shaft orders. Our per-channel baseline already removes most level differences between rigs. Evaluate by training on two datasets and testing on the third, next to IMS leave-one-test-out.

**2.5 Change what the CNN sees.**
- **Input:** give it a baseline-relative spectrogram, i.e. one divided by its average over early frames. [1] calls this pre-whitening and found it essential for contrast.
- **Size or shape:** use 64 px, or switch to a 1-D CNN on the stored relative PSD or on envelope spectra [15].
- **After 2.4:** once several datasets are combined, domain-adversarial training [16, 17] and self-supervised pretraining on the many healthy files [18, 19] are the usual tools for transfer between rigs.

With four failures, a CNN mostly memorises.

**2.6 Handle "self-healing".** Set_1 B4's RMS rises, falls and rises again. [20] calls this self-healing and builds a health indicator that measures the distance from both the healthy state and the temporarily "corrected" state. It was validated on PHM 2012 and IMS.

## 3. Working methods

- **Splits by bearing, never within one.** Keep leave-one-test-out as the default, as `train_features.py --holdout all` does now. Splitting windows of the same bearing between training and evaluation gives over-optimistic results [21]. On benchmarks including IMS, naive window splits took classification accuracy from a genuine 20–60 % to 99.9 % [22].
- **Report detection and progression separately.**
  - Detection delay: files from the labelled onset to the first alarm.
  - False-alarm rate: on bearings that never failed.
  - Progression: the error inside the degrading phase.

  The degrading MAE currently mixes all three.
- **Use prognostic metrics** [23]:
  - α–λ accuracy: the share of predictions within ±α of the true RUL after a fraction λ of the degrading phase.
  - Cumulative relative accuracy.
  - An asymmetric score that penalises late predictions more than early ones, like the challenge scores of PHM08 and PHM 2012 [11]. A late RUL is the dangerous error, but MAE treats it like an early one.
- **Give intervals, not just points.** Conformalized quantile regression [24] around the gradient-boosting model gives intervals with a coverage guarantee; [25] does this for RUL with gradient boosting. Coverage drops under strong distribution shift [26], so calibrate on held-out bearings and report coverage per bearing.
- **Screen features before training.** Compute monotonicity, trendability and prognosability on the failing trajectories [2, 27]. They would have flagged that the envelope features don't trend for Set_1.

## 4. Suggested order

1. **Data fixes 1.1 and 1.2** (one rebuild, about 10 minutes on a CPU VM). Then rerun leave-one-test-out with and without Set_3 (1.3).
2. **Evaluation:** detection delay, false alarms, α–λ and a score that penalises late predictions. Local, minutes.
3. **Machine-level target or cross-channel features** (1.5). Local, seconds per run.
4. **Trend features**, then FPT plus extrapolation (2.1). Local.
5. **Survival model with censoring** (2.2). Local, scikit-survival.
6. **XJTU-SY loader** (2.4). The biggest step and the one most likely to move the numbers.
7. **CNN on relative inputs**, then domain adaptation once step 6 exists.

## References

1. W. Gousseau, J. Antoni, F. Girardin, J. Griffaton. Analysis of the Rolling Element Bearing data set of the Center for Intelligent Maintenance Systems of the University of Cincinnati. CM2016, 2016. https://hal.science/hal-01715193
2. B. Mousaei Shir-Mohammad et al. When Linear RUL Labels Disagree with Vibration Degradation: A Stage-Aware Target and Dual-Scale Predictor Evaluated on XJTU-SY and IMS. arXiv:2607.28115, 2026. https://arxiv.org/abs/2607.28115
3. C. Peng et al. A Multi-Featured Factor Analysis and Dynamic Window Rectification Method for Remaining Useful Life Prognosis of Rolling Bearings. Entropy 25, 1539, 2023. https://doi.org/10.3390/e25111539
4. S.-Y. Li et al. A Smart System for an Assessment of the Remaining Useful Life of Ball Bearings by Applying Chaos-Based Health Indicators and a Self-Selective Regression Model. Sensors 23, 1267, 2023 (IMS and PRONOSTIA). https://doi.org/10.3390/s23031267
5. T. Gao et al. Data-Driven Method for Predicting Remaining Useful Life of Bearing Based on Bayesian Theory. Sensors 21, 182, 2021. https://doi.org/10.3390/s21010182
6. P. W. Tse, D. Wang. State Space Formulation of Nonlinear Vibration Responses Collected from a Dynamic Rotor-Bearing System: An Extension of Bearing Diagnostics to Bearing Prognostics. Sensors 17, 369, 2017. https://doi.org/10.3390/s17020369
7. H. Luo et al. A Novel Method for Remaining Useful Life Prediction of Roller Bearings Involving the Discrepancy and Similarity of Degradation Trajectories. 2021. https://doi.org/10.1155/2021/2500997
8. C. M. Lillelund et al. RULSurv: A probabilistic survival-based method for early censoring-aware prediction of remaining useful life in ball bearings. arXiv:2405.01614. https://arxiv.org/abs/2405.01614
9. K. Aggarwal et al. Two Birds with One Network: Unifying Failure Event Prediction and Time-to-failure Modeling. arXiv:1812.07142, 2018. https://arxiv.org/abs/1812.07142
10. B. Wang, Y. Lei, N. Li, N. Li. A Hybrid Prognostics Approach for Estimating Remaining Useful Life of Rolling Element Bearings. IEEE Transactions on Reliability 69(1), 401–412, 2020. https://doi.org/10.1109/TR.2018.2882682. Data: https://github.com/WangBiaoXJTU/xjtu-sy-bearing-datasets
11. P. Nectoux et al. PRONOSTIA: An experimental platform for bearings accelerated degradation tests. IEEE International Conference on Prognostics and Health Management, 2012.
12. J. Duan et al. Multiband Envelope Spectra Extraction for Fault Diagnosis of Rolling Element Bearings. Sensors 18, 1466, 2018. https://doi.org/10.3390/s18051466
13. J. Antoni. Fast computation of the kurtogram for the detection of transient faults. Mechanical Systems and Signal Processing 21(1), 108–124, 2007.
14. A. Kiakojouri et al. A Novel Hybrid Technique Combining Improved Cepstrum Pre-Whitening and High-Pass Filtering for Effective Bearing Fault Diagnosis Using Vibration Data. Sensors 23, 9048, 2023. https://doi.org/10.3390/s23229048
15. H. Wen, L. Zhang, J. K. Sinha. From Envelope Spectra to Bearing Remaining Useful Life: An Intelligent Vibration-Based Prediction Model with Quantified Uncertainty. Sensors 24, 7257, 2024. https://doi.org/10.3390/s24227257
16. P. R. de O. da Costa et al. Remaining Useful Lifetime Prediction via Deep Domain Adaptation. arXiv:1907.07480, 2019. https://arxiv.org/abs/1907.07480
17. D. Zhao, F. Liu. Cross-condition and cross-platform remaining useful life estimation via adversarial-based domain adaptation. Scientific Reports 12, 2022. https://doi.org/10.1038/s41598-021-03835-2
18. T. Krokotsch, M. Knaak, C. Gühmann. Improving Semi-Supervised Learning for Remaining Useful Lifetime Estimation Through Self-Supervision. arXiv:2108.08721, 2021. https://arxiv.org/abs/2108.08721
19. Z. Shen et al. A novel dual-dimensional contrastive self-supervised learning-based framework for rolling bearing remaining useful life prediction. Scientific Reports, 2026. https://doi.org/10.1038/s41598-026-38417-7
20. J.-W. Kim, K.-S. Park. Remaining Useful Life Prediction of Bearings via Semi-Supervised Transfer Learning Based on an Anti-Self-Healing Health Indicator. Sensors 25, 3662, 2025. https://doi.org/10.3390/s25123662
21. H. Abburi et al. A Closer Look at Bearing Fault Classification Approaches. arXiv:2309.17001, 2023. https://arxiv.org/abs/2309.17001
22. M. M. R. Shamim et al. Leakage-Robust Evaluation and Data-Scale Sensitivity of Attention-Enhanced Multi-Task Learning for Joint Fault Diagnosis and Remaining Useful Life Estimation. arXiv:2607.16493, 2026. https://arxiv.org/abs/2607.16493
23. F. Wu et al. Remaining Useful Life Prediction Based on Deep Learning: A Survey. Sensors 24, 3454, 2024. https://doi.org/10.3390/s24113454
24. Y. Romano, E. Patterson, E. J. Candès. Conformalized Quantile Regression. arXiv:1905.03222, 2019. https://arxiv.org/abs/1905.03222
25. A. Javanmardi, E. Hüllermeier. Conformal Prediction Intervals for Remaining Useful Lifetime Estimation. arXiv:2212.14612, 2022. https://arxiv.org/abs/2212.14612
26. A. Lawal et al. Benchmarking uncertainty quantification for engineering regression under graded distribution shift. arXiv:2610.35356, 2026. https://arxiv.org/abs/2610.35356
27. L. Huang et al. An Unsupervised Machine Learning Approach for Monitoring Data Fusion and Health Indicator Construction. Sensors 23, 7239, 2023. https://doi.org/10.3390/s23167239
