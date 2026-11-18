## T1. Dataset inventory (results/audit/audit_summary.json)

| quantity | student_test | train |
|---|---|---|
| trips | 10.0 | 80.0 |
| obs_total | 19160.0 | 208417.0 |
| obs_min | 262.0 | 361.0 |
| obs_median | 1420.0 | 1529.0 |
| obs_max | 3958.0 | 19313.0 |
| route_entries_total | 3477.0 | 31336.0 |
| nodes_median | 6596.5 | 9608.0 |
| arcs_median | 13145.0 | 19526.5 |
| frac_dt_1s_mean | 0.982 | 0.9383 |
| gaps_gt30s | 2.0 | 133.0 |
| max_gap_s | 210.0 | 153064.0 |
| nan_values | 0.0 | 0.0 |
| non_monotonic_trips | 0.0 | 0.0 |
| trips_with_route_breaks | 1.0 | 10.0 |
| trips_with_repeated_route_arcs | 1.0 | 9.0 |
| dup_arcs | 128.0 | 1775.0 |
| frac_arcs_with_reverse_mean | 0.9269 | 0.9216 |
| proj_max_err_m | 0.1082 | 0.6798 |


## T2. Proxy-label alignment and candidate generation

| partition | obs | proxy_labelled_obs | coverage_obs_weighted | coverage_trip_mean | median_align_dist_m | mean_candidates | obs_without_candidates | fallback_100m | fallback_200m | candidate_miss_rate |
|---|---|---|---|---|---|---|---|---|---|---|
| train | 208417 | 185862 | 0.8918 | 0.9762 | 4.6553 | 7.9438 | 108 | 16863 | 1258 | 0.006 |
| student_test | 19160 | 19133 | 0.9986 | 0.9993 | 4.7458 | 7.9734 | 0 | 0 | 0 | 0.0007 |


## T3. Five-model comparison (5-fold trip-grouped CV on 80 train trips; student_test = 10 trips, classifier only)

| model | family | cv_macro_f1_mean | cv_macro_f1_std | cv_top1_mean | cv_logloss_mean | test_top1 | test_cand_accuracy | test_cand_precision | test_cand_recall | test_cand_macro_f1 | test_log_loss | test_continuity_trip_mean | test_route_f1_trip_mean | fit_s | infer_ms_per_1k_obs |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| logreg | Linear / probabilistic | 0.8442 | 0.0323 | 0.8515 | 0.2016 | 0.8605 | 0.9165 | 0.6141 | 0.9641 | 0.8501 | 0.1802 | 0.979 | 0.9207 | 1.8616 | 1.2511 |
| gnb | Probabilistic (generative) | 0.8294 | 0.0213 | 0.8317 | 0.8052 | 0.8334 | 0.8981 | 0.5661 | 0.9269 | 0.8207 | 0.8242 | 0.9696 | 0.893 | 0.5452 | 2.4279 |
| dtree | Tree-based | 0.8735 | 0.0356 | 0.8456 | 0.1875 | 0.86 | 0.9342 | 0.6745 | 0.9549 | 0.8758 | 0.1634 | 0.9695 | 0.9103 | 14.0745 | 1.0249 |
| hgb | Boosting | 0.8841 | 0.0352 | 0.8516 | 0.1579 | 0.8658 | 0.9411 | 0.6998 | 0.9578 | 0.887 | 0.1423 | 0.9741 | 0.9136 | 6.6572 | 12.0902 |
| rf | Ensemble (bagging) | 0.8935 | 0.0338 | 0.8505 | 0.1421 | 0.8617 | 0.9472 | 0.7285 | 0.9468 | 0.8962 | 0.1287 | 0.9739 | 0.9141 | 282.259 | 78.5059 |


Configurations:

- **logreg**: `{"C": 1.0, "class_weight": "balanced", "max_iter": 2000}`
- **gnb**: `{"var_smoothing": 1e-09}`
- **dtree**: `{"max_depth": 12, "min_samples_leaf": 50, "class_weight": "balanced"}`
- **hgb**: `{"max_iter": 300, "learning_rate": 0.1, "max_leaf_nodes": 31, "min_samples_leaf": 20, "l2_regularization": 0.0, "class_weight": "balanced", "early_stopping": true, "scoring": "loss", "validation_fraction": 0.1, "n_iter_no_change": 20}`
- **rf**: `{"n_estimators": 150, "max_depth": 16, "min_samples_leaf": 20, "max_features": "sqrt", "class_weight": "balanced_subsample", "n_jobs": -1}`


## T4. Untuned vs tuned HistGradientBoosting (identical folds and metrics)

| model | cv_macro_f1 | cv_macro_f1_std | cv_top1 | cv_top1_std | cv_log_loss | test_top1 | test_macro_f1 | test_log_loss | fit_s | infer_ms_per_1k_obs | n_iter |
|---|---|---|---|---|---|---|---|---|---|---|---|
| hgb_untuned | 0.8841 | 0.0352 | 0.8516 | 0.0562 | 0.1579 | 0.8658 | 0.887 | 0.1423 | 6.2954 | 13.0015 | 102 |
| hgb_tuned | 0.9126 | 0.033 | 0.854 | 0.0573 | 0.1026 | 0.8665 | 0.9179 | 0.0868 | 25.4894 | 54.9205 | 500 |


Optuna TPE: 11 trials, 20.6 min wall time, objective = mean grouped-CV observation Top-1. Best params: `{"learning_rate": 0.029180149047462245, "max_leaf_nodes": 48, "min_samples_leaf": 34, "l2_regularization": 0.019069966103000432, "max_features": 0.8711055768358081, "class_weight": null, "max_iter": 500, "early_stopping": true, "scoring": "loss", "validation_fraction": 0.1, "n_iter_no_change": 20}`

Search space: `{
  "learning_rate": "log-uniform [0.02, 0.3]",
  "max_leaf_nodes": "int [15, 127]",
  "min_samples_leaf": "log-int [10, 300]",
  "l2_regularization": "log-uniform [1e-4, 10]",
  "max_features": "uniform [0.4, 1.0]",
  "class_weight": "{balanced, None}",
  "fixed": "max_iter=500 with early stopping (loss, 10% val, patience 20)"
}`


## T5. Decoder grid on 30 training trips using out-of-fold probabilities

| beta | w_emit | train_oof_hmm_top1 | secs |
|---|---|---|---|
| 3.0 | 0.5 | 0.9319 | 8.0883 |
| 3.0 | 1.0 | 0.9314 | 8.1608 |
| 3.0 | 2.0 | 0.9285 | 8.3773 |
| 6.0 | 0.5 | 0.9314 | 8.3452 |
| 6.0 | 1.0 | 0.9285 | 7.966 |
| 6.0 | 2.0 | 0.9255 | 8.4874 |
| 10.0 | 0.5 | 0.9293 | 8.5377 |
| 10.0 | 1.0 | 0.9264 | 8.6995 |
| 10.0 | 2.0 | 0.9234 | 8.2492 |
| 20.0 | 0.5 | 0.9264 | 8.1464 |
| 20.0 | 1.0 | 0.9234 | 7.9926 |
| 20.0 | 2.0 | 0.9205 | 8.7885 |
| 40.0 | 0.5 | 0.9234 | 8.6903 |
| 40.0 | 1.0 | 0.9205 | 8.3097 |
| 40.0 | 2.0 | 0.9173 | 8.2018 |

Classifier-only OOF Top-1 on the same 30 trips: 0.8564


## T6. Classifier-only vs classifier+HMM on student_test (per trip)

| trip_id | n_obs | n_aligned | clf_top1 | hmm_top1 | clf_continuity | hmm_continuity | clf_breaks | hmm_breaks | clf_route_precision | hmm_route_precision | clf_route_recall | hmm_route_recall | clf_route_f1 | hmm_route_f1 | hmm_restarts | hmm_fixed | hmm_broke | hmm_s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 00000000 | 2503 | 2503 | 0.9481 | 0.9804 | 0.9888 | 0.9992 | 28 | 2 | 0.929 | 0.9953 | 0.9993 | 1.0 | 0.9628 | 0.9976 | 3 | 95 | 14 | 0.1087 |
| 00000007 | 1354 | 1354 | 0.9239 | 0.8877 | 0.9985 | 1.0 | 2 | 0 | 0.9751 | 0.9892 | 0.993 | 0.993 | 0.984 | 0.9911 | 2 | 32 | 81 | 0.0438 |
| 00000009 | 1049 | 1049 | 0.8599 | 0.9037 | 0.9704 | 0.9971 | 31 | 3 | 0.8417 | 0.9535 | 0.942 | 0.9716 | 0.889 | 0.9625 | 2 | 64 | 18 | 0.166 |
| 00000040 | 2995 | 2995 | 0.9272 | 0.9716 | 0.9927 | 1.0 | 22 | 0 | 0.8862 | 0.9992 | 0.9956 | 1.0 | 0.9377 | 0.9996 | 2 | 155 | 22 | 0.1728 |
| 00000052 | 262 | 262 | 0.958 | 0.9962 | 0.9808 | 1.0 | 5 | 0 | 0.9364 | 1.0 | 0.9701 | 0.9969 | 0.9529 | 0.9984 | 1 | 10 | 0 | 0.0223 |
| 00000056 | 3958 | 3931 | 0.8985 | 0.9537 | 0.9431 | 0.9985 | 225 | 6 | 0.8803 | 0.9621 | 0.9669 | 0.9992 | 0.9216 | 0.9803 | 3 | 270 | 53 | 0.3347 |
| 00000065 | 768 | 768 | 0.8789 | 0.9688 | 0.983 | 1.0 | 13 | 0 | 0.8678 | 0.9824 | 0.9786 | 1.0 | 0.9199 | 0.9911 | 2 | 72 | 3 | 0.1111 |
| 00000076 | 1486 | 1486 | 0.8984 | 0.9697 | 0.9677 | 0.9973 | 48 | 4 | 0.8163 | 0.9593 | 0.9689 | 0.9984 | 0.8861 | 0.9785 | 1 | 120 | 14 | 0.6087 |
| 00000077 | 3911 | 3911 | 0.6957 | 0.7732 | 0.9928 | 1.0 | 28 | 0 | 0.6763 | 0.9592 | 0.9945 | 1.0 | 0.8051 | 0.9792 | 3 | 664 | 361 | 0.3429 |
| 00000091 | 874 | 874 | 0.8719 | 0.9348 | 0.9576 | 0.9954 | 37 | 4 | 0.9029 | 0.9693 | 0.9812 | 0.9956 | 0.9404 | 0.9823 | 2 | 68 | 13 | 0.0952 |


Aggregates:

| metric | value |
|---|---|
| obs_weighted_clf_top1 | 0.8665 |
| obs_weighted_hmm_top1 | 0.9173 |
| trip_mean_clf_top1 | 0.886 |
| trip_mean_hmm_top1 | 0.934 |
| trip_mean_clf_continuity | 0.9776 |
| trip_mean_hmm_continuity | 0.9988 |
| trip_mean_clf_breaks | 43.9 |
| trip_mean_hmm_breaks | 1.9 |
| trip_mean_clf_route_precision | 0.8712 |
| trip_mean_clf_route_recall | 0.979 |
| trip_mean_clf_route_f1 | 0.92 |
| trip_mean_hmm_route_precision | 0.977 |
| trip_mean_hmm_route_recall | 0.9955 |
| trip_mean_hmm_route_f1 | 0.9861 |
| trip_mean_hmm_restarts | 2.1 |
| trip_mean_hmm_segments | 2.1 |
| trip_mean_hmm_no_cand | 0.0 |
| trip_mean_hmm_fixed | 155.0 |
| trip_mean_hmm_broke | 57.9 |
| trip_mean_hmm_s | 0.2006 |
| classifier_only_top1_on_tuning_trips | 0.8564 |

## T7. Overfitting check: train (in-sample, training subsample) vs CV vs student_test
| model | train_macro_f1 | cv_macro_f1 | test_macro_f1 | train_top1 | cv_top1 | test_top1 | train_log_loss | gap_train_minus_cv_macro_f1 |
|---|---|---|---|---|---|---|---|---|
| logreg | 0.8464 | 0.8442 | 0.8501 | 0.8552 | 0.8515 | 0.8605 | 0.1836 | 0.0022 |
| gnb | 0.8288 | 0.8294 | 0.8207 | 0.833 | 0.8317 | 0.8334 | 0.7416 | -0.0006 |
| dtree | 0.8864 | 0.8735 | 0.8758 | 0.8641 | 0.8456 | 0.86 | 0.1346 | 0.0129 |
| rf | 0.9072 | 0.8935 | 0.8962 | 0.8725 | 0.8505 | 0.8617 | 0.1128 | 0.0137 |
| hgb | 0.8926 | 0.8841 | 0.887 | 0.8699 | 0.8516 | 0.8658 | 0.1316 | 0.0085 |
| hgb_tuned | 0.9324 | 0.9126 | 0.9179 | 0.887 | 0.854 | 0.8665 | 0.0725 | 0.0198 |
