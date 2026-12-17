# Source manifest — comprehensive results report (2026-12-16)

Every number in the report and in the CSV deliverables is read from one of the files below. Files were opened read-only; none was modified. SHA-256 values were computed when the report was built.

Prediction checkpoints read by `scripts/verify_a7_paired.py` (Exp 10 per-cell predictions under `data/interim/temporal_experiment10/` and the unified-benchmark `MARKOV_H5.parquet`) are large local artefacts and are not hashed here. Only stored predictions were read; nothing was refitted.

## A. Result files feeding the master table

| File | SHA-256 |
|---|---|
| `results/canonical_baselines_actions15_360current_v1_2026-11-19/model_comparison.csv` | `fde6a80836940c1a6634e444dba76f7f037b9809195fa683073bbe8cf3a61441` |
| `results/context_aware_event_prediction_v3/model_comparison.csv` | `e1679a9c5a464d70ecf6b0d334d78b6f32c13e30b42bd41d715d1d1c1c7f5b8e` |
| `results/logistic_h5_experiment6a_actions15_360current_v1_2026-11-23/model_comparison.csv` | `48f71ee3b2f6ead3f5c5fef71bfe24785e870afbd3e47df1f311fd5f2fdf9502` |
| `results/logistic_regression_f0_2026-11-17/model_comparison.csv` | `d283d58ede0dbed0d306f7d169fd6d8f08728e587aca888d29b987e1f6e2fbbe` |
| `results/lstm_h5_experiment6c_actions15_360current_v1_2026-11-25/model_comparison.csv` | `d4ddcb0c9c74b40b988c44896effce433ae4103ab19c94e41a3118706c67ad50` |
| `results/markov_hmm_cost_sensitive_v2/model_comparison.csv` | `13b9412df8d9d31536456f9f693673f15aba80a45940ad88e4749989018d4eb4` |
| `results/markov_hmm_pilot/metrics_summary.csv` | `616484fca0b0845993489b06d6e5178bea7123a277ffd5ed39750cca1f985f6a` |
| `results/mlp_h5_experiment6b_actions15_360current_v1_2026-11-23/model_comparison.csv` | `5d1a893e87a613b2fda959731d70333b07b8be29982f177e48add80042ddc32f` |
| `results/random_forest_h5_experiment7_actions15_360current_v1_2026-11-26/model_comparison.csv` | `edb008637e684a23f3cbd14a69e18fb000c99522b312d6ce42f683e5e9241e0b` |
| `results/spatial_features_experiment8_2026-12-08/model_comparison.csv` | `50765e640da61d7aea535b5849bf942488d39f4100dc18f6116c5e512d87399e` |
| `results/spatial_features_experiment8_2026-12-08/tables/exploratory_complete_case.csv` | `4595529616f19e40ff3fb3d68e5a6d7227f6ff1180568d6ddf0b1ad73fc9429b` |
| `results/temporal_features_experiment10_2026-12-15/final/model_metrics.csv` | `ca8e22ea3b6e1ab036573fa915cdc121b85e9102bd3761b7172e03f79b9b7996` |
| `results/unified_benchmark_audit_2026-12-07/tables/all_configurations_metrics.csv` | `a80fb57a9c93b19fa0b67311f89440ba773b331f20ccdc38de74fbf948257722` |
| `results/unified_spatial_benchmark_experiment9_2026-12-09/exploratory_logo.csv` | `da07c15037a84bcaa0bd1ba5388f0cb8972f11042a3a3c7fa3b779d6efe36be6` |
| `results/unified_spatial_benchmark_experiment9_2026-12-09/model_comparison.csv` | `58a50fce48e9c853877fb5ee7023c063e5acae7778e32d8a3bf004f8644f87f2` |
| `results/unified_spatial_benchmark_experiment9_2026-12-09/tables/complete_case_analysis.csv` | `e391a0897d0a6e7555e8abcf0649ba29f55e87e59defa3797bcd665f0e861999` |
| `results/unified_spatial_benchmark_experiment9_2026-12-09/tables/goalkeeper_exclusion_sensitivity.csv` | `e002bec79ab154af53d6cac8d4b5834a7c0cd5b47ecee553cdd5adaab55f2d82` |
| `results/unified_spatial_benchmark_experiment9_2026-12-09/tables/neural_seed_sensitivity.csv` | `19e491faa82f58e3791da17c945b44c1dbd2a8a571d3e32662efb1494244f28d` |
| `results/unified_spatial_benchmark_experiment9_2026-12-09/tables/neural_tuning_sensitivity.csv` | `c85ff7e37e69a72615b9b52376f18196a1a3bef5b4ac3340c4fb45e5a1430c9d` |
| `results/unified_spatial_benchmark_experiment9_2026-12-09/tables/rf_lambda_sensitivity.csv` | `b56df0d213500ac1453a8ed5aad03ec320de3014929d707ecaa7d060f9dd7ba1` |
| `results/xgboost_experiment5_actions15_360current_v1_2026-11-20/model_comparison.csv` | `4ed8be86e665587d151ebfa53543491109a1c336a807c851d21c53ff2d08703c` |
| `results/xgboost_experiment5b_h2_actions15_360current_v1_2026-11-21/model_comparison.csv` | `b5251ec2760c67df70a07d8fe18134f1c37a922569cffb03f99e54b56ed91a8b` |

## B. Further result and documentation files (figures, verification, interpretation)

| File | SHA-256 |
|---|---|
| `results/unified_benchmark_audit_2026-12-07/tables/calibration_summary.csv` | `bd22363fc0a8ebce4f9323f75c6e8da40ac9694fb21cf60ca25f03d19704abc6` |
| `results/unified_spatial_benchmark_experiment9_2026-12-09/tables/coverage_matrix_final.csv` | `280e91f0814be4625c7483c3f29b8a48fd7db7992aa193ff6a75b4b7f71964ac` |
| `results/unified_spatial_benchmark_experiment9_2026-12-09/tables/statistical_tests.csv` | `0e58eb4cffbd56736b5ab2a782112ebcac63198b8d989c75e8f381072f435fb2` |
| `results/unified_spatial_benchmark_experiment9_2026-12-09/tables/feature_group_comparison.csv` | `7e87cb04c7b17b802ccc292a7f9ca6aaaef446148018c6b27eddbe8ae239f3ff` |
| `results/unified_spatial_benchmark_experiment9_2026-12-09/tables/calibration_bins.csv` | `ff1a7e8f02cbe53a9ed5c8db1705395194ac36cf1f4791c6a4239c4618bddcba` |
| `results/temporal_features_experiment10_2026-12-15/final/confirmatory_comparisons.csv` | `f95ebd0a12366436b2d6d36b2b1a006db636bd1ba58c778ead96e848cc7410b2` |
| `results/temporal_features_experiment10_2026-12-15/final/descriptive_comparisons.csv` | `3d715f6262424674cdfa1dcc9888923dae1a037ec7261d25ed7fa102c9e1954b` |
| `results/temporal_features_experiment10_2026-12-15/final/per_match_delta_confirmatory.csv` | `104775953a1e7b12c135460f877f4cb751ea279f3adcf283387a36bd8e6ce93d` |
| `results/temporal_features_experiment10_2026-12-15/final/per_class_metrics.csv` | `8cbfcc8e76a18350a4e5a636d8f63df81f410851c553cef9b27d870a71c4b058` |
| `results/temporal_features_experiment10_2026-12-15/final/model_metrics.csv` | `ca8e22ea3b6e1ab036573fa915cdc121b85e9102bd3761b7172e03f79b9b7996` |
| `results/temporal_features_experiment10_2026-12-15/final/summary.json` | `4070d51b1f6efb6e388ad0d553660fe730675877e6ea6a479c77ac5cfab70692` |
| `results/temporal_features_experiment10_2026-12-15/audit/mlr_convergence.csv` | `36ffed8075feb1d4af7a757d870add63793a356b00cc22a8a866e203ece809f6` |
| `results/temporal_features_experiment10_2026-12-15/tests/gate1_baseline_checkpoints.csv` | `3b5eaa62fe26281eab7ecbed498ebcf96167fc8d5f08aede1566ec69835c9a14` |
| `results/temporal_features_experiment10_2026-12-15/tests/gate1_input_verification.json` | `415f12b913a85a01b34b28a17e10f2d75aae7397c44834cc4e264b2a78559a21` |
| `results/temporal_features_experiment10_2026-12-15/feature_cards/temporal_feature_cards.csv` | `7f578ac55eed99c5d3f5613ce3fb61048acce3b89fe2249e852ccaf8d0495194` |
| `results/temporal_features_experiment10_2026-12-15/concern_resolutions.md` | `3d9ca41024b5454b1d167cd6b481fbbf9b44e79410cf865a99d2810e7c9aa462` |
| `results/temporal_features_experiment10_2026-12-15/report_final/Experiment10_Final_Report.tex` | `a370cd98590f8d1afda2de2060fe9584e2362c23ae728b9a6e43e652ca00da91` |
| `results/spatial_features_experiment8_2026-12-08/tables/mlr_solver_validation.csv` | `521c005658a4f198ea6b96a2e19be6e20e003ff48272c5d4bc000af1d192490b` |
| `results/spatial_features_experiment8_2026-12-08/spatial_feature_registry.csv` | `d54af6a895a85b1c5da9ebb018d60c2a6b88f9ca2b44ee0248f5673850d254b8` |
| `reports/pre_experiment10_methodology_review_2026-12-15/temporal_data_audit.md` | `97dd381f3e5661850ee4d8cea929d354f86a254c9002f47f851bf764c3632630` |
| `docs/mathematical_notation_standard.md` | `2a5ed1af590e60f6033c2afcf6455855ae54e61ae32b17bc35d78c431f2ada9e` |
| `docs/model_and_feature_terminology.md` | `ec64032021d5111bf6d5b2b7e573a35952e00f1e24833ab02457110c2c4a5278` |

## C. Code and configuration inspected for formula verification (read-only)

| File | SHA-256 |
|---|---|
| `src/unified_benchmark/fast_models.py` | `3b655dad959bfdbbcd8effc2167c744004b5efcc87ee075bf5686b48c5289fa2` |
| `src/unified_benchmark/evaluation.py` | `4a9a2d1504193c1d1e03434eead1b84f0c52b1049f956d02a74de3bad957d065` |
| `src/unified_spatial_experiment9/models_count.py` | `9f5c99ab55ba914b9ef4561e79a8441ef44a6a873ea3febe33d81c2082779f2a` |
| `src/unified_spatial_experiment9/models_neural.py` | `654609383cec6224da2304b37c0d513807b296ece30528cf774c3d37ef99b42e` |
| `src/spatial_experiment8/models.py` | `df17e9447e391aeca1f4dd6bcd1a177a129ecaa71e921a4223521b1e895d5f90` |
| `scripts/unified_spatial_experiment9/run_worker.py` | `9912ced94ae62f12ca38c03e93b4d506d16b8021d6c330a4359d1e47b3e49fc5` |
| `scripts/temporal_experiment10/run_worker.py` | `b55a4ae58e0c2455731b1a205bda98f2f722c0ddcca54db7ef1979c124aa1d85` |
| `configs/unified_spatial_benchmark_experiment9_v1.yaml` | `15424c2b4612a4e3ce8d60cd754e780a49610b7b679428a13f77291b9b8810ba` |
| `src/temporal_experiment10/features.py` | `2abc0bbed4f6ec3123e98dbbaace263e6fc9c84e8345791eb8b5c80c7968561c` |

## D. Outputs produced in this directory

| Output | Produced by |
|---|---|
| `master_results_all_models_all_variants.csv`, `unified_main_comparison.csv`, `model_feature_coverage_matrix.csv`, `tables/master_summary.json`, `tables/history_only_tuned_protocol.csv` | `scripts/build_master_results.py` |
| `tables/a6_inference_reproduction.csv` | `scripts/verify_a6_inference.py` |
| `tables/a7_posthoc_paired_comparisons.csv` | `scripts/verify_a7_paired.py` |
| `figures/fig01–fig10*.png` | `scripts/make_figures.py` |
| `tables/tex/*.tex`, `tables/coverage_condensed.csv` | `scripts/make_report_tables.py` |
| `Bachelor_Thesis_Comprehensive_Mathematical_Results_2026-12-16.{tex,pdf}` | written by hand; compiled with pdflatex (3 passes) |
| `external_audit_response.md`, `claim_verification_matrix.csv`, `experiment10_errata.md`, `mathematical_formula_reference.md`, `report_verification_notes.md`, this file | written by hand from the evidence above |
| `results/temporal_features_experiment10_2026-12-15/report_final/Experiment10_Final_Report_v1.1.{tex,pdf}` | v1.0 copied, errata E1–E14 applied (documentation only) |
| **v1.1 additions (2026-12-17)** | |
| `master_results_all_models_all_variants.csv`, `tables/master_summary.json` (rebuilt: `has_spatial` fix, new `ece_convention` column, `dedup_rule`, `n_variant_configuration_pairs_group_A`, `n_duplicate_records_with_different_ece`) | `scripts/build_master_results.py` |
| `tables/ece_convention_check.csv` (reads `data/interim/unified_benchmark_audit/predictions/{MLR_H5,MARKOV_H1,MARKOV_H2,MARKOV_H5}.parquet`, read-only) | `scripts/verify_ece_conventions.py` |
| `tables/tex/appendix_groupA.tex` (caption states the deduplication rule) | `scripts/make_report_tables.py` |
| `Bachelor_Thesis_Comprehensive_Mathematical_Results_2026-12-16_v1.1.{tex,pdf}` | v1.0 copied and corrected by hand; pdflatex (3 passes) |
| `final_audit_response_2026-12-17.md`; v1.1 rewrite of `mathematical_formula_reference.md`; section 9 of `report_verification_notes.md`; errata E15–E19 in `experiment10_errata.md` | written by hand from the evidence above |
| `v1.0_original/` | byte copy of all v1.0 files |
| `results/temporal_features_experiment10_2026-12-15/report_final/Experiment10_Final_Report_v1.2.{tex,pdf}` | v1.1 copied, errata E15–E19 applied (notation only) |
