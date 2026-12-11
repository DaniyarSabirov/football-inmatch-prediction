# Progress - experiment 8 (spatial features)

Last update: 2026-12-09T16:12:29+01:00. Generated from `progress.json` (do not edit by hand).

Continuation: `caffeinate -dims & ; .venv/bin/python -u scripts/spatial_experiment8/run_training.py --resume (skips every completed (config, fold) checkpoint); see CONTINUATION.md`

## Completed (199)

| Task | Phase | Started | Finished | Outputs | Notes |
|---|---|---|---|---|---|
| feature_extraction | features | 2026-12-08T16:08:17+01:00 | 2026-12-08T16:13:42+01:00 | `data/interim/spatial_features_experiment8/spatial_features.parquet`<br>`results/spatial_features_experiment8_2026-12-08/tables/feature_table_manifest.json` | 690147 rows, sha256 d6224a9a11df |
| primary|MLR|H1|fold0 | training | 2026-12-08T17:10:14+01:00 | 2026-12-08T17:13:11+01:00 | `data/interim/spatial_features_experiment8/checkpoints/primary/MLR/H1/fold0` | 177s |
| primary|XGB|H1|fold0 | training | 2026-12-08T17:10:14+01:00 | 2026-12-08T17:31:48+01:00 | `data/interim/spatial_features_experiment8/checkpoints/primary/XGB/H1/fold0` | 394s |
| primary|MLR|H1|fold1 | training | 2026-12-08T17:13:11+01:00 | 2026-12-08T17:16:48+01:00 | `data/interim/spatial_features_experiment8/checkpoints/primary/MLR/H1/fold1` | 217s |
| primary|MLR|H1|fold2 | training | 2026-12-08T17:16:48+01:00 | 2026-12-08T17:20:37+01:00 | `data/interim/spatial_features_experiment8/checkpoints/primary/MLR/H1/fold2` | 229s |
| primary|MLR|H1|fold3 | training | 2026-12-08T17:20:37+01:00 | 2026-12-08T17:24:31+01:00 | `data/interim/spatial_features_experiment8/checkpoints/primary/MLR/H1/fold3` | 233s |
| primary|MLR|H1|fold4 | training | 2026-12-08T17:24:31+01:00 | 2026-12-08T17:27:57+01:00 | `data/interim/spatial_features_experiment8/checkpoints/primary/MLR/H1/fold4` | 206s |
| primary|MLR|H1+S-GEO|fold0 | training | 2026-12-08T17:27:59+01:00 | 2026-12-08T17:55:18+01:00 | `data/interim/spatial_features_experiment8/checkpoints/primary/MLR/H1_S-GEO/fold0` | 1639s |
| primary|XGB|H1|fold1 | training | 2026-12-08T17:31:48+01:00 | 2026-12-08T17:38:51+01:00 | `data/interim/spatial_features_experiment8/checkpoints/primary/XGB/H1/fold1` | 423s |
| evaluation | evaluation | 2026-12-08T17:35:54+01:00 | 2026-12-09T16:09:56+01:00 | `model_comparison.csv`<br>`bootstrap_comparisons.csv`<br>`spatial_improvements.csv` | 46 prediction sets evaluated; 0 missing |
| primary|XGB|H1|fold2 | training | 2026-12-08T17:38:51+01:00 | 2026-12-08T17:44:51+01:00 | `data/interim/spatial_features_experiment8/checkpoints/primary/XGB/H1/fold2` | 360s |
| primary|XGB|H1|fold3 | training | 2026-12-08T17:44:51+01:00 | 2026-12-08T17:49:26+01:00 | `data/interim/spatial_features_experiment8/checkpoints/primary/XGB/H1/fold3` | 275s |
| primary|XGB|H1|fold4 | training | 2026-12-08T17:49:26+01:00 | 2026-12-08T17:53:56+01:00 | `data/interim/spatial_features_experiment8/checkpoints/primary/XGB/H1/fold4` | 270s |
| primary|XGB|H1+S-GEO|fold0 | training | 2026-12-08T17:53:57+01:00 | 2026-12-08T17:59:59+01:00 | `data/interim/spatial_features_experiment8/checkpoints/primary/XGB/H1_S-GEO/fold0` | 362s |
| primary|MLR|H1+S-GEO|fold1 | training | 2026-12-08T17:55:18+01:00 | 2026-12-08T18:27:33+01:00 | `data/interim/spatial_features_experiment8/checkpoints/primary/MLR/H1_S-GEO/fold1` | 1935s |
| primary|XGB|H1+S-GEO|fold1 | training | 2026-12-08T17:59:59+01:00 | 2026-12-08T18:07:16+01:00 | `data/interim/spatial_features_experiment8/checkpoints/primary/XGB/H1_S-GEO/fold1` | 437s |
| primary|XGB|H1+S-GEO|fold2 | training | 2026-12-08T18:07:16+01:00 | 2026-12-08T18:15:13+01:00 | `data/interim/spatial_features_experiment8/checkpoints/primary/XGB/H1_S-GEO/fold2` | 476s |
| primary|XGB|H1+S-GEO|fold3 | training | 2026-12-08T18:15:13+01:00 | 2026-12-08T18:22:24+01:00 | `data/interim/spatial_features_experiment8/checkpoints/primary/XGB/H1_S-GEO/fold3` | 431s |
| primary|XGB|H1+S-GEO|fold4 | training | 2026-12-08T18:22:24+01:00 | 2026-12-08T18:28:12+01:00 | `data/interim/spatial_features_experiment8/checkpoints/primary/XGB/H1_S-GEO/fold4` | 349s |
| primary|MLR|H1+S-GEO|fold2 | training | 2026-12-08T18:27:33+01:00 | 2026-12-08T18:54:42+01:00 | `data/interim/spatial_features_experiment8/checkpoints/primary/MLR/H1_S-GEO/fold2` | 1629s |
| primary|XGB|H5|fold0 | training | 2026-12-08T18:28:12+01:00 | 2026-12-08T18:36:16+01:00 | `data/interim/spatial_features_experiment8/checkpoints/primary/XGB/H5/fold0` | 484s |
| primary|XGB|H5|fold1 | training | 2026-12-08T18:36:16+01:00 | 2026-12-08T18:45:04+01:00 | `data/interim/spatial_features_experiment8/checkpoints/primary/XGB/H5/fold1` | 527s |
| primary|XGB|H5|fold2 | training | 2026-12-08T18:45:04+01:00 | 2026-12-08T18:54:13+01:00 | `data/interim/spatial_features_experiment8/checkpoints/primary/XGB/H5/fold2` | 548s |
| primary|XGB|H5|fold3 | training | 2026-12-08T18:54:13+01:00 | 2026-12-08T19:02:18+01:00 | `data/interim/spatial_features_experiment8/checkpoints/primary/XGB/H5/fold3` | 485s |
| primary|MLR|H1+S-GEO|fold3 | training | 2026-12-08T18:54:42+01:00 | 2026-12-08T19:26:49+01:00 | `data/interim/spatial_features_experiment8/checkpoints/primary/MLR/H1_S-GEO/fold3` | 1926s |
| primary|XGB|H5|fold4 | training | 2026-12-08T19:02:18+01:00 | 2026-12-08T19:10:13+01:00 | `data/interim/spatial_features_experiment8/checkpoints/primary/XGB/H5/fold4` | 475s |
| primary|XGB|H5+S-GEO|fold0 | training | 2026-12-08T19:10:14+01:00 | 2026-12-08T19:22:29+01:00 | `data/interim/spatial_features_experiment8/checkpoints/primary/XGB/H5_S-GEO/fold0` | 735s |
| primary|XGB|H5+S-GEO|fold1 | training | 2026-12-08T19:22:29+01:00 | 2026-12-08T19:33:14+01:00 | `data/interim/spatial_features_experiment8/checkpoints/primary/XGB/H5_S-GEO/fold1` | 645s |
| primary|MLR|H1+S-GEO|fold4 | training | 2026-12-08T19:26:49+01:00 | 2026-12-08T20:01:46+01:00 | `data/interim/spatial_features_experiment8/checkpoints/primary/MLR/H1_S-GEO/fold4` | 2096s |
| primary|XGB|H5+S-GEO|fold2 | training | 2026-12-08T19:33:14+01:00 | 2026-12-08T19:45:05+01:00 | `data/interim/spatial_features_experiment8/checkpoints/primary/XGB/H5_S-GEO/fold2` | 711s |
| primary|XGB|H5+S-GEO|fold3 | training | 2026-12-08T19:45:05+01:00 | 2026-12-08T19:55:59+01:00 | `data/interim/spatial_features_experiment8/checkpoints/primary/XGB/H5_S-GEO/fold3` | 654s |
| primary|XGB|H5+S-GEO|fold4 | training | 2026-12-08T19:55:59+01:00 | 2026-12-08T20:06:11+01:00 | `data/interim/spatial_features_experiment8/checkpoints/primary/XGB/H5_S-GEO/fold4` | 612s |
| primary|MLR|H5|fold0 | training | 2026-12-08T20:01:46+01:00 | 2026-12-08T20:14:14+01:00 | `data/interim/spatial_features_experiment8/checkpoints/primary/MLR/H5/fold0` | 748s |
| primary|XGB|H2|fold0 | training | 2026-12-08T20:06:11+01:00 | 2026-12-08T20:19:42+01:00 | `data/interim/spatial_features_experiment8/checkpoints/primary/XGB/H2/fold0` | 811s |
| primary|MLR|H5|fold1 | training | 2026-12-08T20:14:14+01:00 | 2026-12-08T20:26:58+01:00 | `data/interim/spatial_features_experiment8/checkpoints/primary/MLR/H5/fold1` | 764s |
| primary|XGB|H2|fold1 | training | 2026-12-08T20:19:42+01:00 | 2026-12-08T20:33:26+01:00 | `data/interim/spatial_features_experiment8/checkpoints/primary/XGB/H2/fold1` | 823s |
| primary|MLR|H5|fold2 | training | 2026-12-08T20:26:58+01:00 | 2026-12-08T20:38:36+01:00 | `data/interim/spatial_features_experiment8/checkpoints/primary/MLR/H5/fold2` | 699s |
| primary|XGB|H2|fold2 | training | 2026-12-08T20:33:26+01:00 | 2026-12-08T20:46:13+01:00 | `data/interim/spatial_features_experiment8/checkpoints/primary/XGB/H2/fold2` | 768s |
| primary|MLR|H5|fold3 | training | 2026-12-08T20:38:36+01:00 | 2026-12-08T20:51:27+01:00 | `data/interim/spatial_features_experiment8/checkpoints/primary/MLR/H5/fold3` | 770s |
| primary|XGB|H2|fold3 | training | 2026-12-08T20:46:13+01:00 | 2026-12-08T21:07:46+01:00 | `data/interim/spatial_features_experiment8/checkpoints/primary/XGB/H2/fold3` | 1292s |
| primary|MLR|H5|fold4 | training | 2026-12-08T20:51:27+01:00 | 2026-12-08T21:17:23+01:00 | `data/interim/spatial_features_experiment8/checkpoints/primary/MLR/H5/fold4` | 1556s |
| primary|MLR|H5+S-GEO+S-VIS|fold0 | training | 2026-12-08T21:03:33+01:00 | 2026-12-08T21:32:52+01:00 | `data/interim/spatial_features_experiment8/checkpoints/primary/MLR/H5_S-GEO_S-VIS/fold0` | 1758s |
| primary|XGB|H2|fold4 | training | 2026-12-08T21:07:46+01:00 | 2026-12-08T21:39:34+01:00 | `data/interim/spatial_features_experiment8/checkpoints/primary/XGB/H2/fold4` | 1907s |
| primary|MLR|H5+S-GEO|fold0 | training | 2026-12-08T21:17:26+01:00 | 2026-12-08T23:02:37+01:00 | `data/interim/spatial_features_experiment8/checkpoints/primary/MLR/H5_S-GEO/fold0` | 6311s |
| primary|MLR|H5+S-GEO+S-VIS|fold1 | training | 2026-12-08T21:32:52+01:00 | 2026-12-08T21:54:10+01:00 | `data/interim/spatial_features_experiment8/checkpoints/primary/MLR/H5_S-GEO_S-VIS/fold1` | 1278s |
| primary|XGB|H2+S-GEO|fold0 | training | 2026-12-08T21:39:35+01:00 | 2026-12-08T21:50:51+01:00 | `data/interim/spatial_features_experiment8/checkpoints/primary/XGB/H2_S-GEO/fold0` | 676s |
| primary|XGB|H2+S-GEO|fold1 | training | 2026-12-08T21:50:52+01:00 | 2026-12-08T22:04:43+01:00 | `data/interim/spatial_features_experiment8/checkpoints/primary/XGB/H2_S-GEO/fold1` | 831s |
| primary|MLR|H5+S-GEO+S-VIS|fold2 | training | 2026-12-08T21:54:10+01:00 | 2026-12-08T22:17:38+01:00 | `data/interim/spatial_features_experiment8/checkpoints/primary/MLR/H5_S-GEO_S-VIS/fold2` | 1408s |
| primary|XGB|H2+S-GEO|fold2 | training | 2026-12-08T22:04:43+01:00 | 2026-12-08T22:18:57+01:00 | `data/interim/spatial_features_experiment8/checkpoints/primary/XGB/H2_S-GEO/fold2` | 854s |
| primary|MLR|H5+S-GEO+S-VIS|fold3 | training | 2026-12-08T22:17:38+01:00 | 2026-12-08T22:40:22+01:00 | `data/interim/spatial_features_experiment8/checkpoints/primary/MLR/H5_S-GEO_S-VIS/fold3` | 1363s |
| primary|XGB|H2+S-GEO|fold3 | training | 2026-12-08T22:18:57+01:00 | 2026-12-08T22:33:04+01:00 | `data/interim/spatial_features_experiment8/checkpoints/primary/XGB/H2_S-GEO/fold3` | 847s |
| primary|XGB|H2+S-GEO|fold4 | training | 2026-12-08T22:33:04+01:00 | 2026-12-08T22:47:28+01:00 | `data/interim/spatial_features_experiment8/checkpoints/primary/XGB/H2_S-GEO/fold4` | 864s |
| primary|MLR|H5+S-GEO+S-VIS|fold4 | training | 2026-12-08T22:40:22+01:00 | 2026-12-08T23:00:42+01:00 | `data/interim/spatial_features_experiment8/checkpoints/primary/MLR/H5_S-GEO_S-VIS/fold4` | 1220s |
| primary|XGB|H1+S-ACTOR|fold0 | training | 2026-12-08T22:47:28+01:00 | 2026-12-08T22:50:43+01:00 | `data/interim/spatial_features_experiment8/checkpoints/primary/XGB/H1_S-ACTOR/fold0` | 195s |
| primary|XGB|H1+S-ACTOR|fold1 | training | 2026-12-08T22:50:44+01:00 | 2026-12-08T22:53:02+01:00 | `data/interim/spatial_features_experiment8/checkpoints/primary/XGB/H1_S-ACTOR/fold1` | 138s |
| primary|XGB|H1+S-ACTOR|fold2 | training | 2026-12-08T22:53:02+01:00 | 2026-12-08T22:55:50+01:00 | `data/interim/spatial_features_experiment8/checkpoints/primary/XGB/H1_S-ACTOR/fold2` | 168s |
| primary|XGB|H1+S-ACTOR|fold3 | training | 2026-12-08T22:55:50+01:00 | 2026-12-08T22:57:59+01:00 | `data/interim/spatial_features_experiment8/checkpoints/primary/XGB/H1_S-ACTOR/fold3` | 130s |
| primary|XGB|H1+S-ACTOR|fold4 | training | 2026-12-08T22:57:59+01:00 | 2026-12-08T23:00:14+01:00 | `data/interim/spatial_features_experiment8/checkpoints/primary/XGB/H1_S-ACTOR/fold4` | 135s |
| primary|XGB|H1+S-LOCAL|fold0 | training | 2026-12-08T23:00:14+01:00 | 2026-12-08T23:03:47+01:00 | `data/interim/spatial_features_experiment8/checkpoints/primary/XGB/H1_S-LOCAL/fold0` | 212s |
| primary|MLR|H5+S-VIS|fold0 | training | 2026-12-08T23:00:43+01:00 | 2026-12-08T23:10:06+01:00 | `data/interim/spatial_features_experiment8/checkpoints/primary/MLR/H5_S-VIS/fold0` | 563s |
| primary|MLR|H5+S-GEO|fold1 | training | 2026-12-08T23:02:38+01:00 | 2026-12-08T23:55:32+01:00 | `data/interim/spatial_features_experiment8/checkpoints/primary/MLR/H5_S-GEO/fold1` | 3174s |
| primary|XGB|H1+S-LOCAL|fold1 | training | 2026-12-08T23:03:47+01:00 | 2026-12-08T23:06:58+01:00 | `data/interim/spatial_features_experiment8/checkpoints/primary/XGB/H1_S-LOCAL/fold1` | 191s |
| primary|XGB|H1+S-LOCAL|fold2 | training | 2026-12-08T23:06:58+01:00 | 2026-12-08T23:09:58+01:00 | `data/interim/spatial_features_experiment8/checkpoints/primary/XGB/H1_S-LOCAL/fold2` | 180s |
| primary|XGB|H1+S-LOCAL|fold3 | training | 2026-12-08T23:09:58+01:00 | 2026-12-08T23:13:04+01:00 | `data/interim/spatial_features_experiment8/checkpoints/primary/XGB/H1_S-LOCAL/fold3` | 186s |
| primary|MLR|H5+S-VIS|fold1 | training | 2026-12-08T23:10:06+01:00 | 2026-12-08T23:18:28+01:00 | `data/interim/spatial_features_experiment8/checkpoints/primary/MLR/H5_S-VIS/fold1` | 502s |
| primary|XGB|H1+S-LOCAL|fold4 | training | 2026-12-08T23:13:04+01:00 | 2026-12-08T23:16:37+01:00 | `data/interim/spatial_features_experiment8/checkpoints/primary/XGB/H1_S-LOCAL/fold4` | 213s |
| primary|XGB|H1+S-DIRECTIONAL|fold0 | training | 2026-12-08T23:16:37+01:00 | 2026-12-08T23:21:02+01:00 | `data/interim/spatial_features_experiment8/checkpoints/primary/XGB/H1_S-DIRECTIONAL/fold0` | 265s |
| primary|MLR|H5+S-VIS|fold2 | training | 2026-12-08T23:18:28+01:00 | 2026-12-08T23:28:31+01:00 | `data/interim/spatial_features_experiment8/checkpoints/primary/MLR/H5_S-VIS/fold2` | 602s |
| primary|XGB|H1+S-DIRECTIONAL|fold1 | training | 2026-12-08T23:21:02+01:00 | 2026-12-08T23:25:11+01:00 | `data/interim/spatial_features_experiment8/checkpoints/primary/XGB/H1_S-DIRECTIONAL/fold1` | 250s |
| primary|XGB|H1+S-DIRECTIONAL|fold2 | training | 2026-12-08T23:25:11+01:00 | 2026-12-08T23:29:40+01:00 | `data/interim/spatial_features_experiment8/checkpoints/primary/XGB/H1_S-DIRECTIONAL/fold2` | 268s |
| primary|MLR|H5+S-VIS|fold3 | training | 2026-12-08T23:28:31+01:00 | 2026-12-08T23:38:36+01:00 | `data/interim/spatial_features_experiment8/checkpoints/primary/MLR/H5_S-VIS/fold3` | 606s |
| primary|XGB|H1+S-DIRECTIONAL|fold3 | training | 2026-12-08T23:29:40+01:00 | 2026-12-08T23:33:48+01:00 | `data/interim/spatial_features_experiment8/checkpoints/primary/XGB/H1_S-DIRECTIONAL/fold3` | 248s |
| primary|XGB|H1+S-DIRECTIONAL|fold4 | training | 2026-12-08T23:33:48+01:00 | 2026-12-08T23:37:56+01:00 | `data/interim/spatial_features_experiment8/checkpoints/primary/XGB/H1_S-DIRECTIONAL/fold4` | 248s |
| primary|XGB|H1+S-SHAPE|fold0 | training | 2026-12-08T23:37:56+01:00 | 2026-12-08T23:42:57+01:00 | `data/interim/spatial_features_experiment8/checkpoints/primary/XGB/H1_S-SHAPE/fold0` | 300s |
| primary|MLR|H5+S-VIS|fold4 | training | 2026-12-08T23:38:36+01:00 | 2026-12-08T23:47:01+01:00 | `data/interim/spatial_features_experiment8/checkpoints/primary/MLR/H5_S-VIS/fold4` | 504s |
| primary|XGB|H1+S-SHAPE|fold1 | training | 2026-12-08T23:42:57+01:00 | 2026-12-08T23:47:45+01:00 | `data/interim/spatial_features_experiment8/checkpoints/primary/XGB/H1_S-SHAPE/fold1` | 288s |
| primary|MLR|S-GEO|fold0 | training | 2026-12-08T23:47:02+01:00 | 2026-12-08T23:52:59+01:00 | `data/interim/spatial_features_experiment8/checkpoints/primary/MLR/S-GEO/fold0` | 357s |
| primary|XGB|H1+S-SHAPE|fold2 | training | 2026-12-08T23:47:45+01:00 | 2026-12-08T23:53:02+01:00 | `data/interim/spatial_features_experiment8/checkpoints/primary/XGB/H1_S-SHAPE/fold2` | 316s |
| primary|MLR|S-GEO|fold1 | training | 2026-12-08T23:52:59+01:00 | 2026-12-08T23:58:09+01:00 | `data/interim/spatial_features_experiment8/checkpoints/primary/MLR/S-GEO/fold1` | 310s |
| primary|XGB|H1+S-SHAPE|fold3 | training | 2026-12-08T23:53:02+01:00 | 2026-12-08T23:57:35+01:00 | `data/interim/spatial_features_experiment8/checkpoints/primary/XGB/H1_S-SHAPE/fold3` | 273s |
| primary|MLR|H5+S-GEO|fold2 | training | 2026-12-08T23:55:32+01:00 | 2026-12-09T00:39:25+01:00 | `data/interim/spatial_features_experiment8/checkpoints/primary/MLR/H5_S-GEO/fold2` | 2632s |
| primary|XGB|H1+S-SHAPE|fold4 | training | 2026-12-08T23:57:35+01:00 | 2026-12-09T00:01:58+01:00 | `data/interim/spatial_features_experiment8/checkpoints/primary/XGB/H1_S-SHAPE/fold4` | 263s |
| primary|MLR|S-GEO|fold2 | training | 2026-12-08T23:58:09+01:00 | 2026-12-09T00:03:22+01:00 | `data/interim/spatial_features_experiment8/checkpoints/primary/MLR/S-GEO/fold2` | 313s |
| primary|XGB|H1+S-VIS|fold0 | training | 2026-12-09T00:01:58+01:00 | 2026-12-09T00:05:40+01:00 | `data/interim/spatial_features_experiment8/checkpoints/primary/XGB/H1_S-VIS/fold0` | 221s |
| primary|MLR|S-GEO|fold3 | training | 2026-12-09T00:03:22+01:00 | 2026-12-09T00:07:59+01:00 | `data/interim/spatial_features_experiment8/checkpoints/primary/MLR/S-GEO/fold3` | 277s |
| primary|XGB|H1+S-VIS|fold1 | training | 2026-12-09T00:05:40+01:00 | 2026-12-09T00:09:37+01:00 | `data/interim/spatial_features_experiment8/checkpoints/primary/XGB/H1_S-VIS/fold1` | 237s |
| primary|MLR|S-GEO|fold4 | training | 2026-12-09T00:07:59+01:00 | 2026-12-09T00:12:38+01:00 | `data/interim/spatial_features_experiment8/checkpoints/primary/MLR/S-GEO/fold4` | 279s |
| primary|XGB|H1+S-VIS|fold2 | training | 2026-12-09T00:09:37+01:00 | 2026-12-09T00:13:36+01:00 | `data/interim/spatial_features_experiment8/checkpoints/primary/XGB/H1_S-VIS/fold2` | 238s |
| primary|MLR|H1+S-VIS|fold0 | training | 2026-12-09T00:12:38+01:00 | 2026-12-09T00:15:26+01:00 | `data/interim/spatial_features_experiment8/checkpoints/primary/MLR/H1_S-VIS/fold0` | 168s |
| primary|XGB|H1+S-VIS|fold3 | training | 2026-12-09T00:13:36+01:00 | 2026-12-09T00:17:14+01:00 | `data/interim/spatial_features_experiment8/checkpoints/primary/XGB/H1_S-VIS/fold3` | 218s |
| primary|MLR|H1+S-VIS|fold1 | training | 2026-12-09T00:15:26+01:00 | 2026-12-09T00:18:16+01:00 | `data/interim/spatial_features_experiment8/checkpoints/primary/MLR/H1_S-VIS/fold1` | 170s |
| primary|XGB|H1+S-VIS|fold4 | training | 2026-12-09T00:17:14+01:00 | 2026-12-09T00:21:16+01:00 | `data/interim/spatial_features_experiment8/checkpoints/primary/XGB/H1_S-VIS/fold4` | 241s |
| primary|MLR|H1+S-VIS|fold2 | training | 2026-12-09T00:18:16+01:00 | 2026-12-09T00:20:39+01:00 | `data/interim/spatial_features_experiment8/checkpoints/primary/MLR/H1_S-VIS/fold2` | 143s |
| primary|MLR|H1+S-VIS|fold3 | training | 2026-12-09T00:20:39+01:00 | 2026-12-09T00:23:25+01:00 | `data/interim/spatial_features_experiment8/checkpoints/primary/MLR/H1_S-VIS/fold3` | 165s |
| primary|XGB|S-GEO|fold0 | training | 2026-12-09T00:21:16+01:00 | 2026-12-09T00:28:02+01:00 | `data/interim/spatial_features_experiment8/checkpoints/primary/XGB/S-GEO/fold0` | 406s |
| primary|MLR|H1+S-VIS|fold4 | training | 2026-12-09T00:23:25+01:00 | 2026-12-09T00:26:05+01:00 | `data/interim/spatial_features_experiment8/checkpoints/primary/MLR/H1_S-VIS/fold4` | 160s |
| primary|MLR|H1+S-SHAPE|fold0 | training | 2026-12-09T00:26:05+01:00 | 2026-12-09T00:29:19+01:00 | `data/interim/spatial_features_experiment8/checkpoints/primary/MLR/H1_S-SHAPE/fold0` | 194s |
| primary|XGB|S-GEO|fold1 | training | 2026-12-09T00:28:02+01:00 | 2026-12-09T00:34:49+01:00 | `data/interim/spatial_features_experiment8/checkpoints/primary/XGB/S-GEO/fold1` | 406s |
| primary|MLR|H1+S-SHAPE|fold1 | training | 2026-12-09T00:29:19+01:00 | 2026-12-09T00:32:30+01:00 | `data/interim/spatial_features_experiment8/checkpoints/primary/MLR/H1_S-SHAPE/fold1` | 191s |
| primary|MLR|H1+S-SHAPE|fold2 | training | 2026-12-09T00:32:30+01:00 | 2026-12-09T00:35:38+01:00 | `data/interim/spatial_features_experiment8/checkpoints/primary/MLR/H1_S-SHAPE/fold2` | 188s |
| primary|XGB|S-GEO|fold2 | training | 2026-12-09T00:34:49+01:00 | 2026-12-09T00:41:24+01:00 | `data/interim/spatial_features_experiment8/checkpoints/primary/XGB/S-GEO/fold2` | 395s |
| primary|MLR|H1+S-SHAPE|fold3 | training | 2026-12-09T00:35:38+01:00 | 2026-12-09T00:38:54+01:00 | `data/interim/spatial_features_experiment8/checkpoints/primary/MLR/H1_S-SHAPE/fold3` | 195s |
| primary|MLR|H1+S-SHAPE|fold4 | training | 2026-12-09T00:38:54+01:00 | 2026-12-09T00:41:54+01:00 | `data/interim/spatial_features_experiment8/checkpoints/primary/MLR/H1_S-SHAPE/fold4` | 180s |
| primary|MLR|H5+S-GEO|fold3 | training | 2026-12-09T00:39:25+01:00 | 2026-12-09T01:28:07+01:00 | `data/interim/spatial_features_experiment8/checkpoints/primary/MLR/H5_S-GEO/fold3` | 2922s |
| primary|XGB|S-GEO|fold3 | training | 2026-12-09T00:41:24+01:00 | 2026-12-09T00:47:29+01:00 | `data/interim/spatial_features_experiment8/checkpoints/primary/XGB/S-GEO/fold3` | 365s |
| primary|MLR|H1+S-DIRECTIONAL|fold0 | training | 2026-12-09T00:41:54+01:00 | 2026-12-09T00:43:49+01:00 | `data/interim/spatial_features_experiment8/checkpoints/primary/MLR/H1_S-DIRECTIONAL/fold0` | 115s |
| primary|MLR|H1+S-DIRECTIONAL|fold1 | training | 2026-12-09T00:43:49+01:00 | 2026-12-09T00:46:45+01:00 | `data/interim/spatial_features_experiment8/checkpoints/primary/MLR/H1_S-DIRECTIONAL/fold1` | 175s |
| primary|MLR|H1+S-DIRECTIONAL|fold2 | training | 2026-12-09T00:46:45+01:00 | 2026-12-09T00:48:42+01:00 | `data/interim/spatial_features_experiment8/checkpoints/primary/MLR/H1_S-DIRECTIONAL/fold2` | 118s |
| primary|XGB|S-GEO|fold4 | training | 2026-12-09T00:47:29+01:00 | 2026-12-09T00:54:16+01:00 | `data/interim/spatial_features_experiment8/checkpoints/primary/XGB/S-GEO/fold4` | 407s |
| primary|MLR|H1+S-DIRECTIONAL|fold3 | training | 2026-12-09T00:48:42+01:00 | 2026-12-09T00:50:42+01:00 | `data/interim/spatial_features_experiment8/checkpoints/primary/MLR/H1_S-DIRECTIONAL/fold3` | 119s |
| primary|MLR|H1+S-DIRECTIONAL|fold4 | training | 2026-12-09T00:50:42+01:00 | 2026-12-09T00:52:38+01:00 | `data/interim/spatial_features_experiment8/checkpoints/primary/MLR/H1_S-DIRECTIONAL/fold4` | 117s |
| primary|MLR|H1+S-LOCAL|fold0 | training | 2026-12-09T00:52:39+01:00 | 2026-12-09T00:56:00+01:00 | `data/interim/spatial_features_experiment8/checkpoints/primary/MLR/H1_S-LOCAL/fold0` | 201s |
| primary|XGB|H5+S-VIS|fold0 | training | 2026-12-09T00:54:16+01:00 | 2026-12-09T01:04:43+01:00 | `data/interim/spatial_features_experiment8/checkpoints/primary/XGB/H5_S-VIS/fold0` | 626s |
| primary|MLR|H1+S-LOCAL|fold1 | training | 2026-12-09T00:56:00+01:00 | 2026-12-09T01:01:34+01:00 | `data/interim/spatial_features_experiment8/checkpoints/primary/MLR/H1_S-LOCAL/fold1` | 334s |
| primary|MLR|H1+S-LOCAL|fold2 | training | 2026-12-09T01:01:34+01:00 | 2026-12-09T01:05:55+01:00 | `data/interim/spatial_features_experiment8/checkpoints/primary/MLR/H1_S-LOCAL/fold2` | 260s |
| primary|XGB|H5+S-VIS|fold1 | training | 2026-12-09T01:04:43+01:00 | 2026-12-09T01:15:18+01:00 | `data/interim/spatial_features_experiment8/checkpoints/primary/XGB/H5_S-VIS/fold1` | 636s |
| primary|MLR|H1+S-LOCAL|fold3 | training | 2026-12-09T01:05:55+01:00 | 2026-12-09T01:08:57+01:00 | `data/interim/spatial_features_experiment8/checkpoints/primary/MLR/H1_S-LOCAL/fold3` | 182s |
| primary|MLR|H1+S-LOCAL|fold4 | training | 2026-12-09T01:08:57+01:00 | 2026-12-09T01:11:57+01:00 | `data/interim/spatial_features_experiment8/checkpoints/primary/MLR/H1_S-LOCAL/fold4` | 180s |
| primary|MLR|H1+S-ACTOR|fold0 | training | 2026-12-09T01:11:57+01:00 | 2026-12-09T01:15:17+01:00 | `data/interim/spatial_features_experiment8/checkpoints/primary/MLR/H1_S-ACTOR/fold0` | 200s |
| primary|MLR|H1+S-ACTOR|fold1 | training | 2026-12-09T01:15:17+01:00 | 2026-12-09T01:18:16+01:00 | `data/interim/spatial_features_experiment8/checkpoints/primary/MLR/H1_S-ACTOR/fold1` | 179s |
| primary|XGB|H5+S-VIS|fold2 | training | 2026-12-09T01:15:18+01:00 | 2026-12-09T01:25:29+01:00 | `data/interim/spatial_features_experiment8/checkpoints/primary/XGB/H5_S-VIS/fold2` | 610s |
| primary|MLR|H1+S-ACTOR|fold2 | training | 2026-12-09T01:18:16+01:00 | 2026-12-09T01:21:18+01:00 | `data/interim/spatial_features_experiment8/checkpoints/primary/MLR/H1_S-ACTOR/fold2` | 181s |
| primary|MLR|H1+S-ACTOR|fold3 | training | 2026-12-09T01:21:18+01:00 | 2026-12-09T01:24:12+01:00 | `data/interim/spatial_features_experiment8/checkpoints/primary/MLR/H1_S-ACTOR/fold3` | 174s |
| primary|MLR|H1+S-ACTOR|fold4 | training | 2026-12-09T01:24:12+01:00 | 2026-12-09T01:27:34+01:00 | `data/interim/spatial_features_experiment8/checkpoints/primary/MLR/H1_S-ACTOR/fold4` | 203s |
| primary|XGB|H5+S-VIS|fold3 | training | 2026-12-09T01:25:29+01:00 | 2026-12-09T01:35:09+01:00 | `data/interim/spatial_features_experiment8/checkpoints/primary/XGB/H5_S-VIS/fold3` | 580s |
| primary|MLR|H2+S-GEO|fold0 | training | 2026-12-09T01:27:35+01:00 | 2026-12-09T01:37:33+01:00 | `data/interim/spatial_features_experiment8/checkpoints/primary/MLR/H2_S-GEO/fold0` | 598s |
| primary|MLR|H5+S-GEO|fold4 | training | 2026-12-09T01:28:07+01:00 | 2026-12-09T02:41:08+01:00 | `data/interim/spatial_features_experiment8/checkpoints/primary/MLR/H5_S-GEO/fold4` | 4381s |
| primary|XGB|H5+S-VIS|fold4 | training | 2026-12-09T01:35:09+01:00 | 2026-12-09T01:45:33+01:00 | `data/interim/spatial_features_experiment8/checkpoints/primary/XGB/H5_S-VIS/fold4` | 624s |
| primary|MLR|H2+S-GEO|fold1 | training | 2026-12-09T01:37:33+01:00 | 2026-12-09T01:48:00+01:00 | `data/interim/spatial_features_experiment8/checkpoints/primary/MLR/H2_S-GEO/fold1` | 627s |
| primary|XGB|H5+S-GEO+S-VIS|fold0 | training | 2026-12-09T01:45:34+01:00 | 2026-12-09T01:59:44+01:00 | `data/interim/spatial_features_experiment8/checkpoints/primary/XGB/H5_S-GEO_S-VIS/fold0` | 850s |
| primary|MLR|H2+S-GEO|fold2 | training | 2026-12-09T01:48:00+01:00 | 2026-12-09T01:58:05+01:00 | `data/interim/spatial_features_experiment8/checkpoints/primary/MLR/H2_S-GEO/fold2` | 605s |
| primary|MLR|H2+S-GEO|fold3 | training | 2026-12-09T01:58:05+01:00 | 2026-12-09T02:08:13+01:00 | `data/interim/spatial_features_experiment8/checkpoints/primary/MLR/H2_S-GEO/fold3` | 607s |
| primary|XGB|H5+S-GEO+S-VIS|fold1 | training | 2026-12-09T01:59:44+01:00 | 2026-12-09T02:13:50+01:00 | `data/interim/spatial_features_experiment8/checkpoints/primary/XGB/H5_S-GEO_S-VIS/fold1` | 846s |
| primary|MLR|H2+S-GEO|fold4 | training | 2026-12-09T02:08:13+01:00 | 2026-12-09T02:16:24+01:00 | `data/interim/spatial_features_experiment8/checkpoints/primary/MLR/H2_S-GEO/fold4` | 491s |
| primary|XGB|H5+S-GEO+S-VIS|fold2 | training | 2026-12-09T02:13:50+01:00 | 2026-12-09T02:27:15+01:00 | `data/interim/spatial_features_experiment8/checkpoints/primary/XGB/H5_S-GEO_S-VIS/fold2` | 805s |
| primary|MLR|H2|fold0 | training | 2026-12-09T02:16:39+01:00 | 2026-12-09T02:18:21+01:00 | `data/interim/spatial_features_experiment8/checkpoints/primary/MLR/H2/fold0` | 102s |
| primary|MLR|H2|fold1 | training | 2026-12-09T02:18:21+01:00 | 2026-12-09T02:20:22+01:00 | `data/interim/spatial_features_experiment8/checkpoints/primary/MLR/H2/fold1` | 121s |
| primary|MLR|H2|fold2 | training | 2026-12-09T02:20:22+01:00 | 2026-12-09T02:22:27+01:00 | `data/interim/spatial_features_experiment8/checkpoints/primary/MLR/H2/fold2` | 125s |
| primary|MLR|H2|fold3 | training | 2026-12-09T02:22:27+01:00 | 2026-12-09T02:24:12+01:00 | `data/interim/spatial_features_experiment8/checkpoints/primary/MLR/H2/fold3` | 104s |
| primary|MLR|H2|fold4 | training | 2026-12-09T02:24:12+01:00 | 2026-12-09T02:25:56+01:00 | `data/interim/spatial_features_experiment8/checkpoints/primary/MLR/H2/fold4` | 104s |
| tuning_sensitivity|MLR|H5|fold0 | training | 2026-12-09T02:26:36+01:00 | 2026-12-09T03:22:32+01:00 | `data/interim/spatial_features_experiment8/checkpoints/tuning_sensitivity/MLR/H5/fold0` | 3355s |
| primary|XGB|H5+S-GEO+S-VIS|fold3 | training | 2026-12-09T02:27:15+01:00 | 2026-12-09T02:40:46+01:00 | `data/interim/spatial_features_experiment8/checkpoints/primary/XGB/H5_S-GEO_S-VIS/fold3` | 810s |
| primary|XGB|H5+S-GEO+S-VIS|fold4 | training | 2026-12-09T02:40:46+01:00 | 2026-12-09T02:52:14+01:00 | `data/interim/spatial_features_experiment8/checkpoints/primary/XGB/H5_S-GEO_S-VIS/fold4` | 688s |
| tuning_sensitivity|XGB|H5|fold0 | training | 2026-12-09T02:52:57+01:00 | 2026-12-09T03:31:38+01:00 | `data/interim/spatial_features_experiment8/checkpoints/tuning_sensitivity/XGB/H5/fold0` | 2321s |
| tuning_sensitivity|MLR|H5|fold1 | training | 2026-12-09T03:22:32+01:00 | 2026-12-09T03:59:29+01:00 | `data/interim/spatial_features_experiment8/checkpoints/tuning_sensitivity/MLR/H5/fold1` | 2217s |
| tuning_sensitivity|XGB|H5|fold1 | training | 2026-12-09T03:31:38+01:00 | 2026-12-09T04:07:31+01:00 | `data/interim/spatial_features_experiment8/checkpoints/tuning_sensitivity/XGB/H5/fold1` | 2153s |
| tuning_sensitivity|MLR|H5|fold2 | training | 2026-12-09T03:59:29+01:00 | 2026-12-09T04:37:29+01:00 | `data/interim/spatial_features_experiment8/checkpoints/tuning_sensitivity/MLR/H5/fold2` | 2279s |
| tuning_sensitivity|XGB|H5|fold2 | training | 2026-12-09T04:07:31+01:00 | 2026-12-09T04:41:36+01:00 | `data/interim/spatial_features_experiment8/checkpoints/tuning_sensitivity/XGB/H5/fold2` | 2045s |
| tuning_sensitivity|MLR|H5|fold3 | training | 2026-12-09T04:37:29+01:00 | 2026-12-09T05:20:33+01:00 | `data/interim/spatial_features_experiment8/checkpoints/tuning_sensitivity/MLR/H5/fold3` | 2584s |
| tuning_sensitivity|XGB|H5|fold3 | training | 2026-12-09T04:41:36+01:00 | 2026-12-09T05:17:10+01:00 | `data/interim/spatial_features_experiment8/checkpoints/tuning_sensitivity/XGB/H5/fold3` | 2134s |
| tuning_sensitivity|XGB|H5|fold4 | training | 2026-12-09T05:17:10+01:00 | 2026-12-09T05:51:37+01:00 | `data/interim/spatial_features_experiment8/checkpoints/tuning_sensitivity/XGB/H5/fold4` | 2067s |
| tuning_sensitivity|MLR|H5|fold4 | training | 2026-12-09T05:20:33+01:00 | 2026-12-09T06:08:41+01:00 | `data/interim/spatial_features_experiment8/checkpoints/tuning_sensitivity/MLR/H5/fold4` | 2887s |
| tuning_sensitivity|XGB|H5+S-GEO|fold0 | training | 2026-12-09T05:51:38+01:00 | 2026-12-09T06:24:09+01:00 | `data/interim/spatial_features_experiment8/checkpoints/tuning_sensitivity/XGB/H5_S-GEO/fold0` | 1951s |
| tuning_sensitivity|MLR|H5+S-GEO|fold0 | training | 2026-12-09T06:08:42+01:00 | 2026-12-09T09:08:10+01:00 | `data/interim/spatial_features_experiment8/checkpoints/tuning_sensitivity/MLR/H5_S-GEO/fold0` | 10767s |
| tuning_sensitivity|XGB|H5+S-GEO|fold1 | training | 2026-12-09T06:24:09+01:00 | 2026-12-09T06:57:23+01:00 | `data/interim/spatial_features_experiment8/checkpoints/tuning_sensitivity/XGB/H5_S-GEO/fold1` | 1994s |
| tuning_sensitivity|XGB|H5+S-GEO|fold2 | training | 2026-12-09T06:57:23+01:00 | 2026-12-09T07:32:33+01:00 | `data/interim/spatial_features_experiment8/checkpoints/tuning_sensitivity/XGB/H5_S-GEO/fold2` | 2110s |
| interpretability | interpretability | 2026-12-09T07:30:26+01:00 | 2026-12-09T07:42:10+01:00 | `feature_importance_results.csv` | 2738 rows |
| tuning_sensitivity|XGB|H5+S-GEO|fold3 | training | 2026-12-09T07:32:33+01:00 | 2026-12-09T08:22:35+01:00 | `data/interim/spatial_features_experiment8/checkpoints/tuning_sensitivity/XGB/H5_S-GEO/fold3` | 3001s |
| tuning_sensitivity|XGB|H5+S-GEO|fold4 | training | 2026-12-09T08:22:35+01:00 | 2026-12-09T08:58:00+01:00 | `data/interim/spatial_features_experiment8/checkpoints/tuning_sensitivity/XGB/H5_S-GEO/fold4` | 2125s |
| exploratory|XGB|H5+S-GEO+S-VIS-minus-S-ACTOR|fold0 | training | 2026-12-09T08:58:10+01:00 | 2026-12-09T09:09:31+01:00 | `data/interim/spatial_features_experiment8/checkpoints/exploratory/XGB/H5_S-GEO_S-VIS-minus-S-ACTOR/fold0` | 681s |
| tuning_sensitivity|MLR|H5+S-GEO|fold1 | training | 2026-12-09T09:08:10+01:00 | 2026-12-09T11:52:20+01:00 | `data/interim/spatial_features_experiment8/checkpoints/tuning_sensitivity/MLR/H5_S-GEO/fold1` | 9849s |
| exploratory|XGB|H5+S-GEO+S-VIS-minus-S-ACTOR|fold1 | training | 2026-12-09T09:09:31+01:00 | 2026-12-09T09:19:46+01:00 | `data/interim/spatial_features_experiment8/checkpoints/exploratory/XGB/H5_S-GEO_S-VIS-minus-S-ACTOR/fold1` | 614s |
| exploratory|XGB|H5+S-GEO+S-VIS-minus-S-ACTOR|fold2 | training | 2026-12-09T09:19:46+01:00 | 2026-12-09T09:30:09+01:00 | `data/interim/spatial_features_experiment8/checkpoints/exploratory/XGB/H5_S-GEO_S-VIS-minus-S-ACTOR/fold2` | 624s |
| exploratory|XGB|H5+S-GEO+S-VIS-minus-S-ACTOR|fold3 | training | 2026-12-09T09:30:09+01:00 | 2026-12-09T09:40:46+01:00 | `data/interim/spatial_features_experiment8/checkpoints/exploratory/XGB/H5_S-GEO_S-VIS-minus-S-ACTOR/fold3` | 637s |
| exploratory|XGB|H5+S-GEO+S-VIS-minus-S-ACTOR|fold4 | training | 2026-12-09T09:40:46+01:00 | 2026-12-09T09:50:39+01:00 | `data/interim/spatial_features_experiment8/checkpoints/exploratory/XGB/H5_S-GEO_S-VIS-minus-S-ACTOR/fold4` | 592s |
| exploratory|XGB|H5+S-GEO+S-VIS-minus-S-LOCAL|fold0 | training | 2026-12-09T09:50:40+01:00 | 2026-12-09T10:00:21+01:00 | `data/interim/spatial_features_experiment8/checkpoints/exploratory/XGB/H5_S-GEO_S-VIS-minus-S-LOCAL/fold0` | 582s |
| exploratory|XGB|H5+S-GEO+S-VIS-minus-S-LOCAL|fold1 | training | 2026-12-09T10:00:21+01:00 | 2026-12-09T10:09:26+01:00 | `data/interim/spatial_features_experiment8/checkpoints/exploratory/XGB/H5_S-GEO_S-VIS-minus-S-LOCAL/fold1` | 544s |
| exploratory|XGB|H5+S-GEO+S-VIS-minus-S-LOCAL|fold2 | training | 2026-12-09T10:09:26+01:00 | 2026-12-09T10:18:43+01:00 | `data/interim/spatial_features_experiment8/checkpoints/exploratory/XGB/H5_S-GEO_S-VIS-minus-S-LOCAL/fold2` | 557s |
| exploratory|XGB|H5+S-GEO+S-VIS-minus-S-LOCAL|fold3 | training | 2026-12-09T10:18:43+01:00 | 2026-12-09T10:28:24+01:00 | `data/interim/spatial_features_experiment8/checkpoints/exploratory/XGB/H5_S-GEO_S-VIS-minus-S-LOCAL/fold3` | 581s |
| exploratory|XGB|H5+S-GEO+S-VIS-minus-S-LOCAL|fold4 | training | 2026-12-09T10:28:24+01:00 | 2026-12-09T10:38:17+01:00 | `data/interim/spatial_features_experiment8/checkpoints/exploratory/XGB/H5_S-GEO_S-VIS-minus-S-LOCAL/fold4` | 593s |
| exploratory|XGB|H5+S-GEO+S-VIS-minus-S-DIRECTIONAL|fold0 | training | 2026-12-09T10:38:18+01:00 | 2026-12-09T10:48:13+01:00 | `data/interim/spatial_features_experiment8/checkpoints/exploratory/XGB/H5_S-GEO_S-VIS-minus-S-DIRECTIONAL/fold0` | 594s |
| exploratory|XGB|H5+S-GEO+S-VIS-minus-S-DIRECTIONAL|fold1 | training | 2026-12-09T10:48:13+01:00 | 2026-12-09T10:59:42+01:00 | `data/interim/spatial_features_experiment8/checkpoints/exploratory/XGB/H5_S-GEO_S-VIS-minus-S-DIRECTIONAL/fold1` | 689s |
| exploratory|XGB|H5+S-GEO+S-VIS-minus-S-DIRECTIONAL|fold2 | training | 2026-12-09T10:59:42+01:00 | 2026-12-09T11:09:45+01:00 | `data/interim/spatial_features_experiment8/checkpoints/exploratory/XGB/H5_S-GEO_S-VIS-minus-S-DIRECTIONAL/fold2` | 603s |
| exploratory|XGB|H5+S-GEO+S-VIS-minus-S-DIRECTIONAL|fold3 | training | 2026-12-09T11:09:45+01:00 | 2026-12-09T11:20:56+01:00 | `data/interim/spatial_features_experiment8/checkpoints/exploratory/XGB/H5_S-GEO_S-VIS-minus-S-DIRECTIONAL/fold3` | 671s |
| exploratory|XGB|H5+S-GEO+S-VIS-minus-S-DIRECTIONAL|fold4 | training | 2026-12-09T11:20:56+01:00 | 2026-12-09T11:31:04+01:00 | `data/interim/spatial_features_experiment8/checkpoints/exploratory/XGB/H5_S-GEO_S-VIS-minus-S-DIRECTIONAL/fold4` | 607s |
| exploratory|XGB|H5+S-GEO+S-VIS-minus-S-SHAPE|fold0 | training | 2026-12-09T11:31:04+01:00 | 2026-12-09T11:40:18+01:00 | `data/interim/spatial_features_experiment8/checkpoints/exploratory/XGB/H5_S-GEO_S-VIS-minus-S-SHAPE/fold0` | 554s |
| exploratory|XGB|H5+S-GEO+S-VIS-minus-S-SHAPE|fold1 | training | 2026-12-09T11:40:18+01:00 | 2026-12-09T11:49:14+01:00 | `data/interim/spatial_features_experiment8/checkpoints/exploratory/XGB/H5_S-GEO_S-VIS-minus-S-SHAPE/fold1` | 536s |
| exploratory|XGB|H5+S-GEO+S-VIS-minus-S-SHAPE|fold2 | training | 2026-12-09T11:49:14+01:00 | 2026-12-09T11:59:04+01:00 | `data/interim/spatial_features_experiment8/checkpoints/exploratory/XGB/H5_S-GEO_S-VIS-minus-S-SHAPE/fold2` | 590s |
| tuning_sensitivity|MLR|H5+S-GEO|fold2 | training | 2026-12-09T11:52:20+01:00 | 2026-12-09T13:40:25+01:00 | `data/interim/spatial_features_experiment8/checkpoints/tuning_sensitivity/MLR/H5_S-GEO/fold2` | 6485s |
| exploratory|XGB|H5+S-GEO+S-VIS-minus-S-SHAPE|fold3 | training | 2026-12-09T11:59:04+01:00 | 2026-12-09T12:08:00+01:00 | `data/interim/spatial_features_experiment8/checkpoints/exploratory/XGB/H5_S-GEO_S-VIS-minus-S-SHAPE/fold3` | 535s |
| exploratory|XGB|H5+S-GEO+S-VIS-minus-S-SHAPE|fold4 | training | 2026-12-09T12:08:00+01:00 | 2026-12-09T12:17:59+01:00 | `data/interim/spatial_features_experiment8/checkpoints/exploratory/XGB/H5_S-GEO_S-VIS-minus-S-SHAPE/fold4` | 599s |
| exploratory|XGB|H5+S-GEO+S-VIS-minus-S-VIS|fold0 | training | 2026-12-09T12:18:00+01:00 | 2026-12-09T12:27:35+01:00 | `data/interim/spatial_features_experiment8/checkpoints/exploratory/XGB/H5_S-GEO_S-VIS-minus-S-VIS/fold0` | 575s |
| exploratory|XGB|H5+S-GEO+S-VIS-minus-S-VIS|fold1 | training | 2026-12-09T12:27:35+01:00 | 2026-12-09T12:37:12+01:00 | `data/interim/spatial_features_experiment8/checkpoints/exploratory/XGB/H5_S-GEO_S-VIS-minus-S-VIS/fold1` | 577s |
| exploratory|XGB|H5+S-GEO+S-VIS-minus-S-VIS|fold2 | training | 2026-12-09T12:37:12+01:00 | 2026-12-09T12:46:54+01:00 | `data/interim/spatial_features_experiment8/checkpoints/exploratory/XGB/H5_S-GEO_S-VIS-minus-S-VIS/fold2` | 582s |
| exploratory|XGB|H5+S-GEO+S-VIS-minus-S-VIS|fold3 | training | 2026-12-09T12:46:54+01:00 | 2026-12-09T12:56:12+01:00 | `data/interim/spatial_features_experiment8/checkpoints/exploratory/XGB/H5_S-GEO_S-VIS-minus-S-VIS/fold3` | 558s |
| exploratory|XGB|H5+S-GEO+S-VIS-minus-S-VIS|fold4 | training | 2026-12-09T12:56:12+01:00 | 2026-12-09T13:05:32+01:00 | `data/interim/spatial_features_experiment8/checkpoints/exploratory/XGB/H5_S-GEO_S-VIS-minus-S-VIS/fold4` | 561s |
| exploratory|XGB|H1+S-LOCAL-exclGK|fold0 | training | 2026-12-09T13:05:33+01:00 | 2026-12-09T13:08:43+01:00 | `data/interim/spatial_features_experiment8/checkpoints/exploratory/XGB/H1_S-LOCAL-exclGK/fold0` | 190s |
| exploratory|XGB|H1+S-LOCAL-exclGK|fold1 | training | 2026-12-09T13:08:43+01:00 | 2026-12-09T13:11:34+01:00 | `data/interim/spatial_features_experiment8/checkpoints/exploratory/XGB/H1_S-LOCAL-exclGK/fold1` | 171s |
| exploratory|XGB|H1+S-LOCAL-exclGK|fold2 | training | 2026-12-09T13:11:34+01:00 | 2026-12-09T13:14:40+01:00 | `data/interim/spatial_features_experiment8/checkpoints/exploratory/XGB/H1_S-LOCAL-exclGK/fold2` | 186s |
| exploratory|XGB|H1+S-LOCAL-exclGK|fold3 | training | 2026-12-09T13:14:40+01:00 | 2026-12-09T13:17:52+01:00 | `data/interim/spatial_features_experiment8/checkpoints/exploratory/XGB/H1_S-LOCAL-exclGK/fold3` | 192s |
| exploratory|XGB|H1+S-LOCAL-exclGK|fold4 | training | 2026-12-09T13:17:52+01:00 | 2026-12-09T13:20:55+01:00 | `data/interim/spatial_features_experiment8/checkpoints/exploratory/XGB/H1_S-LOCAL-exclGK/fold4` | 183s |
| tuning_sensitivity|MLR|H5+S-GEO|fold3 | training | 2026-12-09T13:40:25+01:00 | 2026-12-09T14:55:34+01:00 | `data/interim/spatial_features_experiment8/checkpoints/tuning_sensitivity/MLR/H5_S-GEO/fold3` | 4508s |
| tuning_sensitivity|MLR|H5+S-GEO|fold4 | training | 2026-12-09T14:55:34+01:00 | 2026-12-09T16:05:25+01:00 | `data/interim/spatial_features_experiment8/checkpoints/tuning_sensitivity/MLR/H5_S-GEO/fold4` | 4192s |
| independent_audits | audit |  | 2026-12-09T16:12:29+01:00 | `results/spatial_features_experiment8_2026-12-08/audit/independent_audit.md` | Audit 1 features 0.999979 agreement (2 arccos rows <=2.1e-8); audit 2 38 sets / 56 comparisons, max diff 8.5e-15, PASS |
| test_suite | tests |  | 2026-12-09T16:12:29+01:00 | `results/spatial_features_experiment8_2026-12-08/test_results.txt` | 784 passed full suite + demo test |
| documentation_and_report | docs |  | 2026-12-09T16:12:29+01:00 | `results/spatial_features_experiment8_2026-12-08/executive_summary.md`<br>`results/spatial_features_experiment8_2026-12-08/report/experiment8_report.pdf` | figures regenerated; executive summary MLR tuning row filled; PDF 9 pages, latexmk exit 0, no overfull/undefined |
| reproducibility_manifest | final |  | 2026-12-09T16:12:29+01:00 | `results/spatial_features_experiment8_2026-12-08/reproducibility_manifest.json` | 190 checkpoints, 27 code files |
| post_experiment_integrity | final |  | 2026-12-09T16:12:29+01:00 | `results/spatial_features_experiment8_2026-12-08/post_experiment/pre_post_comparison.json` | pre/post: historical dirs, data, raw unchanged; HEAD unchanged; nothing staged |
| experiment8 | final |  | 2026-12-09T16:12:29+01:00 |  | All arms complete; assignment finished 2026-12-09. Not committed. |

## Event log (latest 60)

- 2026-12-09T10:28:24+01:00 - exploratory|XGB|H5+S-GEO+S-VIS-minus-S-LOCAL|fold3: completed 581s
- 2026-12-09T10:28:24+01:00 - exploratory|XGB|H5+S-GEO+S-VIS-minus-S-LOCAL|fold4: running started pid 70815
- 2026-12-09T10:38:17+01:00 - exploratory|XGB|H5+S-GEO+S-VIS-minus-S-LOCAL|fold4: completed 593s
- 2026-12-09T10:38:18+01:00 - exploratory|XGB|H5+S-GEO+S-VIS-minus-S-DIRECTIONAL|fold0: running started pid 70815
- 2026-12-09T10:48:13+01:00 - exploratory|XGB|H5+S-GEO+S-VIS-minus-S-DIRECTIONAL|fold0: completed 594s
- 2026-12-09T10:48:13+01:00 - exploratory|XGB|H5+S-GEO+S-VIS-minus-S-DIRECTIONAL|fold1: running started pid 70815
- 2026-12-09T10:59:42+01:00 - exploratory|XGB|H5+S-GEO+S-VIS-minus-S-DIRECTIONAL|fold1: completed 689s
- 2026-12-09T10:59:42+01:00 - exploratory|XGB|H5+S-GEO+S-VIS-minus-S-DIRECTIONAL|fold2: running started pid 70815
- 2026-12-09T11:09:45+01:00 - exploratory|XGB|H5+S-GEO+S-VIS-minus-S-DIRECTIONAL|fold2: completed 603s
- 2026-12-09T11:09:45+01:00 - exploratory|XGB|H5+S-GEO+S-VIS-minus-S-DIRECTIONAL|fold3: running started pid 70815
- 2026-12-09T11:20:56+01:00 - exploratory|XGB|H5+S-GEO+S-VIS-minus-S-DIRECTIONAL|fold3: completed 671s
- 2026-12-09T11:20:56+01:00 - exploratory|XGB|H5+S-GEO+S-VIS-minus-S-DIRECTIONAL|fold4: running started pid 70815
- 2026-12-09T11:31:04+01:00 - exploratory|XGB|H5+S-GEO+S-VIS-minus-S-DIRECTIONAL|fold4: completed 607s
- 2026-12-09T11:31:04+01:00 - exploratory|XGB|H5+S-GEO+S-VIS-minus-S-SHAPE|fold0: running started pid 70815
- 2026-12-09T11:40:18+01:00 - exploratory|XGB|H5+S-GEO+S-VIS-minus-S-SHAPE|fold0: completed 554s
- 2026-12-09T11:40:18+01:00 - exploratory|XGB|H5+S-GEO+S-VIS-minus-S-SHAPE|fold1: running started pid 70815
- 2026-12-09T11:49:14+01:00 - exploratory|XGB|H5+S-GEO+S-VIS-minus-S-SHAPE|fold1: completed 536s
- 2026-12-09T11:49:14+01:00 - exploratory|XGB|H5+S-GEO+S-VIS-minus-S-SHAPE|fold2: running started pid 70815
- 2026-12-09T11:52:20+01:00 - tuning_sensitivity|MLR|H5+S-GEO|fold1: completed 9849s
- 2026-12-09T11:52:20+01:00 - tuning_sensitivity|MLR|H5+S-GEO|fold2: running started pid 71976
- 2026-12-09T11:59:04+01:00 - exploratory|XGB|H5+S-GEO+S-VIS-minus-S-SHAPE|fold2: completed 590s
- 2026-12-09T11:59:04+01:00 - exploratory|XGB|H5+S-GEO+S-VIS-minus-S-SHAPE|fold3: running started pid 70815
- 2026-12-09T12:08:00+01:00 - exploratory|XGB|H5+S-GEO+S-VIS-minus-S-SHAPE|fold3: completed 535s
- 2026-12-09T12:08:00+01:00 - exploratory|XGB|H5+S-GEO+S-VIS-minus-S-SHAPE|fold4: running started pid 70815
- 2026-12-09T12:17:59+01:00 - exploratory|XGB|H5+S-GEO+S-VIS-minus-S-SHAPE|fold4: completed 599s
- 2026-12-09T12:18:00+01:00 - exploratory|XGB|H5+S-GEO+S-VIS-minus-S-VIS|fold0: running started pid 70815
- 2026-12-09T12:27:35+01:00 - exploratory|XGB|H5+S-GEO+S-VIS-minus-S-VIS|fold0: completed 575s
- 2026-12-09T12:27:35+01:00 - exploratory|XGB|H5+S-GEO+S-VIS-minus-S-VIS|fold1: running started pid 70815
- 2026-12-09T12:37:12+01:00 - exploratory|XGB|H5+S-GEO+S-VIS-minus-S-VIS|fold1: completed 577s
- 2026-12-09T12:37:12+01:00 - exploratory|XGB|H5+S-GEO+S-VIS-minus-S-VIS|fold2: running started pid 70815
- 2026-12-09T12:46:54+01:00 - exploratory|XGB|H5+S-GEO+S-VIS-minus-S-VIS|fold2: completed 582s
- 2026-12-09T12:46:54+01:00 - exploratory|XGB|H5+S-GEO+S-VIS-minus-S-VIS|fold3: running started pid 70815
- 2026-12-09T12:56:12+01:00 - exploratory|XGB|H5+S-GEO+S-VIS-minus-S-VIS|fold3: completed 558s
- 2026-12-09T12:56:12+01:00 - exploratory|XGB|H5+S-GEO+S-VIS-minus-S-VIS|fold4: running started pid 70815
- 2026-12-09T13:05:32+01:00 - exploratory|XGB|H5+S-GEO+S-VIS-minus-S-VIS|fold4: completed 561s
- 2026-12-09T13:05:33+01:00 - exploratory|XGB|H1+S-LOCAL-exclGK|fold0: running started pid 70815
- 2026-12-09T13:08:43+01:00 - exploratory|XGB|H1+S-LOCAL-exclGK|fold0: completed 190s
- 2026-12-09T13:08:43+01:00 - exploratory|XGB|H1+S-LOCAL-exclGK|fold1: running started pid 70815
- 2026-12-09T13:11:34+01:00 - exploratory|XGB|H1+S-LOCAL-exclGK|fold1: completed 171s
- 2026-12-09T13:11:34+01:00 - exploratory|XGB|H1+S-LOCAL-exclGK|fold2: running started pid 70815
- 2026-12-09T13:14:40+01:00 - exploratory|XGB|H1+S-LOCAL-exclGK|fold2: completed 186s
- 2026-12-09T13:14:40+01:00 - exploratory|XGB|H1+S-LOCAL-exclGK|fold3: running started pid 70815
- 2026-12-09T13:17:52+01:00 - exploratory|XGB|H1+S-LOCAL-exclGK|fold3: completed 192s
- 2026-12-09T13:17:52+01:00 - exploratory|XGB|H1+S-LOCAL-exclGK|fold4: running started pid 70815
- 2026-12-09T13:20:55+01:00 - exploratory|XGB|H1+S-LOCAL-exclGK|fold4: completed 183s
- 2026-12-09T13:21:20+01:00 - evaluation: running assembling verified checkpoints
- 2026-12-09T13:26:14+01:00 - evaluation: running 45 prediction sets evaluated; 1 missing
- 2026-12-09T13:40:25+01:00 - tuning_sensitivity|MLR|H5+S-GEO|fold2: completed 6485s
- 2026-12-09T13:40:25+01:00 - tuning_sensitivity|MLR|H5+S-GEO|fold3: running started pid 71976
- 2026-12-09T14:55:34+01:00 - tuning_sensitivity|MLR|H5+S-GEO|fold3: completed 4508s
- 2026-12-09T14:55:34+01:00 - tuning_sensitivity|MLR|H5+S-GEO|fold4: running started pid 71976
- 2026-12-09T16:05:25+01:00 - tuning_sensitivity|MLR|H5+S-GEO|fold4: completed 4192s
- 2026-12-09T16:06:12+01:00 - evaluation: running assembling verified checkpoints
- 2026-12-09T16:09:56+01:00 - evaluation: completed 46 prediction sets evaluated; 0 missing
- 2026-12-09T16:12:29+01:00 - independent_audits: completed Audit 1 features 0.999979 agreement (2 arccos rows <=2.1e-8); audit 2 38 sets / 56 comparisons, max diff 8.5e-15, PASS
- 2026-12-09T16:12:29+01:00 - test_suite: completed 784 passed full suite + demo test
- 2026-12-09T16:12:29+01:00 - documentation_and_report: completed figures regenerated; executive summary MLR tuning row filled; PDF 9 pages, latexmk exit 0, no overfull/undefined
- 2026-12-09T16:12:29+01:00 - reproducibility_manifest: completed 190 checkpoints, 27 code files
- 2026-12-09T16:12:29+01:00 - post_experiment_integrity: completed pre/post: historical dirs, data, raw unchanged; HEAD unchanged; nothing staged
- 2026-12-09T16:12:29+01:00 - experiment8: completed All arms complete; assignment finished 2026-12-09. Not committed.
