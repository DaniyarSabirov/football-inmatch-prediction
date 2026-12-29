# Revised unified comparison tables (experiment 11)

All values recomputed from the saved out-of-fold predictions on the identical canonical population (690,147 rows, 304 matches, 5 match-grouped folds). Strict NLL in nats per row; `inf` = at least one exact zero probability on a true class (count in column `zeros`). **No bold is used.** `best in row` names the row-wise best configuration; the `best in column` footer names the column-wise best family. Values that agree to 4 decimals are reported as ties. Families in square brackets use a DISCRETISED representation (S-DISC / T-DISC), not S-GEO / T_w, and are not the same model on the same features. Protocol notes: MLR = experiment 8 L-BFGS, C = 10 fixed (the unified benchmark's nested-C MLR differs by <= 2e-5 nats on H1-H5); XGB = theta_A fixed, rounds by inner CV; MLP / LSTM-fusion = experiment 9 fixed candidate; LSTM-fusion is architecturally different from the experiment-6C LSTM. Missing cells: see the coverage matrix.

## Table A - History-based prediction

**strict NLL (lower is better)**

| family | H1 | H2 | H5 | best in row |
|---|---|---|---|---|
| MARKOV | 1.1585 | 1.0678 | 1.0669 | H5 |
| HMM | 1.2014 | 1.1464 | 1.1445 | H5 |
| NB | 1.1585 | 1.1902 | 1.2810 | H1 |
| HNB-hist | 1.1585 | 1.1902 | 1.2810 | H1 |
| HNB-hist-T | 1.1585 | 1.1808 | 1.2458 | H1 |
| HNB-gauss | 1.1585 | 1.1902 | 1.2810 | H1 |
| HNB-gauss-T | 1.1585 | 1.1808 | 1.2458 | H1 |
| MLR | 1.1585 | 1.1127 | 1.1030 | H5 |
| RF-orig | inf (zeros 17) | inf (zeros 3) | 1.0682 | H5 |
| RF-mix | 1.1586 | 1.0845 | 1.0682 | H5 |
| XGB | 1.1586 | 1.0677 | 1.0523 | H5 |
| MLP | 1.1594 | 1.0689 | 1.0522 | H5 |
| LSTM | 1.1597 | 1.0688 | 1.0514 | H5 |
| MARKOV-HD [interp. Dirichlet] | 1.1585 | 1.0681 | 1.0541 | H5 |
| *best in column* | MARKOV, NB, HNB-hist, HNB-hist-T, HNB-gauss, HNB-gauss-T, MLR, MARKOV-HD [interp. Dirichlet] (tie) | XGB | LSTM | |

**macro-F1 (argmax decisions)**

| family | H1 | H2 | H5 | best in row |
|---|---|---|---|---|
| MARKOV | 0.1004 | 0.1204 | 0.1356 | H5 |
| HMM | 0.1004 | 0.1025 | 0.1025 | H2, H5 (tie) |
| NB | 0.1004 | 0.1270 | 0.1535 | H5 |
| HNB-hist | 0.1004 | 0.1270 | 0.1535 | H5 |
| HNB-hist-T | 0.1004 | 0.1270 | 0.1535 | H5 |
| HNB-gauss | 0.1004 | 0.1270 | 0.1535 | H5 |
| HNB-gauss-T | 0.1004 | 0.1270 | 0.1535 | H5 |
| MLR | 0.1004 | 0.1201 | 0.1220 | H5 |
| RF-orig | 0.1004 | 0.1088 | 0.1096 | H5 |
| RF-mix | 0.1004 | 0.1088 | 0.1096 | H5 |
| XGB | 0.1004 | 0.1208 | 0.1330 | H5 |
| MLP | 0.1004 | 0.1207 | 0.1293 | H5 |
| LSTM | 0.1004 | 0.1172 | 0.1281 | H5 |
| MARKOV-HD [interp. Dirichlet] | 0.1004 | 0.1178 | 0.1277 | H5 |
| *best in column* | MARKOV, HMM, NB, HNB-hist, HNB-hist-T, HNB-gauss, HNB-gauss-T, MLR, RF-orig, RF-mix, XGB, MLP, LSTM, MARKOV-HD [interp. Dirichlet] (tie) | NB, HNB-hist, HNB-hist-T, HNB-gauss, HNB-gauss-T (tie) | NB, HNB-hist, HNB-hist-T, HNB-gauss, HNB-gauss-T (tie) | |

**balanced accuracy (argmax)**

| family | H1 | H2 | H5 | best in row |
|---|---|---|---|---|
| MARKOV | 0.1188 | 0.1318 | 0.1412 | H5 |
| HMM | 0.1188 | 0.1220 | 0.1219 | H2 |
| NB | 0.1188 | 0.1335 | 0.1524 | H5 |
| HNB-hist | 0.1188 | 0.1335 | 0.1524 | H5 |
| HNB-hist-T | 0.1188 | 0.1335 | 0.1524 | H5 |
| HNB-gauss | 0.1188 | 0.1335 | 0.1524 | H5 |
| HNB-gauss-T | 0.1188 | 0.1335 | 0.1524 | H5 |
| MLR | 0.1188 | 0.1301 | 0.1309 | H5 |
| RF-orig | 0.1188 | 0.1251 | 0.1256 | H5 |
| RF-mix | 0.1188 | 0.1251 | 0.1256 | H5 |
| XGB | 0.1188 | 0.1320 | 0.1393 | H5 |
| MLP | 0.1188 | 0.1326 | 0.1376 | H5 |
| LSTM | 0.1188 | 0.1301 | 0.1367 | H5 |
| MARKOV-HD [interp. Dirichlet] | 0.1188 | 0.1303 | 0.1360 | H5 |
| *best in column* | MARKOV, HMM, NB, HNB-hist, HNB-hist-T, HNB-gauss, HNB-gauss-T, MLR, RF-orig, RF-mix, XGB, MLP, LSTM, MARKOV-HD [interp. Dirichlet] (tie) | NB, HNB-hist, HNB-hist-T, HNB-gauss, HNB-gauss-T (tie) | NB, HNB-hist, HNB-hist-T, HNB-gauss, HNB-gauss-T (tie) | |

**accuracy (argmax)**

| family | H1 | H2 | H5 | best in row |
|---|---|---|---|---|
| MARKOV | 0.6505 | 0.6659 | 0.6664 | H5 |
| HMM | 0.6505 | 0.6644 | 0.6643 | H2 |
| NB | 0.6505 | 0.5982 | 0.5903 | H1 |
| HNB-hist | 0.6505 | 0.5982 | 0.5903 | H1 |
| HNB-hist-T | 0.6505 | 0.5982 | 0.5903 | H1 |
| HNB-gauss | 0.6505 | 0.5982 | 0.5903 | H1 |
| HNB-gauss-T | 0.6505 | 0.5982 | 0.5903 | H1 |
| MLR | 0.6505 | 0.6491 | 0.6491 | H1 |
| RF-orig | 0.6505 | 0.6659 | 0.6660 | H5 |
| RF-mix | 0.6505 | 0.6659 | 0.6660 | H5 |
| XGB | 0.6505 | 0.6659 | 0.6667 | H5 |
| MLP | 0.6503 | 0.6658 | 0.6668 | H5 |
| LSTM | 0.6505 | 0.6658 | 0.6667 | H5 |
| MARKOV-HD [interp. Dirichlet] | 0.6505 | 0.6659 | 0.6670 | H5 |
| *best in column* | MARKOV, HMM, NB, HNB-hist, HNB-hist-T, HNB-gauss, HNB-gauss-T, MLR, RF-orig, RF-mix, XGB, LSTM, MARKOV-HD [interp. Dirichlet] (tie) | MARKOV, RF-orig, RF-mix, XGB, MARKOV-HD [interp. Dirichlet] (tie) | MARKOV-HD [interp. Dirichlet] | |

**macro average precision**

| family | H1 | H2 | H5 | best in row |
|---|---|---|---|---|
| MARKOV | 0.1548 | 0.1878 | 0.2008 | H5 |
| HMM | 0.1373 | 0.1476 | 0.1481 | H5 |
| NB | 0.1548 | 0.1728 | 0.1717 | H2 |
| HNB-hist | 0.1548 | 0.1728 | 0.1717 | H2 |
| HNB-hist-T | 0.1548 | 0.1731 | 0.1743 | H5 |
| HNB-gauss | 0.1548 | 0.1728 | 0.1717 | H2 |
| HNB-gauss-T | 0.1548 | 0.1731 | 0.1743 | H5 |
| MLR | 0.1548 | 0.1782 | 0.1907 | H5 |
| RF-orig | 0.1548 | 0.1866 | 0.2030 | H5 |
| RF-mix | 0.1548 | 0.1866 | 0.2030 | H5 |
| XGB | 0.1548 | 0.1880 | 0.2035 | H5 |
| MLP | 0.1559 | 0.1883 | 0.2034 | H5 |
| LSTM | 0.1561 | 0.1889 | 0.2043 | H5 |
| MARKOV-HD [interp. Dirichlet] | 0.1548 | 0.1879 | 0.2041 | H5 |
| *best in column* | LSTM | LSTM | LSTM | |

## Table B - Spatially augmented prediction (S = continuous S-GEO, 40 columns)

**strict NLL (lower is better)**

| family | H1+S | H2+S | H5+S | best in row |
|---|---|---|---|---|
| SMARKOV [S-DISC-ZP] | 1.0852 | 1.0139 | 1.0355 | H2+S |
| HMM [S-DISC-ZONE emission] | 1.3120 | 1.3178 | 1.3173 | H1+S |
| HNB-hist | 3.9927 | 4.0343 | 4.1303 | H1+S |
| HNB-hist-T | 1.9089 | 1.8842 | 1.8791 | H5+S |
| HNB-gauss | 4.0632 | 4.1060 | 4.2032 | H1+S |
| HNB-gauss-T | 1.9433 | 1.9180 | 1.9119 | H5+S |
| MLR | 1.0619 | 1.0309 | 1.0270 | H5+S |
| RF-orig | inf (zeros 73) | inf (zeros 44) | inf (zeros 12) | - |
| RF-mix | 1.0129 | 0.9618 | 0.9752 | H2+S |
| XGB | 1.0020 | 0.9439 | 0.9387 | H5+S |
| MLP | 1.0004 | 0.9434 | 0.9383 | H5+S |
| LSTM | 1.0096 | 0.9492 | 0.9436 | H5+S |
| SMARKOV-HD [S-DISC-ZP, interp.] | 1.0851 | 1.0137 | 1.0111 | H5+S |
| HNB-hist-T [V3 decorrelated, F4] | n/a (S7) | n/a (S7) | 1.6291 | H5+S |
| HNB-hist [V4 spatial weight eta, F4] | n/a (S7) | n/a (S7) | 1.2608 | H5+S |
| *best in column* | MLP | MLP | MLP | |

**macro-F1 (argmax decisions)**

| family | H1+S | H2+S | H5+S | best in row |
|---|---|---|---|---|
| SMARKOV [S-DISC-ZP] | 0.1439 | 0.1645 | 0.1726 | H5+S |
| HMM [S-DISC-ZONE emission] | 0.0958 | 0.0955 | 0.0955 | H1+S |
| HNB-hist | 0.1689 | 0.1749 | 0.1761 | H5+S |
| HNB-hist-T | 0.1689 | 0.1749 | 0.1761 | H5+S |
| HNB-gauss | 0.1679 | 0.1740 | 0.1748 | H5+S |
| HNB-gauss-T | 0.1679 | 0.1740 | 0.1748 | H5+S |
| MLR | 0.1667 | 0.1743 | 0.1768 | H5+S |
| RF-orig | 0.1854 | 0.1930 | 0.1792 | H2+S |
| RF-mix | 0.1853 | 0.1929 | 0.1791 | H2+S |
| XGB | 0.2066 | 0.2280 | 0.2319 | H5+S |
| MLP | 0.1935 | 0.2111 | 0.2155 | H5+S |
| LSTM | 0.1912 | 0.2084 | 0.2120 | H5+S |
| SMARKOV-HD [S-DISC-ZP, interp.] | 0.1397 | 0.1569 | 0.1549 | H2+S |
| HNB-hist-T [V3 decorrelated, F4] | n/a (S7) | n/a (S7) | 0.1981 | H5+S |
| HNB-hist [V4 spatial weight eta, F4] | n/a (S7) | n/a (S7) | 0.1751 | H5+S |
| *best in column* | XGB | XGB | XGB | |

**balanced accuracy (argmax)**

| family | H1+S | H2+S | H5+S | best in row |
|---|---|---|---|---|
| SMARKOV [S-DISC-ZP] | 0.1457 | 0.1609 | 0.1652 | H5+S |
| HMM [S-DISC-ZONE emission] | 0.1144 | 0.1141 | 0.1141 | H1+S |
| HNB-hist | 0.2507 | 0.2589 | 0.2609 | H5+S |
| HNB-hist-T | 0.2507 | 0.2589 | 0.2609 | H5+S |
| HNB-gauss | 0.2484 | 0.2595 | 0.2607 | H5+S |
| HNB-gauss-T | 0.2484 | 0.2595 | 0.2607 | H5+S |
| MLR | 0.1598 | 0.1648 | 0.1663 | H5+S |
| RF-orig | 0.1761 | 0.1806 | 0.1696 | H2+S |
| RF-mix | 0.1760 | 0.1805 | 0.1696 | H2+S |
| XGB | 0.1929 | 0.2099 | 0.2124 | H5+S |
| MLP | 0.1849 | 0.1975 | 0.1990 | H5+S |
| LSTM | 0.1815 | 0.1937 | 0.1971 | H5+S |
| SMARKOV-HD [S-DISC-ZP, interp.] | 0.1426 | 0.1545 | 0.1529 | H2+S |
| HNB-hist-T [V3 decorrelated, F4] | n/a (S7) | n/a (S7) | 0.2644 | H5+S |
| HNB-hist [V4 spatial weight eta, F4] | n/a (S7) | n/a (S7) | 0.1737 | H5+S |
| *best in column* | HNB-hist, HNB-hist-T (tie) | HNB-gauss, HNB-gauss-T (tie) | HNB-hist-T [V3 decorrelated, F4] | |

**accuracy (argmax)**

| family | H1+S | H2+S | H5+S | best in row |
|---|---|---|---|---|
| SMARKOV [S-DISC-ZP] | 0.6533 | 0.6700 | 0.6689 | H2+S |
| HMM [S-DISC-ZONE emission] | 0.6217 | 0.6202 | 0.6201 | H1+S |
| HNB-hist | 0.4318 | 0.4381 | 0.4391 | H5+S |
| HNB-hist-T | 0.4318 | 0.4381 | 0.4391 | H5+S |
| HNB-gauss | 0.4211 | 0.4285 | 0.4296 | H5+S |
| HNB-gauss-T | 0.4211 | 0.4285 | 0.4296 | H5+S |
| MLR | 0.6535 | 0.6575 | 0.6591 | H5+S |
| RF-orig | 0.6648 | 0.6787 | 0.6772 | H2+S |
| RF-mix | 0.6648 | 0.6787 | 0.6772 | H2+S |
| XGB | 0.6651 | 0.6807 | 0.6820 | H5+S |
| MLP | 0.6649 | 0.6796 | 0.6811 | H5+S |
| LSTM | 0.6633 | 0.6785 | 0.6801 | H5+S |
| SMARKOV-HD [S-DISC-ZP, interp.] | 0.6533 | 0.6697 | 0.6693 | H2+S |
| HNB-hist-T [V3 decorrelated, F4] | n/a (S7) | n/a (S7) | 0.4925 | H5+S |
| HNB-hist [V4 spatial weight eta, F4] | n/a (S7) | n/a (S7) | 0.5896 | H5+S |
| *best in column* | XGB | XGB | XGB | |

**macro average precision**

| family | H1+S | H2+S | H5+S | best in row |
|---|---|---|---|---|
| SMARKOV [S-DISC-ZP] | 0.2045 | 0.2305 | 0.2321 | H5+S |
| HMM [S-DISC-ZONE emission] | 0.1209 | 0.1207 | 0.1209 | H1+S, H5+S (tie) |
| HNB-hist | 0.1527 | 0.1568 | 0.1578 | H5+S |
| HNB-hist-T | 0.1576 | 0.1624 | 0.1638 | H5+S |
| HNB-gauss | 0.1533 | 0.1575 | 0.1587 | H5+S |
| HNB-gauss-T | 0.1581 | 0.1625 | 0.1641 | H5+S |
| MLR | 0.2272 | 0.2413 | 0.2449 | H5+S |
| RF-orig | 0.2634 | 0.2825 | 0.2809 | H2+S |
| RF-mix | 0.2634 | 0.2825 | 0.2809 | H2+S |
| XGB | 0.2650 | 0.2877 | 0.2913 | H5+S |
| MLP | 0.2636 | 0.2844 | 0.2877 | H5+S |
| LSTM | 0.2601 | 0.2816 | 0.2839 | H5+S |
| SMARKOV-HD [S-DISC-ZP, interp.] | 0.2047 | 0.2304 | 0.2361 | H5+S |
| HNB-hist-T [V3 decorrelated, F4] | n/a (S7) | n/a (S7) | 0.1787 | H5+S |
| HNB-hist [V4 spatial weight eta, F4] | n/a (S7) | n/a (S7) | 0.1919 | H5+S |
| *best in column* | XGB | XGB | XGB | |

## Table C - Temporally augmented prediction (T = aligned T_w: T-CLOCK + gaps of lags 1..w-1)

**strict NLL (lower is better)**

| family | H1+T | H2+T | H5+T | best in row |
|---|---|---|---|---|
| T-MARKOV [T-DISC] | 1.1581 | 1.0580 | 1.0632 | H2+T |
| MLR | 1.1577 | 1.1076 | 1.0970 | H5+T |
| RF-orig | inf (zeros 86) | 1.0672 | inf (zeros 2) | H2+T |
| RF-mix | 1.2372 | 1.0672 | 1.0491 | H5+T |
| XGB | 1.1587 | 1.0509 | 1.0339 | H5+T |
| MLP | 1.1595 | 1.0500 | 1.0341 | H5+T |
| LSTM | 1.1588 | 1.0529 | 1.0370 | H5+T |
| T-MARKOV-HD [T-DISC, interp.] | 1.1581 | 1.0585 | 1.0468 | H5+T |
| *best in column* | MLR | MLP | XGB | |

**macro-F1 (argmax decisions)**

| family | H1+T | H2+T | H5+T | best in row |
|---|---|---|---|---|
| T-MARKOV [T-DISC] | 0.1006 | 0.1221 | 0.1416 | H5+T |
| MLR | 0.1017 | 0.1202 | 0.1257 | H5+T |
| RF-orig | 0.1139 | 0.1163 | 0.1162 | H2+T |
| RF-mix | 0.1084 | 0.1163 | 0.1162 | H2+T |
| XGB | 0.1025 | 0.1369 | 0.1540 | H5+T |
| MLP | 0.1018 | 0.1328 | 0.1396 | H5+T |
| LSTM | 0.1019 | 0.1284 | 0.1412 | H5+T |
| T-MARKOV-HD [T-DISC, interp.] | 0.1005 | 0.1175 | 0.1287 | H5+T |
| *best in column* | RF-orig | XGB | XGB | |

**balanced accuracy (argmax)**

| family | H1+T | H2+T | H5+T | best in row |
|---|---|---|---|---|
| T-MARKOV [T-DISC] | 0.1189 | 0.1332 | 0.1450 | H5+T |
| MLR | 0.1194 | 0.1297 | 0.1327 | H5+T |
| RF-orig | 0.1260 | 0.1293 | 0.1291 | H2+T |
| RF-mix | 0.1227 | 0.1293 | 0.1291 | H2+T |
| XGB | 0.1198 | 0.1411 | 0.1524 | H5+T |
| MLP | 0.1195 | 0.1392 | 0.1431 | H5+T |
| LSTM | 0.1195 | 0.1372 | 0.1442 | H5+T |
| T-MARKOV-HD [T-DISC, interp.] | 0.1188 | 0.1300 | 0.1367 | H5+T |
| *best in column* | RF-orig | XGB | XGB | |

**accuracy (argmax)**

| family | H1+T | H2+T | H5+T | best in row |
|---|---|---|---|---|
| T-MARKOV [T-DISC] | 0.6504 | 0.6665 | 0.6666 | H5+T |
| MLR | 0.6504 | 0.6491 | 0.6498 | H1+T |
| RF-orig | 0.6486 | 0.6665 | 0.6672 | H5+T |
| RF-mix | 0.6493 | 0.6665 | 0.6672 | H5+T |
| XGB | 0.6503 | 0.6669 | 0.6682 | H5+T |
| MLP | 0.6503 | 0.6670 | 0.6681 | H5+T |
| LSTM | 0.6504 | 0.6666 | 0.6680 | H5+T |
| T-MARKOV-HD [T-DISC, interp.] | 0.6504 | 0.6663 | 0.6669 | H5+T |
| *best in column* | T-MARKOV [T-DISC], MLR, LSTM, T-MARKOV-HD [T-DISC, interp.] (tie) | MLP | XGB | |

**macro average precision**

| family | H1+T | H2+T | H5+T | best in row |
|---|---|---|---|---|
| T-MARKOV [T-DISC] | 0.1565 | 0.1959 | 0.2048 | H5+T |
| MLR | 0.1605 | 0.1867 | 0.1952 | H5+T |
| RF-orig | 0.1539 | 0.2016 | 0.2162 | H5+T |
| RF-mix | 0.1539 | 0.2016 | 0.2162 | H5+T |
| XGB | 0.1608 | 0.2049 | 0.2177 | H5+T |
| MLP | 0.1599 | 0.2049 | 0.2155 | H5+T |
| LSTM | 0.1602 | 0.2039 | 0.2145 | H5+T |
| T-MARKOV-HD [T-DISC, interp.] | 0.1564 | 0.1960 | 0.2085 | H5+T |
| *best in column* | XGB | XGB, MLP (tie) | XGB | |

## Table D - Spatio-temporal prediction (S-GEO + aligned T_w)

**strict NLL (lower is better)**

| family | H1+S+T | H2+S+T | H5+S+T | best in row |
|---|---|---|---|---|
| ST-MARKOV [S-DISC-ZP x T-DISC] | 1.0863 | 1.0112 | 1.0357 | H2+S+T |
| MLR | 1.0617 | 1.0286 | 1.0240 | H5+S+T |
| RF-orig | inf (zeros 59) | inf (zeros 27) | inf (zeros 17) | - |
| RF-mix | 1.0161 | 0.9588 | 0.9683 | H2+S+T |
| XGB | 1.0017 | 0.9348 | 0.9306 | H5+S+T |
| MLP | 1.0015 | 0.9340 | 0.9319 | H5+S+T |
| LSTM | 1.0105 | 0.9439 | 0.9389 | H5+S+T |
| ST-MARKOV-HD [S-DISC-ZP x T-DISC, interp.] | 1.0857 | 1.0101 | 1.0104 | H2+S+T |
| *best in column* | MLP | MLP | XGB | |

**macro-F1 (argmax decisions)**

| family | H1+S+T | H2+S+T | H5+S+T | best in row |
|---|---|---|---|---|
| ST-MARKOV [S-DISC-ZP x T-DISC] | 0.1435 | 0.1656 | 0.1766 | H5+S+T |
| MLR | 0.1670 | 0.1757 | 0.1791 | H5+S+T |
| RF-orig | 0.1824 | 0.1928 | 0.1815 | H2+S+T |
| RF-mix | 0.1823 | 0.1927 | 0.1813 | H2+S+T |
| XGB | 0.2064 | 0.2324 | 0.2361 | H5+S+T |
| MLP | 0.1959 | 0.2205 | 0.2232 | H5+S+T |
| LSTM | 0.1869 | 0.2097 | 0.2172 | H5+S+T |
| ST-MARKOV-HD [S-DISC-ZP x T-DISC, interp.] | 0.1388 | 0.1579 | 0.1563 | H2+S+T |
| *best in column* | XGB | XGB | XGB | |

**balanced accuracy (argmax)**

| family | H1+S+T | H2+S+T | H5+S+T | best in row |
|---|---|---|---|---|
| ST-MARKOV [S-DISC-ZP x T-DISC] | 0.1454 | 0.1611 | 0.1674 | H5+S+T |
| MLR | 0.1601 | 0.1656 | 0.1679 | H5+S+T |
| RF-orig | 0.1735 | 0.1799 | 0.1709 | H2+S+T |
| RF-mix | 0.1735 | 0.1799 | 0.1708 | H2+S+T |
| XGB | 0.1925 | 0.2132 | 0.2158 | H5+S+T |
| MLP | 0.1854 | 0.2050 | 0.2079 | H5+S+T |
| LSTM | 0.1780 | 0.1942 | 0.2012 | H5+S+T |
| ST-MARKOV-HD [S-DISC-ZP x T-DISC, interp.] | 0.1421 | 0.1550 | 0.1533 | H2+S+T |
| *best in column* | XGB | XGB | XGB | |

**accuracy (argmax)**

| family | H1+S+T | H2+S+T | H5+S+T | best in row |
|---|---|---|---|---|
| ST-MARKOV [S-DISC-ZP x T-DISC] | 0.6532 | 0.6704 | 0.6693 | H2+S+T |
| MLR | 0.6535 | 0.6584 | 0.6603 | H5+S+T |
| RF-orig | 0.6641 | 0.6791 | 0.6783 | H2+S+T |
| RF-mix | 0.6641 | 0.6791 | 0.6783 | H2+S+T |
| XGB | 0.6652 | 0.6820 | 0.6835 | H5+S+T |
| MLP | 0.6645 | 0.6814 | 0.6822 | H5+S+T |
| LSTM | 0.6626 | 0.6793 | 0.6805 | H5+S+T |
| ST-MARKOV-HD [S-DISC-ZP x T-DISC, interp.] | 0.6532 | 0.6703 | 0.6695 | H2+S+T |
| *best in column* | XGB | XGB | XGB | |

**macro average precision**

| family | H1+S+T | H2+S+T | H5+S+T | best in row |
|---|---|---|---|---|
| ST-MARKOV [S-DISC-ZP x T-DISC] | 0.2047 | 0.2353 | 0.2344 | H2+S+T |
| MLR | 0.2273 | 0.2420 | 0.2464 | H5+S+T |
| RF-orig | 0.2630 | 0.2850 | 0.2848 | H2+S+T |
| RF-mix | 0.2630 | 0.2850 | 0.2848 | H2+S+T |
| XGB | 0.2648 | 0.2931 | 0.2969 | H5+S+T |
| MLP | 0.2630 | 0.2911 | 0.2915 | H5+S+T |
| LSTM | 0.2591 | 0.2839 | 0.2870 | H5+S+T |
| ST-MARKOV-HD [S-DISC-ZP x T-DISC, interp.] | 0.2050 | 0.2354 | 0.2385 | H5+S+T |
| *best in column* | XGB | XGB | XGB | |
