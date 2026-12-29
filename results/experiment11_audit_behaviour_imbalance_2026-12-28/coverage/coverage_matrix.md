# Experimental coverage matrix (experiment 11)

OK = verified canonical result; NEW = recovered in experiment 11 (exploratory); analogue row = the family cannot take the continuous representation, its discretised analogue is a separate row; S4 = implementable, never run; S5 = implementation does not exist; · = analogue row not defined for this configuration. Reasons per cell: `coverage_matrix.csv` (column `note`).

| family | H1 | H2 | H5 | H1+S | H2+S | H5+S | H1+T | H2+T | H5+T | H1+S+T | H2+S+T | H5+S+T |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| MARKOV | OK | OK | OK | analogue row | analogue row | analogue row | analogue row | analogue row | analogue row | analogue row | analogue row | analogue row |
| SMARKOV [S-DISC-ZP] | · | · | · | OK | OK | OK | · | · | · | · | · | · |
| T-MARKOV [T-DISC] | · | · | · | · | · | · | OK | OK | OK | · | · | · |
| ST-MARKOV [S-DISC-ZP x T-DISC] | · | · | · | · | · | · | · | · | · | NEW | NEW | NEW |
| HMM | OK | OK | OK | analogue row | analogue row | analogue row | S5 | S5 | S5 | S5 | S5 | S5 |
| HMM [S-DISC-ZONE emission] | · | · | · | OK | OK | OK | · | · | · | · | · | · |
| NB | OK | OK | OK | analogue row | analogue row | analogue row | S5 | S5 | S5 | S5 | S5 | S5 |
| HNB-hist | OK | OK | OK | OK | OK | OK | S5 | S5 | S5 | S5 | S5 | S5 |
| HNB-hist-T | OK | OK | OK | OK | OK | OK | S5 | S5 | S5 | S5 | S5 | S5 |
| HNB-gauss | OK | OK | OK | OK | OK | OK | S5 | S5 | S5 | S5 | S5 | S5 |
| HNB-gauss-T | OK | OK | OK | OK | OK | OK | S5 | S5 | S5 | S5 | S5 | S5 |
| MLR | OK | OK | OK | OK | OK | OK | OK | OK | OK | OK | OK | OK |
| RF-orig | OK | OK | OK | OK | OK | OK | NEW | NEW | NEW | NEW | NEW | NEW |
| RF-mix | OK | OK | OK | OK | OK | OK | NEW | NEW | NEW | NEW | NEW | NEW |
| XGB | OK | OK | OK | OK | OK | OK | OK | OK | OK | OK | OK | OK |
| MLP | OK | OK | OK | OK | OK | OK | OK | OK | OK | OK | OK | OK |
| LSTM | OK | OK | OK | OK | OK | OK | OK | OK | OK | OK | OK | OK |
| MARKOV-HD [interp. Dirichlet] | NEW | NEW | NEW | · | · | · | · | · | · | · | · | · |
| SMARKOV-HD [S-DISC-ZP, interp.] | · | · | · | NEW | NEW | NEW | · | · | · | · | · | · |
| T-MARKOV-HD [T-DISC, interp.] | · | · | · | · | · | · | NEW | NEW | NEW | · | · | · |
| ST-MARKOV-HD [S-DISC-ZP x T-DISC, interp.] | · | · | · | · | · | · | · | · | · | NEW | NEW | NEW |
| HNB-hist-T [V3 decorrelated, F4] | · | · | · | · | · | NEW | · | · | · | · | · | · |
| HNB-hist [V4 spatial weight eta, F4] | · | · | · | · | · | NEW | · | · | · | · | · | · |
