# Real match situations: R1 against R0 (XGB|H5+S+T, development matches only)

**Selection (deterministic, no hand-picking).** For each actual class and outcome: take the most frequent (current event, R0 label, R1 label)
pattern, and in it the row with the median p(actual). The examples are typical of that pattern, not of all rows of the class.
`n` = rows with this class and outcome; `pattern` = rows sharing the pattern.

**Reading.** R1 decides argmax p_c / π_c^γ with γ = 0.45. *Score ratio* = R1 score of the R1 label over that of the R0 label.
The raw description of the next event is shown for the reader only; the model never sees it. The same holds for pass outcomes and end locations of the current event.

## Pass

**corrected by R1: no such row.**

**new error by R1** (n = 46,209; pattern = 17,016) - Cameroon v Serbia, period 2, row 297768, match 3857259
- History: Pressure > Pressure > Carry > Pass > Carry
- Now: 86:15 Carry - Marko Grujić (Serbia). Next: 86:18 Pass - Marko Grujić (Serbia) [Ground Pass, Right Foot]
- Snapshot: 68 m to goal, nearest opponent 4.5 m, 1 opponents within 5 m
- Probabilities: Pass 0.540, Pressure 0.423, Miscontrol 0.025, Dribble 0.005; p(actual) = 0.540
- R0: **Pass**, R1: **Pressure** (score ratio 1.32)

**both wrong** (n = 54,606; pattern = 26,686) - Tunisia v Australia, period 1, row 342613, match 3857288
- History: Dribble > Carry > Pass > Pass > Pass
- Now: 03:29 Pass - Aïssa Bilal Laïdouni (Tunisia) [Recovery, Out, Low Pass, Right Foot]. Next: 03:44 Pass - Fran Karačić (Australia) [Throw-in, High Pass]
- Snapshot: 67 m to goal, nearest opponent 7.1 m, 0 opponents within 5 m
- Probabilities: Carry 0.730, Pass 0.120, Pressure 0.074, Ball Recovery 0.039; p(actual) = 0.120
- R0: **Carry**, R1: **Carry** (no switch)

## Carry

**corrected by R1** (n = 191; pattern = 64) - Bayer Leverkusen v Freiburg, period 2, row 484125, match 3895121
- History: Duel > Pass > Carry > Pass > Pass
- Now: 45:14 Pass - Jeremie Frimpong (Bayer Leverkusen) [Recovery, Low Pass, Head]. Next: 45:15 Carry - Lukáš Hrádecký (Bayer Leverkusen)
- Snapshot: 95 m to goal, nearest opponent 3.5 m, 1 opponents within 5 m
- Probabilities: Pass 0.331, Carry 0.328, Pressure 0.137, Ball Recovery 0.085; p(actual) = 0.328
- R0: **Pass**, R1: **Carry** (score ratio 1.08)

**new error by R1** (n = 9,989; pattern = 2,375) - Russia v Denmark, period 2, row 108544, match 3788769
- History: Miscontrol > Ball Recovery > Carry > Pressure > Pass
- Now: 62:48 Pass - Martin Braithwaite Christensen (Denmark) [Ground Pass, Right Foot]. Next: 62:49 Carry - Joakim Mæhle (Denmark)
- Snapshot: 21 m to goal, nearest opponent 2.8 m, 3 opponents within 5 m
- Probabilities: Carry 0.404, Pressure 0.140, Block 0.128, Pass 0.125; p(actual) = 0.404
- R0: **Carry**, R1: **Block** (score ratio 1.25)

**both wrong** (n = 5,905; pattern = 613) - Poland v Austria, period 2, row 607441, match 3938641
- History: Ball Recovery > Carry > Pressure > Pressure > Dispossessed
- Now: 87:04 Dispossessed - Patrick Wimmer (Austria). Next: 87:04 Carry - Kacper Urbanski (Poland)
- Snapshot: 21 m to goal, nearest opponent 0.1 m, 2 opponents within 5 m
- Probabilities: Ball Recovery 0.359, Carry 0.207, Pass 0.193, Pressure 0.180; p(actual) = 0.207
- R0: **Ball Recovery**, R1: **Ball Recovery** (no switch)

## Ball Recovery

**corrected by R1** (n = 6,958; pattern = 1,469) - Paris Saint-Germain v Nantes, period 2, row 183748, match 3802984
- History: Pressure > Ball Recovery > Carry > Pass > Clearance
- Now: 52:19 Clearance - Thilo Kehrer (Paris Saint-Germain) [Left Foot]. Next: 52:21 Ball Recovery - Pedro Chirivella Burgos (Nantes)
- Snapshot: 91 m to goal, nearest opponent 4.1 m, 1 opponents within 5 m
- Probabilities: Pass 0.343, Ball Recovery 0.321, Pressure 0.186, Duel 0.059; p(actual) = 0.321
- R0: **Pass**, R1: **Ball Recovery** (score ratio 2.69)

**new error by R1** (n = 215; pattern = 70) - Japan v Croatia, period 2, row 367842, match 3869219
- History: Pass > Carry > Pass > Interception > Pressure
- Now: 47:32 Pressure - Bruno Petković (Croatia). Next: 47:33 Ball Recovery - Wataru Endo (Japan)
- Snapshot: 13 m to goal, nearest opponent 0.7 m, 3 opponents within 5 m
- Probabilities: Ball Recovery 0.369, Clearance 0.295, Pass 0.196, Pressure 0.054; p(actual) = 0.369
- R0: **Ball Recovery**, R1: **Clearance** (score ratio 1.23)

**both wrong** (n = 12,076; pattern = 5,919) - Italy v Spain, period 1, row 140800, match 3795220
- History: Pressure > Pass > Pressure > Carry > Pass
- Now: 24:15 Pass - Daniel Olmo Carvajal (Spain) [Incomplete, High Pass, Right Foot]. Next: 24:17 Ball Recovery - Gianluigi Donnarumma (Italy)
- Snapshot: 22 m to goal, nearest opponent 0.9 m, 2 opponents within 5 m
- Probabilities: Carry 0.536, Pressure 0.117, Pass 0.102, Interception 0.058; p(actual) = 0.042
- R0: **Carry**, R1: **Carry** (no switch)

## Clearance

**corrected by R1** (n = 1,054; pattern = 625) - Argentina v Croatia, period 2, row 386006, match 3869519
- History: Pass > Carry > Pass > Carry > Pass
- Now: 57:58 Pass - Mislav Oršić (Croatia) [Incomplete, High Pass, Right Foot]. Next: 58:00 Clearance - Nicolás Hernán Otamendi (Argentina) [Head]
- Snapshot: 30 m to goal, nearest opponent 4.4 m, 1 opponents within 5 m
- Probabilities: Carry 0.490, Clearance 0.175, Pass 0.078, Pressure 0.066; p(actual) = 0.175
- R0: **Carry**, R1: **Clearance** (score ratio 1.44)

**new error by R1** (n = 148; pattern = 94) - Paris Saint-Germain v OGC Nice, period 2, row 239221, match 3837727
- History: Carry > Pass > Block > Clearance > Pass
- Now: 70:37 Pass - Neymar da Silva Santos Junior (Paris Saint-Germain) [Corner, Incomplete, High Pass, Right Foot]. Next: 70:38 Clearance - Youcef Atal (OGC Nice) [Head]
- Snapshot: 34 m to goal, nearest opponent 25.0 m, 0 opponents within 5 m
- Probabilities: Clearance 0.297, Duel 0.260, Carry 0.148, Pass 0.098; p(actual) = 0.297
- R0: **Clearance**, R1: **Duel** (score ratio 1.06)

**both wrong** (n = 5,871; pattern = 1,972) - Deportivo Alavés v Barcelona, period 1, row 8715, match 3773386
- History: Pass > Pass > Carry > Pressure > Pass
- Now: 37:41 Pass - Lionel Andrés Messi Cuccittini (Barcelona) [Incomplete, Low Pass, Left Foot]. Next: 37:41 Clearance - Joaquín Navarro Jiménez (Deportivo Alavés) [Right Foot]
- Snapshot: 27 m to goal, nearest opponent 1.7 m, 4 opponents within 5 m
- Probabilities: Carry 0.541, Pass 0.117, Pressure 0.108, Block 0.080; p(actual) = 0.022
- R0: **Carry**, R1: **Carry** (no switch)

## Dribble

**corrected by R1** (n = 2,033; pattern = 1,384) - England Women's v Spain Women's, period 2, row 282465, match 3844384
- History: Pass > Carry > Pass > Carry > Pressure
- Now: 77:09 Pressure - Ona Batlle Pascual (Spain Women's). Next: 77:11 Dribble - Chloe Kelly (England Women's) [Complete]
- Snapshot: 70 m to goal, nearest opponent 2.3 m, 1 opponents within 5 m
- Probabilities: Pass 0.540, Dribble 0.177, Dispossessed 0.111, Foul Committed 0.071; p(actual) = 0.177
- R0: **Pass**, R1: **Dribble** (score ratio 1.60)

**new error by R1** (n = 3; pattern = 1) - Spain Women's v Portugal Women's, period 2, row 647820, match 3998839
- History: Carry > Miscontrol > Pressure > Ball Recovery > Carry
- Now: 88:01 Carry - Ana Borges (Portugal Women's). Next: 88:02 Dribble - Ana Borges (Portugal Women's) [Complete]
- Snapshot: 32 m to goal, nearest opponent 0.7 m, 2 opponents within 5 m
- Probabilities: Dribble 0.255, Dispossessed 0.252, Pass 0.236, Pressure 0.186; p(actual) = 0.255
- R0: **Dribble**, R1: **Dispossessed** (score ratio 1.12)

**both wrong** (n = 6,076; pattern = 1,872) - Argentina v France, period 1, row 391390, match 3869685
- History: Pass > Carry > Pass > Carry > Pressure
- Now: 25:24 Pressure - Ousmane Dembélé (France). Next: 25:28 Dribble - Ángel Fabián Di María Hernández (Argentina) [Complete]
- Snapshot: 59 m to goal, nearest opponent 2.6 m, 2 opponents within 5 m
- Probabilities: Pass 0.726, Dribble 0.074, Dispossessed 0.073, Pressure 0.062; p(actual) = 0.074
- R0: **Pass**, R1: **Pass** (no switch)

## Shot

**corrected by R1** (n = 1,700; pattern = 448) - Sweden Women's v Belgium Women's, period 2, row 287364, match 3844386
- History: Pass > Pass > Clearance > Ball Recovery > Carry
- Now: 84:25 Carry - Fridolina Rolfö (Sweden Women's). Next: 84:26 Shot - Fridolina Rolfö (Sweden Women's) [Open Play, Off T, Left Foot]
- Snapshot: 23 m to goal, nearest opponent 5.6 m, 0 opponents within 5 m
- Probabilities: Pass 0.489, Pressure 0.290, Shot 0.203, Dribble 0.009; p(actual) = 0.203
- R0: **Pass**, R1: **Shot** (score ratio 2.14)

**new error by R1: no such row.**

**both wrong** (n = 3,400; pattern = 647) - Paris Saint-Germain v AC Ajaccio, period 2, row 273355, match 3837987
- History: Carry > Pass > Carry > Pass > Carry
- Now: 81:39 Carry - Mickaël Barreto (AC Ajaccio). Next: 81:40 Shot - Mickaël Barreto (AC Ajaccio) [Open Play, Off T, Right Foot]
- Snapshot: 35 m to goal, nearest opponent 11.6 m, 0 opponents within 5 m
- Probabilities: Pass 0.928, Shot 0.035, Pressure 0.035, Miscontrol 0.001; p(actual) = 0.035
- R0: **Pass**, R1: **Pass** (no switch)

## Miscontrol

**corrected by R1** (n = 874; pattern = 573) - Belgium Women's v Italy Women's, period 2, row 645560, match 3998838
- History: Pass > Block > Pass > Pressure > Carry
- Now: 94:04 Carry - Michela Cambiaghi (Italy Women's). Next: 94:05 Miscontrol - Michela Cambiaghi (Italy Women's)
- Snapshot: 38 m to goal, nearest opponent 1.2 m, 2 opponents within 5 m
- Probabilities: Pass 0.376, Pressure 0.305, Miscontrol 0.179, Dispossessed 0.071; p(actual) = 0.179
- R0: **Pass**, R1: **Miscontrol** (score ratio 2.46)

**new error by R1: no such row.**

**both wrong** (n = 6,219; pattern = 1,072) - Paris Saint-Germain v Auxerre, period 2, row 244204, match 3837785
- History: Carry > Pass > Carry > Pass > Carry
- Now: 78:07 Carry - Achraf Hakimi Mouh (Paris Saint-Germain). Next: 78:07 Miscontrol - Achraf Hakimi Mouh (Paris Saint-Germain)
- Snapshot: 30 m to goal, nearest opponent 6.1 m, 0 opponents within 5 m
- Probabilities: Pass 0.587, Pressure 0.254, Shot 0.108, Dribble 0.026; p(actual) = 0.019
- R0: **Pass**, R1: **Pass** (no switch)

## Dispossessed

**corrected by R1** (n = 1,400; pattern = 993) - FC Heidenheim v Bayer Leverkusen, period 1, row 511560, match 3895244
- History: Pass > Block > Ball Recovery > Carry > Pressure
- Now: 24:35 Pressure - Robert Andrich (Bayer Leverkusen). Next: 24:35 Dispossessed - Adrian Beck (FC Heidenheim)
- Snapshot: 100 m to goal, nearest opponent 1.3 m, 4 opponents within 5 m
- Probabilities: Pass 0.547, Pressure 0.159, Dispossessed 0.158, Dribble 0.059; p(actual) = 0.158
- R0: **Pass**, R1: **Dispossessed** (score ratio 1.58)

**new error by R1: no such row.**

**both wrong** (n = 4,836; pattern = 1,468) - Villarreal v Barcelona, period 1, row 62285, match 3773689
- History: Carry > Dribble > Pass > Carry > Pressure
- Now: 41:25 Pressure - Sergio Busquets i Burgos (Barcelona). Next: 41:26 Dispossessed - Samuel Chimerenka Chukwueze (Villarreal)
- Snapshot: 77 m to goal, nearest opponent 4.1 m, 1 opponents within 5 m
- Probabilities: Pass 0.774, Dribble 0.091, Dispossessed 0.060, Foul Committed 0.029; p(actual) = 0.060
- R0: **Pass**, R1: **Pass** (no switch)

## Pressure

**corrected by R1** (n = 13,657; pattern = 12,993) - Sweden Women's v South Africa Women's, period 1, row 407766, match 3893796
- History: Dribble > Ball Recovery > Carry > Pass > Carry
- Now: 25:16 Carry - Johanna Rytting-Kaneryd (Sweden Women's). Next: 25:16 Pressure - Sibulele Cecilia Holweni (South Africa Women's)
- Snapshot: 54 m to goal, nearest opponent 3.3 m, 1 opponents within 5 m
- Probabilities: Pass 0.561, Pressure 0.406, Miscontrol 0.023, Dribble 0.005; p(actual) = 0.406
- R0: **Pass**, R1: **Pressure** (score ratio 1.23)

**new error by R1** (n = 1,638; pattern = 474) - Werder Bremen v Bayer Leverkusen, period 1, row 491396, match 3895153
- History: Pass > Pass > Pressure > Pass > Carry
- Now: 33:07 Carry - Rafael Santos Borré Amaury (Werder Bremen). Next: 33:09 Pressure - Robert Andrich (Bayer Leverkusen)
- Snapshot: 48 m to goal, nearest opponent 1.4 m, 1 opponents within 5 m
- Probabilities: Pressure 0.416, Pass 0.359, Miscontrol 0.195, Foul Committed 0.013; p(actual) = 0.416
- R0: **Pressure**, R1: **Miscontrol** (score ratio 1.41)

**both wrong** (n = 60,788; pattern = 22,953) - Denmark v Tunisia, period 2, row 291747, match 3857254
- History: Miscontrol > Pass > Duel > Pass > Carry
- Now: 83:38 Carry - Naïm Sliti (Tunisia). Next: 83:40 Pressure - Christian Dannemann Eriksen (Denmark)
- Snapshot: 42 m to goal, nearest opponent 7.5 m, 0 opponents within 5 m
- Probabilities: Pass 0.699, Pressure 0.229, Miscontrol 0.043, Shot 0.016; p(actual) = 0.229
- R0: **Pass**, R1: **Pass** (no switch)

## Duel

**corrected by R1** (n = 1,329; pattern = 704) - Austria Women's v Northern Ireland W, period 2, row 203028, match 3835328
- History: Pass > Carry > Pressure > Pass > Pass
- Now: 56:39 Pass - Demi Vance (Northern Ireland W) [Incomplete, High Pass, Head]. Next: 56:41 Duel - Kirsty McGuinness (Northern Ireland W) [Aerial Lost]
- Snapshot: 70 m to goal, nearest opponent 1.2 m, 1 opponents within 5 m
- Probabilities: Carry 0.400, Duel 0.147, Pass 0.143, Ball Recovery 0.108; p(actual) = 0.147
- R0: **Carry**, R1: **Duel** (score ratio 1.78)

**new error by R1** (n = 20; pattern = 20) - VfB Stuttgart v Bayer Leverkusen, period 2, row 494861, match 3895167
- History: Pass > Carry > Pass > Clearance > Pass
- Now: 69:08 Pass - Angelo Stiller (VfB Stuttgart) [Corner, Incomplete, High Pass, Left Foot]. Next: 69:09 Duel - Deniz Undav (VfB Stuttgart) [Aerial Lost]
- Snapshot: 34 m to goal, nearest opponent 23.5 m, 0 opponents within 5 m
- Probabilities: Duel 0.263, Clearance 0.257, Goal Keeper 0.228, Shot 0.084; p(actual) = 0.263
- R0: **Duel**, R1: **Goal Keeper** (score ratio 1.23)

**both wrong** (n = 4,484; pattern = 2,540) - Paris Saint-Germain v Lens, period 1, row 146063, match 3802676
- History: Pass > Pass > Pass > Pass > Pass
- Now: 24:25 Pass - Cheick Oumar Doucoure (Lens) [Incomplete, High Pass, Head]. Next: 24:26 Duel - Florian Sotoca (Lens) [Aerial Lost]
- Snapshot: 41 m to goal, nearest opponent 2.7 m, 3 opponents within 5 m
- Probabilities: Carry 0.476, Pass 0.205, Pressure 0.142, Ball Recovery 0.063; p(actual) = 0.024
- R0: **Carry**, R1: **Carry** (no switch)

## Interception

**corrected by R1** (n = 264; pattern = 104) - Belgium v Slovakia, period 1, row 569497, match 3930164
- History: Carry > Pass > Carry > Pass > Pressure
- Now: 28:52 Pressure - Orel Mangala (Belgium). Next: 28:52 Interception - Lukáš Haraslín (Slovakia) [Won]
- Snapshot: 30 m to goal, nearest opponent 1.2 m, 1 opponents within 5 m
- Probabilities: Carry 0.618, Interception 0.155, Pass 0.141, Ball Recovery 0.041; p(actual) = 0.155
- R0: **Carry**, R1: **Interception** (score ratio 1.25)

**new error by R1: no such row.**

**both wrong** (n = 5,892; pattern = 4,602) - Wales v Switzerland, period 2, row 69260, match 3788744
- History: Ball Recovery > Carry > Pass > Carry > Pass
- Now: 61:12 Pass - Ricardo Iván Rodríguez Araya (Switzerland) [Incomplete, Ground Pass, Left Foot]. Next: 61:14 Interception - Ben Davies (Wales) [Won]
- Snapshot: 59 m to goal, nearest opponent 2.9 m, 1 opponents within 5 m
- Probabilities: Carry 0.676, Pass 0.139, Pressure 0.092, Ball Recovery 0.030; p(actual) = 0.026
- R0: **Carry**, R1: **Carry** (no switch)

## Block

**corrected by R1** (n = 1,443; pattern = 971) - Austria Women's v Norway Women's, period 2, row 215694, match 3835336
- History: Pass > Carry > Pressure > Pressure > Pass
- Now: 47:51 Pass - Laura Wienroither (Austria Women's) [Incomplete, Ground Pass, Right Foot]. Next: 47:51 Block - Guro Reiten (Norway Women's)
- Snapshot: 68 m to goal, nearest opponent 1.1 m, 2 opponents within 5 m
- Probabilities: Carry 0.413, Block 0.164, Pressure 0.158, Pass 0.143; p(actual) = 0.164
- R0: **Carry**, R1: **Block** (score ratio 1.58)

**new error by R1** (n = 177; pattern = 171) - Panama Women's v Jamaica Women's, period 2, row 443718, match 3893816
- History: Pressure > Pass > Carry > Pass > Shot
- Now: 54:42 Shot - Atlanta Reigan Primus (Jamaica Women's) [Open Play, Blocked, Right Foot]. Next: 54:43 Block - Wendy Yisbel Natis Bárcenas (Panama Women's)
- Snapshot: 17 m to goal, nearest opponent 3.0 m, 2 opponents within 5 m
- Probabilities: Block 0.382, Pass 0.344, Goal Keeper 0.237, Ball Recovery 0.017; p(actual) = 0.382
- R0: **Block**, R1: **Goal Keeper** (score ratio 1.08)

**both wrong** (n = 7,518; pattern = 3,960) - Poland v Austria, period 1, row 605968, match 3938641
- History: Carry > Pass > Pass > Carry > Pass
- Now: 16:28 Pass - Christoph Baumgartner (Austria) [Incomplete, Low Pass, Right Foot]. Next: 16:28 Block - Adam Buksa (Poland)
- Snapshot: 79 m to goal, nearest opponent 1.3 m, 1 opponents within 5 m
- Probabilities: Carry 0.552, Pressure 0.162, Pass 0.151, Ball Recovery 0.060; p(actual) = 0.042
- R0: **Carry**, R1: **Carry** (no switch)

## Goal Keeper

**corrected by R1** (n = 1,027; pattern = 852) - Cameroon v Brazil, period 2, row 331127, match 3857280
- History: Pass > Carry > Pass > Carry > Shot
- Now: 57:15 Shot - Antony Matheus dos Santos (Brazil) [Open Play, Saved, Left Foot]. Next: 57:16 Goal Keeper - Devis Rogers Epassy Mboka (Cameroon)
- Snapshot: 19 m to goal, nearest opponent 2.2 m, 1 opponents within 5 m
- Probabilities: Pass 0.369, Block 0.349, Goal Keeper 0.258, Ball Recovery 0.007; p(actual) = 0.258
- R0: **Pass**, R1: **Goal Keeper** (score ratio 5.22)

**new error by R1: no such row.**

**both wrong** (n = 1,898; pattern = 496) - Germany Women's v France Women's, period 1, row 288619, match 3845507
- History: Pass > Carry > Pass > Carry > Pass
- Now: 42:32 Pass - Eve Perisset (France Women's) [Incomplete, High Pass, Right Foot]. Next: 42:37 Goal Keeper - Merle Frohms (Germany Women's)
- Snapshot: 75 m to goal, nearest opponent 7.0 m, 0 opponents within 5 m
- Probabilities: Carry 0.737, Pass 0.120, Pressure 0.078, Ball Recovery 0.017; p(actual) = 0.004
- R0: **Carry**, R1: **Carry** (no switch)

## Foul Committed

**corrected by R1** (n = 627; pattern = 310) - Belgium v Morocco, period 2, row 338378, match 3857283
- History: Pass > Pressure > Pass > Pressure > Carry
- Now: 85:25 Carry - Romelu Lukaku Menama (Belgium). Next: 85:25 Foul Committed - Jawad El Yamiq (Morocco)
- Snapshot: 40 m to goal, nearest opponent 1.1 m, 1 opponents within 5 m
- Probabilities: Pass 0.481, Foul Committed 0.152, Pressure 0.133, Miscontrol 0.095; p(actual) = 0.152
- R0: **Pass**, R1: **Foul Committed** (score ratio 1.73)

**new error by R1: no such row.**

**both wrong** (n = 5,773; pattern = 1,238) - FC Köln v Bayer Leverkusen, period 2, row 517321, match 3895258
- History: Pass > Carry > Pass > Carry > Pressure
- Now: 73:34 Pressure - Linton Maina (FC Köln). Next: 73:35 Foul Committed - Linton Maina (FC Köln)
- Snapshot: 59 m to goal, nearest opponent 1.9 m, 1 opponents within 5 m
- Probabilities: Pass 0.765, Pressure 0.066, Dribble 0.054, Foul Committed 0.047; p(actual) = 0.047
- R0: **Pass**, R1: **Pass** (no switch)

## 50/50

**corrected by R1** (n = 25; pattern = 9) - Netherlands Women's v South Africa Women's, period 1, row 536896, match 3901796
- History: Pass > Carry > Pass > Carry > Miscontrol
- Now: 03:24 Miscontrol - Dominique Johanna Anna Petrone Janssen (Netherlands Women's). Next: 03:25 50/50 - Dominique Johanna Anna Petrone Janssen (Netherlands Women's)
- Snapshot: 54 m to goal, nearest opponent 4.7 m, 1 opponents within 5 m
- Probabilities: Pressure 0.374, Pass 0.335, Ball Recovery 0.201, 50/50 0.061; p(actual) = 0.061
- R0: **Pressure**, R1: **50/50** (score ratio 1.57)

**new error by R1: no such row.**

**both wrong** (n = 534; pattern = 54) - Paris Saint-Germain v Lyon, period 1, row 156802, match 3802752
- History: Carry > Pass > Carry > Pass > Ball Recovery
- Now: 04:21 Ball Recovery - Malo Gusto (Lyon). Next: 04:24 50/50 - Ángel Fabián Di María Hernández (Paris Saint-Germain)
- Snapshot: 93 m to goal, nearest opponent 2.4 m, 1 opponents within 5 m
- Probabilities: Carry 0.803, Pass 0.069, Ball Recovery 0.056, Pressure 0.045; p(actual) = 0.002
- R0: **Carry**, R1: **Carry** (no switch)
