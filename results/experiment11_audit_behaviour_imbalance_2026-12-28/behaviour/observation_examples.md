# Observation-level examples (deterministic selection; see the script docstring for the rules)

### C1 correct_frequent - row 583117 (median p_true among 222734 correct Pass rows)
match 3930175, period 1, event `44d21d8c-e0de-4b59-995e-155fce851852` (index 1107), fold 4
- history (oldest first): Pass > Pass > Carry > Pass > **Carry** -> actual next **Pass**
- S-GEO: actor_x=2.54, actor_y=17.76, actor_distance_to_goal=103.74, nearest_opponent_distance=7.55, opponents_within_5m=0.00, teammates_within_5m=0.00, visible_opponent_count=5.00, visible_teammate_count=8.00
- T: t_tau_s=1894.33, t_gap_lag1_s=0.73, t_gap_lag2_s=0.24, t_in_stoppage=0.00
- XGB|H5+S+T: predicted **Pass**, p(actual) = 0.8112, NLL = 0.209; full distribution: Pass 0.811, Pressure 0.185, Miscontrol 0.001, Foul Committed 0.001, Dribble 0.001, Shot 0.000, Block 0.000, Dispossessed 0.000, Ball Recovery 0.000, Interception 0.000, Clearance 0.000, Carry 0.000, 50/50 0.000, Duel 0.000, Goal Keeper 0.000

### C1 correct_frequent - row 562499 (median p_true among 221632 correct Carry rows)
match 3930161, period 1, event `b7f370e3-28b3-46dc-b416-6ae295836955` (index 880), fold 1
- history (oldest first): Pass > Carry > Pass > Carry > **Pass** -> actual next **Carry**
- S-GEO: actor_x=79.71, actor_y=50.57, actor_distance_to_goal=30.24, nearest_opponent_distance=2.57, opponents_within_5m=1.00, teammates_within_5m=0.00, visible_opponent_count=10.00, visible_teammate_count=8.00
- T: t_tau_s=1509.96, t_gap_lag1_s=2.27, t_gap_lag2_s=1.20, t_in_stoppage=0.00
- XGB|H5+S+T: predicted **Carry**, p(actual) = 0.7666, NLL = 0.266; full distribution: Carry 0.767, Pass 0.095, Pressure 0.059, Interception 0.023, Clearance 0.016, Block 0.010, Ball Recovery 0.009, Duel 0.009, Shot 0.007, Goal Keeper 0.003, Miscontrol 0.002, Foul Committed 0.001, Dribble 0.000, Dispossessed 0.000, 50/50 0.000

### C1 correct_frequent - row 496753 (median p_true among 11064 correct Pressure rows)
match 3895180, period 2, event `1bab0e04-26bc-498b-8c37-bc71197ccac6` (index 2200), fold 2
- history (oldest first): Pass > Carry > Miscontrol > Ball Recovery > **Carry** -> actual next **Pressure**
- S-GEO: actor_x=21.26, actor_y=30.68, actor_distance_to_goal=83.80, nearest_opponent_distance=1.10, opponents_within_5m=1.00, teammates_within_5m=1.00, visible_opponent_count=9.00, visible_teammate_count=10.00
- T: t_tau_s=23.43, t_gap_lag1_s=0.00, t_gap_lag2_s=0.52, t_in_stoppage=0.00
- XGB|H5+S+T: predicted **Pressure**, p(actual) = 0.4916, NLL = 0.710; full distribution: Pressure 0.492, Pass 0.411, Dribble 0.050, Foul Committed 0.024, Miscontrol 0.009, Dispossessed 0.008, Shot 0.003, Block 0.002, Ball Recovery 0.001, Interception 0.001, Clearance 0.000, Duel 0.000, Goal Keeper 0.000, Carry 0.000, 50/50 0.000

### C2 correct_infrequent - row 668420 (median p_true among 7526 correct Ball Recovery rows)
match 3998851, period 1, event `69287372-4d82-4611-a531-83f8989f760a` (index 524), fold 2
- history (oldest first): Carry > Pressure > Pass > Interception > **Pressure** -> actual next **Ball Recovery**
- S-GEO: actor_x=43.14, actor_y=32.81, actor_distance_to_goal=61.87, nearest_opponent_distance=1.02, opponents_within_5m=1.00, teammates_within_5m=1.00, visible_opponent_count=10.00, visible_teammate_count=8.00
- T: t_tau_s=831.59, t_gap_lag1_s=4.29, t_gap_lag2_s=1.30, t_in_stoppage=0.00
- XGB|H5+S+T: predicted **Ball Recovery**, p(actual) = 0.4032, NLL = 0.908; full distribution: Ball Recovery 0.403, Pass 0.335, Foul Committed 0.075, Carry 0.069, Pressure 0.059, Miscontrol 0.018, Dispossessed 0.015, Dribble 0.011, Duel 0.004, Clearance 0.004, 50/50 0.002, Interception 0.002, Block 0.002, Shot 0.001, Goal Keeper 0.000

### C2 correct_infrequent - row 632316 (median p_true among 3369 correct Clearance rows)
match 3942227, period 2, event `d6305e85-a3d2-4389-acb3-ca9cc2c87bbf` (index 2539), fold 1
- history (oldest first): Pressure > Pass > Carry > Pass > **Duel** -> actual next **Clearance**
- S-GEO: actor_x=98.35, actor_y=47.52, actor_distance_to_goal=15.06, nearest_opponent_distance=0.86, opponents_within_5m=2.00, teammates_within_5m=0.00, visible_opponent_count=9.00, visible_teammate_count=9.00
- T: t_tau_s=885.20, t_gap_lag1_s=2.27, t_gap_lag2_s=0.82, t_in_stoppage=0.00
- XGB|H5+S+T: predicted **Clearance**, p(actual) = 0.9398, NLL = 0.062; full distribution: Clearance 0.940, Pass 0.049, Ball Recovery 0.002, Block 0.002, Shot 0.002, Pressure 0.001, Miscontrol 0.001, Interception 0.001, Goal Keeper 0.001, Duel 0.001, Carry 0.001, Foul Committed 0.000, Dispossessed 0.000, Dribble 0.000, 50/50 0.000

### C2 correct_infrequent - row 45581 (median p_true among 107 correct Dribble rows)
match 3773625, period 1, event `2164ed75-b180-4dfa-a716-1bb1adfc6d61` (index 893), fold 4
- history (oldest first): Pass > Miscontrol > Pressure > Ball Recovery > **Carry** -> actual next **Dribble**
- S-GEO: actor_x=24.94, actor_y=38.84, actor_distance_to_goal=80.21, nearest_opponent_distance=1.19, opponents_within_5m=2.00, teammates_within_5m=3.00, visible_opponent_count=8.00, visible_teammate_count=10.00
- T: t_tau_s=1065.16, t_gap_lag1_s=0.00, t_gap_lag2_s=0.03, t_in_stoppage=0.00
- XGB|H5+S+T: predicted **Dribble**, p(actual) = 0.3385, NLL = 1.083; full distribution: Dribble 0.338, Pass 0.293, Pressure 0.135, Foul Committed 0.102, Dispossessed 0.096, Miscontrol 0.030, Shot 0.001, Block 0.001, Ball Recovery 0.001, Interception 0.000, Duel 0.000, Clearance 0.000, Goal Keeper 0.000, 50/50 0.000, Carry 0.000

### C2 correct_infrequent - row 290791 (median p_true among 2112 correct Shot rows)
match 3857254, period 1, event `28bb208f-ca48-4ce6-ae6a-98d76c64d8aa` (index 1676), fold 4
- history (oldest first): Shot > Goal Keeper > Pass > Goal Keeper > **Ball Recovery** -> actual next **Shot**
- S-GEO: actor_x=89.25, actor_y=36.04, actor_distance_to_goal=15.88, nearest_opponent_distance=3.06, opponents_within_5m=2.00, teammates_within_5m=0.00, visible_opponent_count=11.00, visible_teammate_count=6.00
- T: t_tau_s=2567.48, t_gap_lag1_s=0.95, t_gap_lag2_s=2.70, t_in_stoppage=0.00
- XGB|H5+S+T: predicted **Shot**, p(actual) = 0.6130, NLL = 0.489; full distribution: Shot 0.613, Carry 0.233, Pressure 0.044, Ball Recovery 0.040, Pass 0.030, Clearance 0.025, Duel 0.009, 50/50 0.003, Foul Committed 0.001, Block 0.001, Goal Keeper 0.001, Interception 0.000, Miscontrol 0.000, Dribble 0.000, Dispossessed 0.000

### C2 correct_infrequent - row 120675 (median p_true among 154 correct Miscontrol rows)
match 3788776, period 1, event `022d0784-d261-453c-8330-89426aa5655c` (index 850), fold 4
- history (oldest first): Pass > Duel > Pass > Pressure > **Carry** -> actual next **Miscontrol**
- S-GEO: actor_x=96.25, actor_y=36.04, actor_distance_to_goal=8.98, nearest_opponent_distance=2.25, opponents_within_5m=3.00, teammates_within_5m=1.00, visible_opponent_count=9.00, visible_teammate_count=7.00
- T: t_tau_s=1712.96, t_gap_lag1_s=0.10, t_gap_lag2_s=1.29, t_in_stoppage=0.00
- XGB|H5+S+T: predicted **Miscontrol**, p(actual) = 0.3979, NLL = 0.922; full distribution: Miscontrol 0.398, Pass 0.165, Shot 0.152, Dribble 0.095, Pressure 0.080, Dispossessed 0.073, Foul Committed 0.018, Clearance 0.016, Block 0.002, Ball Recovery 0.000, Interception 0.000, Goal Keeper 0.000, Duel 0.000, Carry 0.000, 50/50 0.000

### C2 correct_infrequent - row 74499 (median p_true among 44 correct Dispossessed rows)
match 3788746, period 2, event `9062b2fd-d5e2-44dd-9f86-fee58b77463c` (index 3912), fold 4
- history (oldest first): Carry > Pass > Carry > Pressure > **Pressure** -> actual next **Dispossessed**
- S-GEO: actor_x=4.29, actor_y=0.85, actor_distance_to_goal=106.03, nearest_opponent_distance=1.17, opponents_within_5m=3.00, teammates_within_5m=1.00, visible_opponent_count=7.00, visible_teammate_count=8.00
- T: t_tau_s=2942.32, t_gap_lag1_s=0.55, t_gap_lag2_s=1.73, t_in_stoppage=1.00
- XGB|H5+S+T: predicted **Dispossessed**, p(actual) = 0.3467, NLL = 1.059; full distribution: Dispossessed 0.347, Pass 0.315, Dribble 0.177, Pressure 0.054, Ball Recovery 0.034, Miscontrol 0.026, Carry 0.018, Block 0.012, Foul Committed 0.011, Clearance 0.003, Interception 0.001, Duel 0.001, 50/50 0.001, Shot 0.000, Goal Keeper 0.000

### C2 correct_infrequent - row 440379 (median p_true among 1038 correct Duel rows)
match 3893814, period 1, event `b603507d-96be-42b9-8673-a52b6e1941c2` (index 397), fold 4
- history (oldest first): Pass > Carry > Pressure > Pass > **Pass** -> actual next **Duel**
- S-GEO: actor_x=34.30, actor_y=40.88, actor_distance_to_goal=71.03, nearest_opponent_distance=0.43, opponents_within_5m=2.00, teammates_within_5m=0.00, visible_opponent_count=6.00, visible_teammate_count=6.00
- T: t_tau_s=521.04, t_gap_lag1_s=1.95, t_gap_lag2_s=0.43, t_in_stoppage=0.00
- XGB|H5+S+T: predicted **Duel**, p(actual) = 0.4308, NLL = 0.842; full distribution: Duel 0.431, Carry 0.238, Pass 0.133, Pressure 0.078, Ball Recovery 0.068, Block 0.026, Interception 0.014, Miscontrol 0.004, Foul Committed 0.004, Clearance 0.002, Goal Keeper 0.001, Shot 0.000, 50/50 0.000, Dribble 0.000, Dispossessed 0.000

### C2 correct_infrequent - row 95606 (median p_true among 54 correct Interception rows)
match 3788760, period 2, event `d8de7d94-e112-4408-a006-c911f55cfdc2` (index 2397), fold 4
- history (oldest first): Carry > Pass > Carry > Pass > **Pressure** -> actual next **Interception**
- S-GEO: actor_x=94.67, actor_y=18.61, actor_distance_to_goal=18.53, nearest_opponent_distance=1.28, opponents_within_5m=3.00, teammates_within_5m=0.00, visible_opponent_count=10.00, visible_teammate_count=8.00
- T: t_tau_s=1302.16, t_gap_lag1_s=0.75, t_gap_lag2_s=1.22, t_in_stoppage=0.00
- XGB|H5+S+T: predicted **Interception**, p(actual) = 0.3779, NLL = 0.973; full distribution: Interception 0.378, Pass 0.273, Carry 0.202, Clearance 0.071, Ball Recovery 0.040, Pressure 0.016, Foul Committed 0.008, Goal Keeper 0.004, Miscontrol 0.003, Block 0.002, Dribble 0.001, Dispossessed 0.001, Shot 0.001, Duel 0.001, 50/50 0.000

### C2 correct_infrequent - row 260464 (median p_true among 1624 correct Block rows)
match 3837902, period 2, event `1f0ec79f-56bf-4fb5-b074-038e00152ddd` (index 2154), fold 3
- history (oldest first): Pass > Carry > Pass > Carry > **Shot** -> actual next **Block**
- S-GEO: actor_x=86.80, actor_y=27.96, actor_distance_to_goal=19.17, nearest_opponent_distance=1.75, opponents_within_5m=2.00, teammates_within_5m=0.00, visible_opponent_count=9.00, visible_teammate_count=6.00
- T: t_tau_s=160.83, t_gap_lag1_s=1.07, t_gap_lag2_s=0.72, t_in_stoppage=0.00
- XGB|H5+S+T: predicted **Block**, p(actual) = 0.4395, NLL = 0.822; full distribution: Block 0.440, Goal Keeper 0.287, Pass 0.249, Ball Recovery 0.008, Clearance 0.005, Pressure 0.003, Shot 0.002, Carry 0.001, 50/50 0.001, Foul Committed 0.001, Dribble 0.001, Miscontrol 0.001, Dispossessed 0.001, Interception 0.000, Duel 0.000

### C2 correct_infrequent - row 282609 (median p_true among 224 correct Goal Keeper rows)
match 3844384, period 2, event `940474c3-c654-4438-bc41-3bd652cc1057` (index 2986), fold 3
- history (oldest first): Pass > Ball Recovery > Carry > Pressure > **Shot** -> actual next **Goal Keeper**
- S-GEO: actor_x=77.88, actor_y=45.73, actor_distance_to_goal=29.55, nearest_opponent_distance=3.03, opponents_within_5m=2.00, teammates_within_5m=0.00, visible_opponent_count=7.00, visible_teammate_count=3.00
- T: t_tau_s=2456.88, t_gap_lag1_s=3.17, t_gap_lag2_s=0.55, t_in_stoppage=0.00
- XGB|H5+S+T: predicted **Goal Keeper**, p(actual) = 0.4616, NLL = 0.773; full distribution: Goal Keeper 0.462, Pass 0.412, Block 0.094, Ball Recovery 0.013, Pressure 0.005, Carry 0.004, Clearance 0.003, Shot 0.002, Foul Committed 0.002, Miscontrol 0.001, Interception 0.001, Dispossessed 0.001, Dribble 0.001, 50/50 0.001, Duel 0.001

### C2 correct_infrequent - row 345570 (median p_true among 7 correct Foul Committed rows)
match 3857291, period 1, event `92eceae7-8a3b-40fb-8441-fe46120e6676` (index 1617), fold 0
- history (oldest first): Pressure > Dispossessed > Pressure > Ball Recovery > **Carry** -> actual next **Foul Committed**
- S-GEO: actor_x=28.70, actor_y=38.16, actor_distance_to_goal=76.41, nearest_opponent_distance=0.51, opponents_within_5m=2.00, teammates_within_5m=0.00, visible_opponent_count=8.00, visible_teammate_count=8.00
- T: t_tau_s=2274.29, t_gap_lag1_s=0.00, t_gap_lag2_s=0.55, t_in_stoppage=0.00
- XGB|H5+S+T: predicted **Foul Committed**, p(actual) = 0.2978, NLL = 1.211; full distribution: Foul Committed 0.298, Pass 0.285, Pressure 0.233, Dispossessed 0.088, Dribble 0.079, Miscontrol 0.011, Ball Recovery 0.003, Shot 0.001, Block 0.001, Interception 0.000, Duel 0.000, Clearance 0.000, 50/50 0.000, Goal Keeper 0.000, Carry 0.000

### C3 wrong_pass_carry - row 279113 (true Pressure: median NLL among 70812 rows)
match 3838017, period 1, event `37dcc132-031c-4bb6-af82-4016a9c6663e` (index 966), fold 0
- history (oldest first): Carry > Pass > Carry > Pass > **Carry** -> actual next **Pressure**
- S-GEO: actor_x=21.18, actor_y=53.12, actor_distance_to_goal=85.98, nearest_opponent_distance=5.21, opponents_within_5m=0.00, teammates_within_5m=0.00, visible_opponent_count=9.00, visible_teammate_count=8.00
- T: t_tau_s=1350.23, t_gap_lag1_s=0.71, t_gap_lag2_s=1.73, t_in_stoppage=0.00
- XGB|H5+S+T: predicted **Pass**, p(actual) = 0.1660, NLL = 1.795; full distribution: Pass 0.829, Pressure 0.166, Miscontrol 0.002, Dribble 0.001, Foul Committed 0.000, Block 0.000, Dispossessed 0.000, Shot 0.000, Interception 0.000, Ball Recovery 0.000, Carry 0.000, 50/50 0.000, Clearance 0.000, Duel 0.000, Goal Keeper 0.000

### C3 wrong_pass_carry - row 162381 (true Ball Recovery: median NLL among 17696 rows)
match 3802802, period 1, event `b52f6b88-6660-4218-aede-47d0fb528705` (index 1902), fold 3
- history (oldest first): Carry > Dispossessed > Pressure > Pass > **Interception** -> actual next **Ball Recovery**
- S-GEO: actor_x=6.56, actor_y=13.17, actor_distance_to_goal=100.62, nearest_opponent_distance=1.34, opponents_within_5m=1.00, teammates_within_5m=1.00, visible_opponent_count=6.00, visible_teammate_count=8.00
- T: t_tau_s=2299.28, t_gap_lag1_s=1.14, t_gap_lag2_s=25.13, t_in_stoppage=0.00
- XGB|H5+S+T: predicted **Pass**, p(actual) = 0.1068, NLL = 2.237; full distribution: Pass 0.530, Carry 0.245, Ball Recovery 0.107, Pressure 0.074, Duel 0.014, Block 0.010, Clearance 0.009, Foul Committed 0.004, Miscontrol 0.003, 50/50 0.002, Dispossessed 0.001, Interception 0.001, Shot 0.001, Dribble 0.001, Goal Keeper 0.000

### C3 wrong_pass_carry - row 470489 (true Block: median NLL among 7837 rows)
match 3893833, period 2, event `53a7a7bd-a7be-4a65-87be-4a7b194f438a` (index 2237), fold 1
- history (oldest first): Carry > Pass > Carry > Pressure > **Pass** -> actual next **Block**
- S-GEO: actor_x=83.21, actor_y=63.32, actor_distance_to_goal=36.53, nearest_opponent_distance=2.46, opponents_within_5m=1.00, teammates_within_5m=1.00, visible_opponent_count=7.00, visible_teammate_count=4.00
- T: t_tau_s=1060.01, t_gap_lag1_s=0.11, t_gap_lag2_s=0.31, t_in_stoppage=0.00
- XGB|H5+S+T: predicted **Carry**, p(actual) = 0.0614, NLL = 2.790; full distribution: Carry 0.612, Pass 0.107, Pressure 0.107, Block 0.061, Interception 0.048, Ball Recovery 0.035, Clearance 0.013, Miscontrol 0.005, Foul Committed 0.005, Duel 0.004, Shot 0.001, Goal Keeper 0.001, Dispossessed 0.000, Dribble 0.000, 50/50 0.000

### C3 wrong_pass_carry - row 248509 (true Dribble: median NLL among 7398 rows)
match 3837839, period 1, event `f5f20c73-51dc-41cb-a867-49f1d90d07de` (index 2399), fold 4
- history (oldest first): Carry > Pressure > Dribble > Carry > **Pressure** -> actual next **Dribble**
- S-GEO: actor_x=34.48, actor_y=12.83, actor_distance_to_goal=73.63, nearest_opponent_distance=1.28, opponents_within_5m=1.00, teammates_within_5m=1.00, visible_opponent_count=6.00, visible_teammate_count=6.00
- T: t_tau_s=2736.93, t_gap_lag1_s=0.32, t_gap_lag2_s=0.00, t_in_stoppage=1.00
- XGB|H5+S+T: predicted **Pass**, p(actual) = 0.0978, NLL = 2.325; full distribution: Pass 0.480, Dispossessed 0.190, Pressure 0.128, Dribble 0.098, Foul Committed 0.053, Miscontrol 0.038, Carry 0.006, Shot 0.004, Ball Recovery 0.002, 50/50 0.001, Clearance 0.001, Block 0.001, Interception 0.000, Duel 0.000, Goal Keeper 0.000

### C3 wrong_pass_carry - row 171604 (true Interception: median NLL among 5837 rows)
match 3802839, period 1, event `0dc9f974-3875-472e-a079-d8de7049333d` (index 1430), fold 2
- history (oldest first): Pass > Pressure > Carry > Pass > **Pass** -> actual next **Interception**
- S-GEO: actor_x=70.61, actor_y=14.03, actor_distance_to_goal=39.77, nearest_opponent_distance=2.47, opponents_within_5m=1.00, teammates_within_5m=0.00, visible_opponent_count=9.00, visible_teammate_count=6.00
- T: t_tau_s=1732.32, t_gap_lag1_s=1.52, t_gap_lag2_s=2.92, t_in_stoppage=0.00
- XGB|H5+S+T: predicted **Carry**, p(actual) = 0.0267, NLL = 3.623; full distribution: Carry 0.663, Pass 0.160, Pressure 0.084, Ball Recovery 0.040, Interception 0.027, Block 0.010, Clearance 0.005, Duel 0.004, Miscontrol 0.003, Foul Committed 0.002, Goal Keeper 0.001, Shot 0.001, 50/50 0.000, Dispossessed 0.000, Dribble 0.000

### C4 wrong_other - row 143587 (pred Pressure / true Pass: median NLL among 8355)
match 3802643, period 1, event `a9f61a51-af05-4c45-aec9-6ac326a0b1c1` (index 863), fold 1
- history (oldest first): Pass > Interception > Carry > Pass > **Carry** -> actual next **Pass**
- S-GEO: actor_x=70.17, actor_y=22.70, actor_distance_to_goal=36.61, nearest_opponent_distance=2.95, opponents_within_5m=1.00, teammates_within_5m=0.00, visible_opponent_count=9.00, visible_teammate_count=8.00
- T: t_tau_s=1080.08, t_gap_lag1_s=0.72, t_gap_lag2_s=3.40, t_in_stoppage=0.00
- XGB|H5+S+T: predicted **Pressure**, p(actual) = 0.3929, NLL = 0.934; full distribution: Pressure 0.539, Pass 0.393, Miscontrol 0.055, Dribble 0.005, Shot 0.002, Block 0.002, Foul Committed 0.002, Dispossessed 0.001, Interception 0.000, Ball Recovery 0.000, Goal Keeper 0.000, Clearance 0.000, 50/50 0.000, Carry 0.000, Duel 0.000

### C4 wrong_other - row 7413 (pred Ball Recovery / true Pass: median NLL among 5381)
match 3773377, period 2, event `df36790f-6525-47e8-95a8-fb99836649e9` (index 3356), fold 4
- history (oldest first): Pass > Carry > Pass > Carry > **Miscontrol** -> actual next **Pass**
- S-GEO: actor_x=35.18, actor_y=16.66, actor_distance_to_goal=71.95, nearest_opponent_distance=5.87, opponents_within_5m=0.00, teammates_within_5m=0.00, visible_opponent_count=9.00, visible_teammate_count=9.00
- T: t_tau_s=2128.50, t_gap_lag1_s=0.04, t_gap_lag2_s=0.76, t_in_stoppage=0.00
- XGB|H5+S+T: predicted **Ball Recovery**, p(actual) = 0.2994, NLL = 1.206; full distribution: Ball Recovery 0.307, Pass 0.299, Pressure 0.289, 50/50 0.078, Duel 0.005, Block 0.004, Foul Committed 0.004, Clearance 0.003, Carry 0.002, Miscontrol 0.002, Interception 0.002, Dribble 0.002, Dispossessed 0.001, Goal Keeper 0.001, Shot 0.000

### C4 wrong_other - row 117719 (pred Ball Recovery / true Pressure: median NLL among 2630)
match 3788773, period 2, event `7c1df24e-46e8-4196-b2fd-59eba8a74bf1` (index 3296), fold 4
- history (oldest first): Pressure > Pass > Pass > Pass > **Clearance** -> actual next **Pressure**
- S-GEO: actor_x=7.00, actor_y=33.06, actor_distance_to_goal=98.00, nearest_opponent_distance=1.93, opponents_within_5m=3.00, teammates_within_5m=2.00, visible_opponent_count=5.00, visible_teammate_count=7.00
- T: t_tau_s=1890.05, t_gap_lag1_s=1.38, t_gap_lag2_s=3.48, t_in_stoppage=0.00
- XGB|H5+S+T: predicted **Ball Recovery**, p(actual) = 0.1563, NLL = 1.856; full distribution: Ball Recovery 0.432, Pass 0.240, Pressure 0.156, Block 0.055, Clearance 0.050, Duel 0.049, Foul Committed 0.007, Goal Keeper 0.003, Miscontrol 0.003, Shot 0.002, Carry 0.001, 50/50 0.001, Interception 0.000, Dribble 0.000, Dispossessed 0.000

### C5 confident_wrong - row 424267 (top confidence among 5755 rows)
match 3893805, period 1, event `902af046-ff3d-4ae5-b188-4fb7a0e2b29b` (index 89), fold 0
- history (oldest first): Foul Committed > Pass > Foul Committed > Pass > **Carry** -> actual next **Pressure**
- S-GEO: actor_x=27.91, actor_y=37.23, actor_distance_to_goal=77.16, nearest_opponent_distance=18.31, opponents_within_5m=0.00, teammates_within_5m=0.00, visible_opponent_count=8.00, visible_teammate_count=7.00
- T: t_tau_s=169.66, t_gap_lag1_s=2.27, t_gap_lag2_s=21.47, t_in_stoppage=0.00
- XGB|H5+S+T: predicted **Pass**, p(actual) = 0.0075, NLL = 4.892; full distribution: Pass 0.991, Pressure 0.008, Miscontrol 0.001, Foul Committed 0.000, Interception 0.000, Dribble 0.000, Shot 0.000, Block 0.000, Dispossessed 0.000, Clearance 0.000, Carry 0.000, Ball Recovery 0.000, Duel 0.000, 50/50 0.000, Goal Keeper 0.000

### C5 confident_wrong - row 377864 (top confidence among 5755 rows)
match 3869321, period 1, event `bf1d27a4-0291-44fb-864c-3507562e6d34` (index 1764), fold 0
- history (oldest first): Carry > Pressure > Foul Committed > Pass > **Carry** -> actual next **Pressure**
- S-GEO: actor_x=35.00, actor_y=37.15, actor_distance_to_goal=70.07, nearest_opponent_distance=16.56, opponents_within_5m=0.00, teammates_within_5m=0.00, visible_opponent_count=10.00, visible_teammate_count=9.00
- T: t_tau_s=2836.96, t_gap_lag1_s=2.21, t_gap_lag2_s=38.85, t_in_stoppage=1.00
- XGB|H5+S+T: predicted **Pass**, p(actual) = 0.0088, NLL = 4.736; full distribution: Pass 0.990, Pressure 0.009, Miscontrol 0.000, Foul Committed 0.000, Dribble 0.000, Interception 0.000, Dispossessed 0.000, Shot 0.000, Block 0.000, Carry 0.000, Clearance 0.000, Duel 0.000, Ball Recovery 0.000, 50/50 0.000, Goal Keeper 0.000

### C5 confident_wrong - row 368637 (top confidence among 5755 rows)
match 3869219, period 2, event `a106335e-61cc-4ffc-ae24-d2aa92c831d2` (index 3275), fold 3
- history (oldest first): Carry > Pass > Carry > Pass > **Carry** -> actual next **Pressure**
- S-GEO: actor_x=20.91, actor_y=36.12, actor_distance_to_goal=84.11, nearest_opponent_distance=20.93, opponents_within_5m=0.00, teammates_within_5m=0.00, visible_opponent_count=2.00, visible_teammate_count=3.00
- T: t_tau_s=2619.01, t_gap_lag1_s=3.13, t_gap_lag2_s=1.93, t_in_stoppage=0.00
- XGB|H5+S+T: predicted **Pass**, p(actual) = 0.0085, NLL = 4.768; full distribution: Pass 0.990, Pressure 0.008, Shot 0.000, Miscontrol 0.000, Dribble 0.000, Foul Committed 0.000, Interception 0.000, Block 0.000, Dispossessed 0.000, Ball Recovery 0.000, Carry 0.000, Clearance 0.000, Duel 0.000, Goal Keeper 0.000, 50/50 0.000

### C5 confident_wrong - row 688304 (median confidence)
match 4020846, period 2, event `85fb2b0c-8f91-4106-86d5-5a63dc8ab2dc` (index 2001), fold 3
- history (oldest first): Pass > Block > Pressure > Pass > **Carry** -> actual next **Pressure**
- S-GEO: actor_x=29.75, actor_y=45.30, actor_distance_to_goal=76.09, nearest_opponent_distance=9.41, opponents_within_5m=0.00, teammates_within_5m=0.00, visible_opponent_count=6.00, visible_teammate_count=7.00
- T: t_tau_s=56.83, t_gap_lag1_s=1.32, t_gap_lag2_s=0.34, t_in_stoppage=0.00
- XGB|H5+S+T: predicted **Pass**, p(actual) = 0.0670, NLL = 2.703; full distribution: Pass 0.930, Pressure 0.067, Miscontrol 0.001, Foul Committed 0.000, Dribble 0.000, Shot 0.000, Block 0.000, Interception 0.000, Dispossessed 0.000, Ball Recovery 0.000, 50/50 0.000, Carry 0.000, Clearance 0.000, Duel 0.000, Goal Keeper 0.000

### C6 low_margin_wrong - row 330491 (median NLL among 9912)
match 3857280, period 1, event `7abf3ce4-aa26-4736-b91e-286ef77b592e` (index 926), fold 2
- history (oldest first): Pressure > Pass > Pass > Pass > **Pass** -> actual next **Pass**
- S-GEO: actor_x=39.64, actor_y=53.89, actor_distance_to_goal=68.32, nearest_opponent_distance=1.53, opponents_within_5m=1.00, teammates_within_5m=0.00, visible_opponent_count=9.00, visible_teammate_count=9.00
- T: t_tau_s=1401.70, t_gap_lag1_s=1.86, t_gap_lag2_s=2.03, t_in_stoppage=0.00
- XGB|H5+S+T: predicted **Carry**, p(actual) = 0.2721, NLL = 1.301; full distribution: Carry 0.276, Pass 0.272, Duel 0.171, Ball Recovery 0.116, Pressure 0.114, Interception 0.021, Block 0.013, Miscontrol 0.005, Foul Committed 0.005, Clearance 0.005, Goal Keeper 0.003, Shot 0.000, Dispossessed 0.000, Dribble 0.000, 50/50 0.000

### C6 low_margin_wrong - row 482701 (NLL nearest the 90th percentile)
match 3895113, period 2, event `6e8b3f21-9b86-4139-b828-650aeebf3090` (index 3633), fold 4
- history (oldest first): Carry > Dribble > Foul Committed > Pass > **Pass** -> actual next **Carry**
- S-GEO: actor_x=12.86, actor_y=19.55, actor_distance_to_goal=93.26, nearest_opponent_distance=32.96, opponents_within_5m=0.00, teammates_within_5m=0.00, visible_opponent_count=10.00, visible_teammate_count=10.00
- T: t_tau_s=2395.70, t_gap_lag1_s=35.75, t_gap_lag2_s=31.04, t_in_stoppage=0.00
- XGB|H5+S+T: predicted **Pass**, p(actual) = 0.0435, NLL = 3.135; full distribution: Pass 0.423, Duel 0.405, Pressure 0.062, Carry 0.043, Clearance 0.027, Ball Recovery 0.015, Foul Committed 0.015, Miscontrol 0.004, Block 0.003, Interception 0.001, Goal Keeper 0.001, Shot 0.000, Dribble 0.000, 50/50 0.000, Dispossessed 0.000

### C7 history (H1 -> H5) - row 263511 (large improvement (99.9 % quantile of d); d = +2.590 nats)
match 3837918, period 2, event `46d9557b-ac53-483b-ba94-cd226c9fd629` (index 3813), fold 3
- history (oldest first): Pressure > Pressure > Shot > Block > **Pass** -> actual next **Goal Keeper**
- S-GEO: actor_x=105.00, actor_y=68.00, actor_distance_to_goal=34.00, nearest_opponent_distance=27.75, opponents_within_5m=0.00, teammates_within_5m=0.00, visible_opponent_count=11.00, visible_teammate_count=8.00
- T: t_tau_s=2787.02, t_gap_lag1_s=97.18, t_gap_lag2_s=0.07, t_in_stoppage=1.00
- XGB|H1: predicted **Carry**, p(actual) = 0.0040, NLL = 5.522; full distribution: Carry 0.661, Pass 0.122, Pressure 0.089, Ball Recovery 0.029, Block 0.024, Duel 0.022, Interception 0.020, Clearance 0.018, Shot 0.005, Goal Keeper 0.004, Foul Committed 0.003, Miscontrol 0.003, Dispossessed 0.000, 50/50 0.000, Dribble 0.000
- XGB|H5: predicted **Carry**, p(actual) = 0.0533, NLL = 2.932; full distribution: Carry 0.358, Clearance 0.168, Pass 0.114, Duel 0.099, Pressure 0.096, Goal Keeper 0.053, Shot 0.044, Ball Recovery 0.029, Block 0.024, Interception 0.009, Miscontrol 0.003, Foul Committed 0.003, 50/50 0.000, Dispossessed 0.000, Dribble 0.000

### C7 history (H1 -> H5) - row 39226 (median d; d = +0.084 nats)
match 3773571, period 2, event `6620311e-acda-400c-b238-0bde45b485ca` (index 2378), fold 4
- history (oldest first): Carry > Dispossessed > Pass > Carry > **Pass** -> actual next **Carry**
- S-GEO: actor_x=55.65, actor_y=7.06, actor_distance_to_goal=56.23, nearest_opponent_distance=10.59, opponents_within_5m=0.00, teammates_within_5m=0.00, visible_opponent_count=9.00, visible_teammate_count=8.00
- T: t_tau_s=497.57, t_gap_lag1_s=1.71, t_gap_lag2_s=2.52, t_in_stoppage=0.00
- XGB|H1: predicted **Carry**, p(actual) = 0.6609, NLL = 0.414; full distribution: Carry 0.661, Pass 0.122, Pressure 0.089, Ball Recovery 0.029, Block 0.024, Duel 0.022, Interception 0.020, Clearance 0.018, Shot 0.005, Goal Keeper 0.004, Foul Committed 0.003, Miscontrol 0.003, 50/50 0.000, Dribble 0.000, Dispossessed 0.000
- XGB|H5: predicted **Carry**, p(actual) = 0.7190, NLL = 0.330; full distribution: Carry 0.719, Pass 0.093, Pressure 0.071, Interception 0.039, Ball Recovery 0.022, Block 0.016, Clearance 0.015, Duel 0.010, Shot 0.005, Miscontrol 0.004, Goal Keeper 0.003, Foul Committed 0.002, Dispossessed 0.000, Dribble 0.000, 50/50 0.000

### C7 history (H1 -> H5) - row 119045 (large deterioration (0.1 % quantile of d); d = -1.701 nats)
match 3788775, period 1, event `2b746d9e-2764-4a8d-8a9d-216d9773c161` (index 1632), fold 3
- history (oldest first): Pass > Carry > Pressure > Pressure > **Pass** -> actual next **Duel**
- S-GEO: actor_x=100.54, actor_y=51.25, actor_distance_to_goal=17.82, nearest_opponent_distance=3.09, opponents_within_5m=1.00, teammates_within_5m=0.00, visible_opponent_count=11.00, visible_teammate_count=6.00
- T: t_tau_s=2847.94, t_gap_lag1_s=0.61, t_gap_lag2_s=1.77, t_in_stoppage=1.00
- XGB|H1: predicted **Carry**, p(actual) = 0.0221, NLL = 3.811; full distribution: Carry 0.661, Pass 0.122, Pressure 0.089, Ball Recovery 0.029, Block 0.024, Duel 0.022, Interception 0.020, Clearance 0.018, Shot 0.005, Goal Keeper 0.004, Foul Committed 0.003, Miscontrol 0.003, Dispossessed 0.000, 50/50 0.000, Dribble 0.000
- XGB|H5: predicted **Carry**, p(actual) = 0.0040, NLL = 5.511; full distribution: Carry 0.555, Pass 0.131, Pressure 0.113, Block 0.090, Ball Recovery 0.045, Interception 0.025, Clearance 0.014, Shot 0.010, Foul Committed 0.006, Miscontrol 0.005, Duel 0.004, Goal Keeper 0.003, 50/50 0.000, Dribble 0.000, Dispossessed 0.000

### C8 spatial (H5 -> H5+S) - row 157521 (large improvement (99.9 % quantile of d); d = +3.471 nats)
match 3802752, period 1, event `f5e3902f-d1c9-4e37-9f16-53052d49bc47` (index 1310), fold 3
- history (oldest first): Pass > Interception > Carry > Pressure > **Foul Committed** -> actual next **Shot**
- S-GEO: actor_x=26.25, actor_y=32.64, actor_distance_to_goal=78.76, nearest_opponent_distance=0.41, opponents_within_5m=2.00, teammates_within_5m=1.00, visible_opponent_count=9.00, visible_teammate_count=9.00
- T: t_tau_s=2034.61, t_gap_lag1_s=2.16, t_gap_lag2_s=1.26, t_in_stoppage=0.00
- XGB|H5: predicted **Pass**, p(actual) = 0.0253, NLL = 3.678; full distribution: Pass 0.887, Carry 0.078, Shot 0.025, Ball Recovery 0.003, Pressure 0.002, Foul Committed 0.001, Block 0.001, Clearance 0.001, Goal Keeper 0.000, Duel 0.000, Miscontrol 0.000, Dribble 0.000, 50/50 0.000, Dispossessed 0.000, Interception 0.000
- XGB|H5+S: predicted **Shot**, p(actual) = 0.8128, NLL = 0.207; full distribution: Shot 0.813, Pass 0.113, Carry 0.055, Ball Recovery 0.006, Pressure 0.003, Foul Committed 0.003, Block 0.002, Dispossessed 0.001, Duel 0.001, 50/50 0.001, Clearance 0.001, Goal Keeper 0.001, Interception 0.001, Miscontrol 0.001, Dribble 0.000

### C8 spatial (H5 -> H5+S) - row 621387 (median d; d = +0.091 nats)
match 3941018, period 2, event `bedb88a8-6585-4b06-a264-968504aa0295` (index 3555), fold 2
- history (oldest first): Carry > Pass > Pass > Pass > **Carry** -> actual next **Pass**
- S-GEO: actor_x=9.89, actor_y=35.61, actor_distance_to_goal=95.13, nearest_opponent_distance=9.84, opponents_within_5m=0.00, teammates_within_5m=0.00, visible_opponent_count=5.00, visible_teammate_count=7.00
- T: t_tau_s=2364.23, t_gap_lag1_s=2.73, t_gap_lag2_s=1.24, t_in_stoppage=0.00
- XGB|H5: predicted **Pass**, p(actual) = 0.7479, NLL = 0.290; full distribution: Pass 0.748, Pressure 0.216, Miscontrol 0.020, Dribble 0.005, Shot 0.005, Dispossessed 0.002, Block 0.001, Foul Committed 0.001, Interception 0.001, Ball Recovery 0.000, Clearance 0.000, Duel 0.000, Carry 0.000, Goal Keeper 0.000, 50/50 0.000
- XGB|H5+S: predicted **Pass**, p(actual) = 0.8191, NLL = 0.200; full distribution: Pass 0.819, Pressure 0.179, Miscontrol 0.000, Foul Committed 0.000, Block 0.000, Dribble 0.000, Shot 0.000, Interception 0.000, Ball Recovery 0.000, Dispossessed 0.000, Carry 0.000, Clearance 0.000, Duel 0.000, Goal Keeper 0.000, 50/50 0.000

### C8 spatial (H5 -> H5+S) - row 661065 (large deterioration (0.1 % quantile of d); d = -2.242 nats)
match 3998846, period 1, event `631b2cba-ecd1-4ee2-b533-a9d9d3350266` (index 1474), fold 3
- history (oldest first): Pass > Pressure > Carry > Foul Committed > **Pass** -> actual next **Carry**
- S-GEO: actor_x=50.75, actor_y=54.48, actor_distance_to_goal=57.99, nearest_opponent_distance=9.19, opponents_within_5m=0.00, teammates_within_5m=0.00, visible_opponent_count=10.00, visible_teammate_count=9.00
- T: t_tau_s=2811.64, t_gap_lag1_s=38.64, t_gap_lag2_s=0.36, t_in_stoppage=1.00
- XGB|H5: predicted **Carry**, p(actual) = 0.5128, NLL = 0.668; full distribution: Carry 0.513, Pass 0.168, Clearance 0.110, Duel 0.075, Pressure 0.040, Goal Keeper 0.030, Shot 0.025, Ball Recovery 0.013, Block 0.010, Foul Committed 0.008, Interception 0.005, Miscontrol 0.003, 50/50 0.000, Dispossessed 0.000, Dribble 0.000
- XGB|H5+S: predicted **Duel**, p(actual) = 0.0544, NLL = 2.911; full distribution: Duel 0.554, Pass 0.236, Carry 0.054, Pressure 0.045, Clearance 0.043, Ball Recovery 0.027, Foul Committed 0.015, Goal Keeper 0.010, Block 0.004, Interception 0.004, Shot 0.004, Miscontrol 0.004, Dribble 0.000, Dispossessed 0.000, 50/50 0.000

### C9 temporal (H5+S -> H5+S+T) - row 240170 (large improvement (99.9 % quantile of d); d = +1.300 nats)
match 3837752, period 1, event `ec6e47a0-6bd9-40a7-98f5-0bd8aca9a00f` (index 673), fold 0
- history (oldest first): Carry > Pass > Pass > Carry > **Foul Committed** -> actual next **Shot**
- S-GEO: actor_x=16.36, actor_y=53.89, actor_distance_to_goal=90.84, nearest_opponent_distance=7.83, opponents_within_5m=0.00, teammates_within_5m=0.00, visible_opponent_count=5.00, visible_teammate_count=7.00
- T: t_tau_s=986.59, t_gap_lag1_s=0.22, t_gap_lag2_s=2.80, t_in_stoppage=0.00
- XGB|H5+S: predicted **Pass**, p(actual) = 0.0083, NLL = 4.793; full distribution: Pass 0.833, Carry 0.135, Pressure 0.009, Shot 0.008, Miscontrol 0.005, Ball Recovery 0.003, Clearance 0.001, Duel 0.001, Dribble 0.001, Foul Committed 0.001, Dispossessed 0.001, Interception 0.001, Block 0.000, Goal Keeper 0.000, 50/50 0.000
- XGB|H5+S+T: predicted **Pass**, p(actual) = 0.0304, NLL = 3.493; full distribution: Pass 0.812, Carry 0.129, Shot 0.030, Pressure 0.011, Ball Recovery 0.008, Miscontrol 0.004, Dribble 0.001, Foul Committed 0.001, Clearance 0.001, Interception 0.001, Duel 0.001, Block 0.001, Dispossessed 0.000, 50/50 0.000, Goal Keeper 0.000

### C9 temporal (H5+S -> H5+S+T) - row 351864 (median d; d = +0.002 nats)
match 3857298, period 1, event `8cc63e94-6523-4798-a90e-0eb939cf5fec` (index 915), fold 1
- history (oldest first): Carry > Pass > Carry > Pass > **Carry** -> actual next **Pass**
- S-GEO: actor_x=49.70, actor_y=22.61, actor_distance_to_goal=56.46, nearest_opponent_distance=6.50, opponents_within_5m=0.00, teammates_within_5m=0.00, visible_opponent_count=7.00, visible_teammate_count=7.00
- T: t_tau_s=1136.55, t_gap_lag1_s=0.99, t_gap_lag2_s=2.15, t_in_stoppage=0.00
- XGB|H5+S: predicted **Pass**, p(actual) = 0.8999, NLL = 0.106; full distribution: Pass 0.900, Pressure 0.097, Miscontrol 0.001, Block 0.000, Dribble 0.000, Shot 0.000, Foul Committed 0.000, Dispossessed 0.000, Interception 0.000, Ball Recovery 0.000, Duel 0.000, Carry 0.000, Clearance 0.000, Goal Keeper 0.000, 50/50 0.000
- XGB|H5+S+T: predicted **Pass**, p(actual) = 0.9019, NLL = 0.103; full distribution: Pass 0.902, Pressure 0.095, Miscontrol 0.001, Dribble 0.001, Dispossessed 0.000, Shot 0.000, Foul Committed 0.000, Block 0.000, Interception 0.000, Carry 0.000, Ball Recovery 0.000, Duel 0.000, 50/50 0.000, Goal Keeper 0.000, Clearance 0.000

### C9 temporal (H5+S -> H5+S+T) - row 283782 (large deterioration (0.1 % quantile of d); d = -0.905 nats)
match 3844385, period 1, event `b4559f5c-b920-48b0-af5a-420ef577ea69` (index 528), fold 3
- history (oldest first): Carry > Pressure > Pass > Pass > **Pass** -> actual next **Block**
- S-GEO: actor_x=103.34, actor_y=29.75, actor_distance_to_goal=4.56, nearest_opponent_distance=0.72, opponents_within_5m=5.00, teammates_within_5m=1.00, visible_opponent_count=11.00, visible_teammate_count=5.00
- T: t_tau_s=807.25, t_gap_lag1_s=1.51, t_gap_lag2_s=30.37, t_in_stoppage=0.00
- XGB|H5+S: predicted **Duel**, p(actual) = 0.0821, NLL = 2.500; full distribution: Duel 0.523, Block 0.082, Carry 0.079, Clearance 0.071, Shot 0.068, Pressure 0.062, Ball Recovery 0.051, Pass 0.038, Goal Keeper 0.010, Interception 0.007, Foul Committed 0.004, Miscontrol 0.004, 50/50 0.000, Dispossessed 0.000, Dribble 0.000
- XGB|H5+S+T: predicted **Duel**, p(actual) = 0.0332, NLL = 3.405; full distribution: Duel 0.585, Shot 0.110, Clearance 0.097, Pressure 0.048, Carry 0.040, Ball Recovery 0.034, Pass 0.034, Block 0.033, Goal Keeper 0.009, Interception 0.005, Miscontrol 0.003, Foul Committed 0.003, 50/50 0.000, Dispossessed 0.000, Dribble 0.000
