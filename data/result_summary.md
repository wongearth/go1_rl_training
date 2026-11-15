[INFO] Loaded 100 total episodes from data/results_velocity_CL_drift_k0.csv
[INFO] Analyzed 95 valid episodes (Excluded cmd_dist < 0.1m or cmd_yaw < 10deg)

=== Target Time (tg) Absolute & Percentage Errors ===
metric                   mean   median      std      p90      max
-----------------------------------------------------------------
dist err (cm)            0.89     0.59     0.81     1.80     4.44
dist err (%)             1.08     0.91     0.87     1.97     4.20
yaw err (%)              0.48     0.38     0.42     0.89     2.75
|x| err (cm)             0.58     0.32     0.69     1.25     3.65
|y| err (cm)             0.54     0.36     0.58     1.14     3.03
|yaw| err (deg)          0.35     0.34     0.22     0.65     0.95
lin vel (cm/s)          37.28    32.80    20.17    69.07    90.89
|yaw| vel (deg/s)       15.12    10.32    15.57    36.68    74.78

=== Post-Arrival (+1s) Absolute & Percentage Errors ===
metric                   mean   median      std      p90      max
-----------------------------------------------------------------
dist err (cm)            1.87     1.46     1.18     3.64     4.64
dist err (%)             2.47     2.39     1.86     4.63    12.19
yaw err (%)              2.19     1.28     2.47     5.16    14.64
|x| err (cm)             1.01     0.76     0.81     2.05     4.09
|y| err (cm)             1.41     1.20     1.10     3.01     4.26
|yaw| err (deg)          1.26     1.28     0.62     1.96     3.08
lin vel (cm/s)           2.74     1.93     2.70     7.12     9.42
|yaw| vel (deg/s)        1.07     0.82     1.08     2.50     5.16


[INFO] Loaded 100 total episodes from data/results_p2pt_drift_k0.csv
[INFO] Analyzed 95 valid episodes (Excluded cmd_dist < 0.1m or cmd_yaw < 10deg)

=== Target Time (tg) Absolute & Percentage Errors ===
metric                   mean   median      std      p90      max
-----------------------------------------------------------------
dist err (cm)            2.03     1.77     1.19     3.02     7.37
dist err (%)             2.98     2.05     3.13     6.28    23.22
yaw err (%)              1.34     0.86     1.64     2.25    10.14
|x| err (cm)             1.48     1.31     1.12     2.71     5.84
|y| err (cm)             1.15     0.97     0.86     2.30     4.52
|yaw| err (deg)          0.83     0.82     0.48     1.35     3.19
lin vel (cm/s)           2.08     1.83     1.53     3.89    10.04
|yaw| vel (deg/s)        1.52     1.07     1.51     3.28     7.35

=== Post-Arrival (+1s) Absolute & Percentage Errors ===
metric                   mean   median      std      p90      max
-----------------------------------------------------------------
dist err (cm)            1.78     1.59     1.17     2.39     7.84
dist err (%)             2.69     1.77     3.24     4.69    23.87
yaw err (%)              1.71     1.10     2.06     2.70    11.21
|x| err (cm)             1.37     1.31     0.99     2.00     6.14
|y| err (cm)             0.93     0.77     0.90     1.85     4.88
|yaw| err (deg)          1.01     0.96     0.43     1.51     2.49
lin vel (cm/s)           0.62     0.56     0.37     1.13     1.72
|yaw| vel (deg/s)        0.79     0.56     0.76     1.51     5.43




--- P2P-T (Proposed) ---
Summary (Dist): Mean   3.0% | Median   2.0% | P90   6.3%
Summary (Yaw) : Mean   1.3% | Median   0.9% | P90   2.2%
(Valid eps: 95)
[DEBUG] Episodes with > 10% distance OR > 10% yaw error:
        -> Episode 6  : Dist Err   3.0% | Yaw Err  10.1%
           [Command] X:  0.84m, Y: -0.46m, Theta:   12.0deg, T_target: 1.60s
           [Errors ] Dist: 2.9cm, Yaw:   1.2deg
        -> Episode 62 : Dist Err  12.5% | Yaw Err   0.1%
           [Command] X: -0.38m, Y: -0.11m, Theta:   54.7deg, T_target: 3.24s
           [Errors ] Dist: 4.9cm, Yaw:   0.0deg
        -> Episode 88 : Dist Err  23.2% | Yaw Err   2.0%
           [Command] X:  0.19m, Y:  0.11m, Theta:   12.2deg, T_target: 2.56s
           [Errors ] Dist: 5.2cm, Yaw:   0.2deg
