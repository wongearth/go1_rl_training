[INFO] Loaded 100 total episodes from data/results_velocity_CL_drift_k0.csv
[INFO] Absolute error metrics (cm/deg) are calculated across ALL episodes.
[INFO] Percentage metrics calculated across 82 valid episodes (Excluded cmd_dist < 0.2m or cmd_yaw < 30deg)

=== Target Time (tg) Absolute & Percentage Errors ===
metric                   mean   median      std      p90      max
-----------------------------------------------------------------
dist err (cm)            0.85     0.57     0.80     1.80     4.44
|x| err (cm)             0.56     0.31     0.68     1.20     3.65
|y| err (cm)             0.52     0.33     0.57     1.13     3.03
|yaw| err (deg)          0.34     0.33     0.22     0.65     0.95
dist err (%)             1.13     0.98     0.82     2.01     4.10
yaw err (%)              0.40     0.34     0.27     0.73     1.64
lin vel (cm/s)          37.27    32.83    19.90    66.79    90.89
|yaw| vel (deg/s)       14.62     9.67    15.34    36.41    74.78

=== Post-Arrival (+1s) Absolute & Percentage Errors ===
metric                   mean   median      std      p90      max
-----------------------------------------------------------------
dist err (cm)            1.89     1.59     1.18     3.75     4.64
|x| err (cm)             1.03     0.80     0.81     2.07     4.09
|y| err (cm)             1.44     1.27     1.10     2.98     4.26
|yaw| err (deg)          1.24     1.24     0.62     1.95     3.08
dist err (%)             2.48     2.53     1.61     4.79     7.64
yaw err (%)              1.46     1.17     1.04     2.78     5.19
lin vel (cm/s)           2.69     1.83     2.70     6.98     9.42
|yaw| vel (deg/s)        1.05     0.81     1.07     2.34     5.16


[INFO] Loaded 100 total episodes from data/results_p2pt_drift_k0.csv
[INFO] Absolute error metrics (cm/deg) are calculated across ALL episodes.
[INFO] Percentage metrics calculated across 82 valid episodes (Excluded cmd_dist < 0.2m or cmd_yaw < 30deg)

=== Target Time (tg) Absolute & Percentage Errors ===
metric                   mean   median      std      p90      max
-----------------------------------------------------------------
dist err (cm)            2.00     1.77     1.17     2.99     7.37
|x| err (cm)             1.46     1.29     1.10     2.71     5.84
|y| err (cm)             1.15     0.99     0.85     2.28     4.52
|yaw| err (deg)          0.83     0.82     0.47     1.33     3.19
dist err (%)             2.78     2.03     2.38     6.23    12.51
yaw err (%)              0.89     0.78     0.51     1.58     2.30
lin vel (cm/s)           2.08     1.84     1.50     3.89    10.04
|yaw| vel (deg/s)        1.55     1.18     1.48     3.14     7.35

=== Post-Arrival (+1s) Absolute & Percentage Errors ===
metric                   mean   median      std      p90      max
-----------------------------------------------------------------
dist err (cm)            1.77     1.59     1.16     2.39     7.84
|x| err (cm)             1.35     1.31     0.97     1.99     6.14
|y| err (cm)             0.94     0.77     0.90     1.88     4.88
|yaw| err (deg)          1.01     0.97     0.42     1.51     2.49
dist err (%)             2.46     1.67     2.45     3.94    13.37
yaw err (%)              1.11     0.99     0.58     1.82     2.73
lin vel (cm/s)           0.63     0.56     0.42     1.13     2.69
|yaw| vel (deg/s)        0.81     0.59     0.75     1.62     5.43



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
