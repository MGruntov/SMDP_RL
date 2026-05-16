# Phase 2 Metrics

Source: runs/plots/phase2_summary.csv

| Mode | Objective | Runs | Env Steps Max | Avg Reward (mean ± std) | Hit Rate (mean ± std) | Avg Option Duration | Rho Mean |
| --- | --- | --- | --- | --- | --- | --- | --- |
| learned_intra | average | 1 | 996426 | -1.1102 ± 0.8316 | 2.709e-4 ± 2.554e-4 | 14.5838 | -1.1125 |
| learned_intra | discounted | 1 | 996404 | -1.1873 ± 0.7100 | 2.961e-4 ± 2.499e-4 | 14.4832 | n/a |
| mdp | average | 1 | 1000000 | -0.2265 ± 0.3173 | 4.290e-4 ± 1.244e-3 | 1.0000 | -0.2223 |
| mdp | discounted | 1 | 1000000 | -0.2790 ± 0.3729 | 4.800e-4 ± 1.431e-3 | 1.0000 | n/a |
| open_loop | average | 1 | 997252 | -1.1543 ± 0.0155 | 1.073e-4 ± 1.353e-4 | 17.2858 | -1.1566 |
| open_loop | discounted | 2 | 997434 | -1.1576 ± 0.0135 | 1.457e-4 ± 1.896e-4 | 17.2802 | n/a |
| stateful | average | 1 | 995162 | -1.1729 ± 0.0236 | 3.014e-4 ± 7.135e-4 | 1.7079 | -1.1743 |
| stateful | discounted | 1 | 995075 | -1.1791 ± 0.0372 | 3.165e-4 ± 7.029e-4 | 1.6073 | n/a |
