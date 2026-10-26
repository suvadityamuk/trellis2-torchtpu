| run | images | warm median (s) | warm mean (s) | first-seen mean (s) | speedup vs baseline (warm, geomean) | $/asset (warm) | peak mem (GB) |
|---|---|---|---|---|---|---|---|
| a100_upstream | 8 | 30.49 | 44.83 | 74.26 | baseline | 0.0311 | 32.5 |
| a100_port | 8 | 34.98 | 50.72 | 50.75 | 0.88x | 0.0352 | 52.3 |

| stage | a100_upstream warm (s) | a100_port warm (s) |
|---|---|---|
| cond_512 | 0.07 | 0.07 |
| cond_1024 | 0.28 | 0.28 |
| ss_flow | 2.35 | 2.62 |
| ss_decode | 0.01 | 0.01 |
| shape_flow_lr | 3.42 | 3.43 |
| shape_upsample | 0.13 | 0.51 |
| shape_flow_hr | 23.82 | 25.10 |
| tex_flow | 13.62 | 14.35 |
| shape_decode | 0.58 | 2.19 |
| tex_decode | 0.55 | 2.15 |
