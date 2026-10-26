| run | images | warm median (s) | warm mean (s) | first-seen mean (s) | speedup vs baseline (warm, geomean) | $/asset (warm) | peak mem (GB) |
|---|---|---|---|---|---|---|---|
| a100_upstream | 8 | 30.49 | 44.83 | 74.26 | baseline | 0.0311 | 32.5 |
| a100_port | 8 | 34.98 | 50.72 | 50.75 | 0.88x | 0.0352 | 52.3 |
| tpu_port | 8 | 68.11 | 84.11 | 672.68 | 0.48x | 0.0631 | 31.2 |

| stage | a100_upstream warm (s) | a100_port warm (s) | tpu_port warm (s) |
|---|---|---|---|
| cond_512 | 0.07 | 0.07 | 0.09 |
| cond_1024 | 0.28 | 0.28 | 0.12 |
| ss_flow | 2.35 | 2.62 | 4.90 |
| ss_decode | 0.01 | 0.01 | 0.02 |
| shape_flow_lr | 3.42 | 3.43 | 5.95 |
| shape_upsample | 0.13 | 0.51 | 1.98 |
| shape_flow_hr | 23.82 | 25.10 | 28.94 |
| tex_flow | 13.62 | 14.35 | 16.53 |
| shape_decode | 0.58 | 2.19 | 9.66 |
| tex_decode | 0.55 | 2.15 | 6.47 |
| offload | 0.00 | 0.00 | 5.24 |
| reload | 0.00 | 0.00 | 4.22 |
