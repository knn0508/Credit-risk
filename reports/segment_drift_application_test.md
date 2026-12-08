# Segment drift - `application_test`

**Status: WATCH** · PSI 0.0526 · batch rows 48,744

| Segment | Training share | Batch share | Batch n | Relative change | Flag |
|---|---|---|---|---|---|
| S1 | 5.16% | 1.68% | 819 | -67% | yes |
| S2 | 25.19% | 26.54% | 12,937 | +5% |  |
| S3 | 19.73% | 24.66% | 12,018 | +25% |  |
| S4 | 42.22% | 39.80% | 19,398 | -6% |  |
| S5 | 0.31% | 0.21% | 100 | -34% | yes |
| S6 | 7.39% | 7.12% | 3,472 | -4% |  |

Rules: PSI 0.1 watch, 0.25 alert. A segment is flagged when its share moves by 25% or more and by more than chance.

Empty input cells: batch 10.3%, training 11.6%.

A shift means the kind of applications changed. It does not show that the model got worse, and it never changes a decision on any application.
