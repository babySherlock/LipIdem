# Validation of v0.1.0

- 15 automated tests passed locally under Python 3.9.
- Full default 100-outer-bootstrap synthetic example returned the expected 8-field PC-related synthetic core.
- Repeated synthetic runs return identical coassignment results with the same seed.
- Correlation is independently compared with a direct sum implementation.
- The package builds as a source distribution and a pure-Python wheel.
- No clinical data are required or included. Synthetic examples are not evidence of predictive or clinical performance.

The research cohort's 17-field result is not hard-coded. This distributable uses the reference lambda=2 by default; the original discovery-only parameter tuning and clinical/WGCNA benchmarks are separate analyses.
