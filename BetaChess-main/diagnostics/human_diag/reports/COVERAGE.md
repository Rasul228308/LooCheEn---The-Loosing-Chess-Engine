# Diagnostics coverage matrix

Checkpoints: iter235 (baseline), iter1, iter2, iter3.
Labels: PASS = measured and consistent; WARN = measured with a known issue;
FAIL = measurement could not run; NOT COLLECTED = no live record exists.

| Item | Status | Note |
|---|---|---|
| A. Integrity: hashes, encoding version, config, manifests | PASS | all four 11,053,775 B, encoding_version 1, 2,748,385 params; hashes in A_integrity.json |
| A. val split identity | WARN | row split at 3,286,819; 1 game straddles, so effectively game-level except one |
| A. resume events | WARN | `[Crash] Failed to restore cuda RNG: expected a torch.ByteTensor, but got list` (2x); CPU/NumPy/Python restore fine |
| A. offending batches 5,170 / 8,101 | PASS (reconstructed) | sampler order reproduced; 2 K-promotions at 5,170, 0 at 8,101; p_played normal (mean 0.48) |
| A. near-zero-probability targets | PASS (reconstructed) | frac p<1e-8 = 0.0 at both steps; earlier 5e-21 figure was an invalid HWC probe |
| B. loss components, LR, grad norm, throughput, VRAM | PASS | B_telemetry.json |
| B. clip fraction, AMP-skipped steps, per-step scaler, RssAnon/RssFile, per-step VRAM/swap | NOT COLLECTED | not logged live; only iteration means exist |
| C. accuracy (4 sets, 4 checkpoints, groups, king, value) | PASS | C_accuracy.md; 16/16 runs |
| C. legal mass | WARN | 0.996 -> 0.802 across iterations; zero gradient on illegal logits by construction |
| C. king-promotion probability | PASS | iter235 mean 1.07e-15 -> iter3 1.03e-01, top1 0 -> 0.651 |
| D. gradients per layer/head, trunk cosine | PASS | D_gradients.json; moves-left head has no gradient (NaN target) |
| E. weights: deltas, cosines, BN drift, king rows, lockstep | PASS | E_weights.json; 8 lockstep tensors identical across all checkpoints |
| F. activations, dead channels, SE saturation, PR | PASS | F_activations.json; 20,000 rows, 79 batches, conv dead fraction 0.000 |
| G. oracle e3c6 + e3Nc6 (evaluation only) | PASS | 8,296 positions, depth-stratified; exact labels, reconstructed probes; no clock/history |
| H. frozen 120-position search suite | PASS | fixed in c12275e; results at reports/search/*.json |
| I. exposure | PASS | I_exposure.json; 3 passes per train row, val never trained |
| J. this matrix | PASS | - |
