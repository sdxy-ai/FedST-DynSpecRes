# FedST-DynSpecRes reference implementation

The package provides the two-block Chebyshev STGCN with static and traffic-conditioned rank-2 spatial residuals, plus the wide LayerNorm variant. Optimizer state and each client's spectral residuals and gates remain local. `public_state` and `weighted_average` implement sample-weighted sharing.

Run `python -B smoke_test.py` using an environment with PyTorch. The smoke test works offline with synthetic tensors. Inputs are `[batch, 1, sensors, 12]`; provide the fixed negative symmetrically normalized adjacency for each local graph. Predictions are `[batch, sensors, 12]`. Use chronological TRAIN-only normalization and preserve 24-step window boundaries. The three-day Cycle policy uses the static residual for history shorter than 2,016 steps. Wide FedBN keeps channel LayerNorm affine parameters private.

For the replication use persistent Adam (learning rate 0.003, weight decay 0.0001), L1, 50 rounds, two local epochs and logical batch 1,024. The wide backbone uses microbatch 128. Keep the private regularization and paired shuffle in `src/federation.py`. Freeze checkpoints using equal-client DEV MAE. Preserve historical selection rules when quoting frozen historical results.
