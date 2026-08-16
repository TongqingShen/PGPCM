# Reproducible workflow

1. Prepare training and baseline tables plus historical/future manifests.
2. Run `validate-data` before any computation.
3. Run `tune` when reproducing model selection, or use the documented paper configuration.
4. Run `train-cv` to generate fold metrics, OOF predictions, the training record, and a local checkpoint.
5. Run `invert-history` for backward reconstruction from a known terminal stock state.
6. Run `project-future` for recursive annual future emissions and stocks.
7. Run `counterfactual` to calculate the eight combinations of varying/fixed MAT, AP, and ALT.
8. Run `decompose` to derive main effects, two-way interactions, the three-way interaction, and total change.

Long computations should be launched in a user-visible terminal. Keep the generated configuration record and metrics with scientific outputs, but do not commit private data or fitted checkpoints to a public repository.
