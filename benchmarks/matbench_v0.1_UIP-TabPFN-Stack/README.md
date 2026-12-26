# UIP-TabPFN-Stack on matbench_jdft2d

Two pipelines on the same features, averaged 50/50 with weights fixed in advance.

- **Pipeline 1 (UIP-TabPFN):** frozen embeddings from three pretrained universal interatomic potentials (MACE-MP-0 medium, MACE medium-mpa-0, ORB-v3 direct-20-mpa) plus matminer descriptors, fed to a TabPFN v2 regressor (no fine-tuning, median prediction). Feature sets and ensembles are selected by nested CV inside each official training split. The mean over 4 seeds is used.
- **Pipeline 2 (stacking):** the same feature blocks; per fold a target transform, TabPFN v2 views, kernel models, LightGBM, extra trees and PLS, combined by L1 stacking. Every choice is made by inner CV on the training split only.

The fixed protocol, every variant scored on the official folds, and the paired statistics are in PROTOCOL.md.

Result: MAE 27.77 meV/atom (pipeline 1 alone 27.93, pipeline 2 alone 27.94), against 29.99 for the previous best, lower on 5/5 folds. This is an exploratory result: some choices were informed by official-fold scores, so the paired statistics in PROTOCOL.md (+2.22, 95% CI [+0.65, +3.87]) are descriptive, not confirmatory.

Reproduce:
1. `python s1_baseline.py matbench_jdft2d` (matminer features)
2. `python s2_mlip_embed.py matbench_jdft2d medium` and `python s2_mlip_embed.py matbench_jdft2d medium-mpa-0`
3. `python s2_orb.py matbench_jdft2d`
4. For SEED in 0 1 2 3: `OTYPE=median SEED=$SEED SAVEPRED=pred_seed$SEED.json python s4_nested.py matbench_jdft2d mace_medium,mace_medium-mpa-0,orb`
5. `python s5_folds.py`, then `python s5_stack.py folds pred_stack`
6. `python s6_blend.py pred_seed0.json pred_seed1.json pred_seed2.json pred_seed3.json pred_stack` (writes results.json.gz)

Built with PriorLabs-TabPFN.
