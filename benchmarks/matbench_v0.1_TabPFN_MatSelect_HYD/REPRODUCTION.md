# MatSelect-HYD reproduction

**Built with PriorLabs-TabPFN**

Use Python 3.12, the packages in info.json and a compatible CUDA PyTorch installation on an A100. Run with assertions enabled. Use new output paths. Start in this directory and set DATA to the absolute directory containing the original Matminer matbench_*.json.gz files. Set SPLITS to the absolute path to matbench/matbench_v0.1_validation.json from the pinned Matbench checkout. Preserve the original compressed bytes. The data and split digests are checked before fitting.

## Three new regression runs

    python reproduce_regression.py steels --data "$DATA/matbench_steels.json.gz" --splits "$SPLITS" --work work-steels
    python reproduce_regression.py log-gvrh --data "$DATA/matbench_log_gvrh.json.gz" --splits "$SPLITS" --work work-g
    python reproduce_regression.py log-kvrh --data "$DATA/matbench_log_kvrh.json.gz" --splits "$SPLITS" --work work-k

Add --check-only to verify the task source hashes without training. The wrapper restores three steel-specific filenames in a clean source directory. The runners use the pinned Prior-Labs/TabPFN-v2-reg checkpoint or accept --checkpoint PATH. Official recording is in hyd_regression_reproduce.py. For the moduli, the 300 s per-fit allowance proved insufficient. The amended runner requires full epochs with a 900 s allowance and merges independent inner-fold predictions by ID. Earlier failed executions are excluded. Original protocols retain historical names and a planning path that is not a runtime dependency.

## Two binary tasks

Set MODEL to a directory containing tabpfn-v2-classifier-v2_default.ckpt from [Prior-Labs/TabPFN-v2-clf](https://huggingface.co/Prior-Labs/TabPFN-v2-clf/tree/275f19d2add9c2c0de38f9ebaded3856599fa2e7). The original scientific contract records the state before the execution adapters were completed. Its schedules, feature code, selection metric, checkpoint and split hashes remain fixed.

    python reproduce_binary.py matbench_expt_is_metal --data-dir "$DATA" --splits "$SPLITS" --model "$MODEL" --output work-metal
    python reproduce_binary.py matbench_glass --data-dir "$DATA" --splits "$SPLITS" --model "$MODEL" --output work-glass

Omitting --model only prepares and checks the five splits. Each fold evaluates 20 configurations on three inner splits, selects by mean validation ROC AUC with fixed-index ties, refits, and stores 16 training witnesses. Predictions use the probability of True. The label threshold for ancillary metrics is strictly greater than 0.5.

## Earlier results and scope

For the four unchanged records use the original [JDFT2D code](https://github.com/materialsproject/matbench/tree/8f07d6651012b31b4ca43c61812fab5e5c2c6247/benchmarks/matbench_v0.1_TabPFN_HYD_FT_JDFT2D) and [three regression runners](https://github.com/materialsproject/matbench/tree/8f07d6651012b31b4ca43c61812fab5e5c2c6247/benchmarks/matbench_v0.1_TabPFN_HYD_Universal_FT). The historical JDFT2D implementation was the source of the generalized regression method. The later selector reproduced all 6,030 inner recipe scores and all five choices from stored JDFT2D inner predictions. See lineage.json and verification.json.

The combined file retains the original nine task records. The submitted runs used staged execution, interruptions, reuse of verified completed stages and, for classification, grouped independent fits. The local wrappers present a serial reproduction path. We checked the source snapshots, both classification preparations and the submitted results. We have not rerun the full training through these wrappers or included new trained weights here. Hardware and library differences can affect retraining.
