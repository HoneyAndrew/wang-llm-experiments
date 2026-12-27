# wang-llm-experiments

1x A100-40GB Google Colab LLM pretraining experiments:
- `shared/`: FineWeb-Edu 32k BPE disjoint staging, O(chunk*V) chunked cross-entropy, Google Drive atomic checkpoint sync, paired t-test verification.
- `exp1_mini_moe/`: Mini-MoE Day-1 suite (`Scale A-MoE` 31M/102M, `Scale A-Stress` E=64/K=2, `B2+` SOTA with Hernanz centering + EnergyCal + Qwen ID Balancing + MSSP, `ExpertMuon-Compass`, `AG-Muon v2`, `EC-EMA + Post-EMA Bias Recalibration`).
- `exp2_deltanet_iso/`: Pre-Norm Key Isotropization (`Spherical Gram` & `Pre-Norm SIGReg`) on stock FLA Gated DeltaNet (`scale_62m`), MQAR 32/64/128, `erank(M_T)` Silent Collapse detector, Zero-State ablation.
