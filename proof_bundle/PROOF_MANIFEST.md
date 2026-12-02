# Proof Bundle Manifest (`proof_bundle/`)

Self-contained, read-only (`chmod 444`) reproducibility and verification bundle.
Original repository files remain untouched in their canonical locations.

> [!NOTE]
> - `experiments/EXP-029/exp029_summary.json` does not exist on disk; `experiments/EXP-029/full_v5_summary.json` and `experiments/EXP-029/full_v5_bidsleep_paired_stats.json` are included.
> - Model definitions reside in `experiments/` (`final_model_pipeline.py`, `official_slamss_ifs_adapter.py`, `exp029_models.py`, `exp030_models.py`, `exp031_models.py`) rather than a `src/` directory.

## Reproduction Commands

Run the full deterministic verification gate (`83/83 PASS`, `100.00%` numeric coverage, `exit code 0`):
```bash
.venv/bin/python scripts/verify_manuscript_numbers.py
```

Verify SHA-256 checksums of all bundled proof artifacts:
```bash
find proof_bundle -type f ! -name 'PROOF_MANIFEST.md' | sort | xargs sha256sum
```

## Bundled Artifacts (87 files)

| Bundle Path | Original Repo Path | Size (bytes) | SHA-256 |
|---|---|---:|---|
| `01_verification_gate/claim_registry.yaml` | `docs/verification/claim_registry.yaml` | 15,909 | `af092e8f8aee5ad466a6629354975a5eaed3853efe3bf334b7c3aff137b83ca2` |
| `01_verification_gate/facts.yaml` | `docs/verification/facts.yaml` | 7,533 | `498aac2d03ff10e8236def65b7c64f35237ce904f4c686cf871bc2f4042bdafb` |
| `01_verification_gate/verification_summary.md` | `docs/verification/verification_summary.md` | 4,420 | `83b7c8f6da814dd840791ad2d19efb17766918bb86b3ed2f16bb624d0f6ee80a` |
| `01_verification_gate/verification_report.csv` | `docs/verification/verification_report.csv` | 18,029 | `beb6aecd637f447bc911614408c113531da92d78122d4f7b5fab9e9408c6105d` |
| `01_verification_gate/internal_id_map.md` | `docs/verification/internal_id_map.md` | 2,775 | `442e4f0ba10368d743c2588d341a71f6aa1a9bac1cb685b205696ac0476cf376` |
| `01_verification_gate/verify_manuscript_numbers.py` | `scripts/verify_manuscript_numbers.py` | 94,381 | `d3a33d0e6ee6aa1813236c311f089f33bd1fc392389ee82bb026b1004a52efd8` |
| `02_raw_experiment_metrics/exp019_k_curve_subject_metrics.csv` | `experiments/EXP-019/exp019_k_curve_subject_metrics.csv` | 19,998 | `658725bb8fab2b0065ba870964738459af872c3b52b97e5e6ea5f7fbdf4a3336` |
| `02_raw_experiment_metrics/exp019_stage_c_results.json` | `experiments/EXP-019/exp019_stage_c_results.json` | 19,617 | `8da34635731fc25dfe22249b10d3283d1aca72649624efb55ef98f6da7a8270e` |
| `02_raw_experiment_metrics/final_model_oof_subject_metrics.csv` | `experiments/STAGE2_FINAL_MODEL/final_model_oof_subject_metrics.csv` | 24,561 | `15c8f902cd5fb4570a65a37e9d98725711dc14d4cdacbe7c748e6fb6bb315aaa` |
| `02_raw_experiment_metrics/int8_quantization_profile.json` | `experiments/STAGE2_FINAL_MODEL/int8_quantization_profile.json` | 7,927 | `87d9bb2bbf4a1c0c0071f2ae0a821a1c4bcb79114502ba85053f1e956378fb87` |
| `02_raw_experiment_metrics/slamss_ifs_matched_subject_metrics.csv` | `experiments/EXP-021/slamss_ifs_matched_subject_metrics.csv` | 25,043 | `3a91378fdb4ce844496ea3fc9771026c152c0997b786af15e075e1b45f954470` |
| `02_raw_experiment_metrics/exp027_summary.json` | `experiments/EXP-027/exp027_summary.json` | 14,259 | `f2a56404f8954fbcea49a3b0498ee8eb55593d72067eda35eaf44574442c5ea8` |
| `02_raw_experiment_metrics/exp027_per_subject_metrics.csv` | `experiments/EXP-027/exp027_per_subject_metrics.csv` | 23,309 | `1ab5d1e593fb6a46367752d153a71f37f9a2604fe3f92ed3ed9a4a938fe1074f` |
| `02_raw_experiment_metrics/sleepaccel_qc_summary.csv` | `experiments/EXP-027/sleepaccel_qc_summary.csv` | 2,390 | `60e2240665332beaea41a2968a0c05fead819c123ab02c41129bbe7d5f884a4c` |
| `02_raw_experiment_metrics/exp028_sleepaccel_raw_paired_tuples.csv` | `experiments/EXP-028/exp028_sleepaccel_raw_paired_tuples.csv` | 77,143 | `4b546eb695f9b4afa462d5b094e2fae4d71c1c9781e306a7e09a14efac16f039` |
| `02_raw_experiment_metrics/exp028_sleepaccel_bland_altman_summary.csv` | `experiments/EXP-028/exp028_sleepaccel_bland_altman_summary.csv` | 23,310 | `3faa1b99ddfd0485ebc84f110fbc614f78148b4d28e211615a99cc11a9246f6c` |
| `02_raw_experiment_metrics/full_v5_summary.json` | `experiments/EXP-029/full_v5_summary.json` | 666 | `48ad01c3e5910bd28776091aecfb13c3649f008bb1ab99021084e5f08725c6d5` |
| `02_raw_experiment_metrics/full_v5_bidsleep_paired_stats.json` | `experiments/EXP-029/full_v5_bidsleep_paired_stats.json` | 2,660 | `e8ea7021b24efc156b1cfbba9f0172a900c50a04c95f76183bc36fc930d33a6a` |
| `02_raw_experiment_metrics/full_v5_subject_metrics.csv` | `experiments/EXP-029/full_v5_subject_metrics.csv` | 8,032 | `8b3d9adc89651cd86992b035d54ebe378c7bfab9e405c609df4e7ead8a97077a` |
| `02_raw_experiment_metrics/full_v5_w0b_int8_profile.json` | `experiments/EXP-029/full_v5_w0b_int8_profile.json` | 664 | `db6dbefd94d17cb0bbac827f96051fb41307ef68185fef9c50d89ddecfbdcbfd` |
| `02_raw_experiment_metrics/full_v5_sleepaccel_metrics.csv` | `experiments/EXP-029/full_v5_sleepaccel_metrics.csv` | 22,987 | `47b29f4ac85c7d764b21b090a2014c6682b4c675140500d8e53463dac5779835` |
| `02_raw_experiment_metrics/cnn_bigru_200k_subject_metrics.csv` | `experiments/EXP-029/cnn_bigru_200k_subject_metrics.csv` | 8,379 | `1106a4d3e31d8cbd35337bf343b7e3be294b5b3d7edeeeeeff6b1cfc13efe5f5` |
| `02_raw_experiment_metrics/p1_100k_subject_metrics.csv` | `experiments/EXP-030/p1_100k_subject_metrics.csv` | 8,046 | `cdc033b6bd19d5e50375be1cfee11eec1ca69f9a198f6e72129c636efc80c270` |
| `02_raw_experiment_metrics/p1_100k_w0b_int8_profile.json` | `experiments/EXP-030/p1_100k_w0b_int8_profile.json` | 698 | `3a5ccb0566c1ca3bdceecd7fbdcdb644697db638f82cf583078db1133604cb94` |
| `02_raw_experiment_metrics/p1_100k_sleepaccel_metrics.csv` | `experiments/EXP-030/p1_100k_sleepaccel_metrics.csv` | 11,505 | `f15eb2a065778e20cfcf81c059e14dc3e9d6c1840a8a95616a3945c660388a6d` |
| `02_raw_experiment_metrics/p1_100k_sleepaccel_bland_altman.csv` | `experiments/EXP-030/p1_100k_sleepaccel_bland_altman.csv` | 11,606 | `009d9680fcbda4e6b8b551a03f4286a3d7e009a293416914c1649be69d684425` |
| `02_raw_experiment_metrics/W100_retrained_summary.json` | `experiments/EXP-031/W100_retrained_summary.json` | 5,496 | `af49593d213adbbca8904e12e42a0ce7702b2d4838cd6239c4399424920319ba` |
| `02_raw_experiment_metrics/W100_subject_metrics.csv` | `experiments/EXP-031/runs/W100/W100_subject_metrics.csv` | 8,147 | `97baa6c6e6ad9e4bb6e7fd7f7d2529143c91a15f4b2f9548058dab543e033c83` |
| `02_raw_experiment_metrics/exp031_confirmatory_summary.json` | `experiments/EXP-031/exp031_confirmatory_summary.json` | 9,950 | `8bc1a768b3bd7e1398abe8df0917c84e3b46e7546d11dedc2b999abf2ee2ceb3` |
| `02_raw_experiment_metrics/P190_subject_metrics.csv` | `experiments/EXP-031/P190_subject_metrics.csv` | 8,145 | `ff6c7f67378894b0b15bbfe9c0a6e896b03bd132240fb8ccb321cafff02fbd89` |
| `02_raw_experiment_metrics/P190_w0b_int8_profile.json` | `experiments/EXP-031/P190_w0b_int8_profile.json` | 828 | `36017c90a82462d5ce475d02b0403d1fa6254c1f43b1ec24bbc10f4e7c2760fd` |
| `02_raw_experiment_metrics/P190_sleepaccel_metrics.csv` | `experiments/EXP-031/P190_sleepaccel_metrics.csv` | 11,548 | `1e59925fdd8ef99e6c81057f00126d1ec50b51652de179e84397a694b8ba81a9` |
| `02_raw_experiment_metrics/P190_sleepaccel_bland_altman.csv` | `experiments/EXP-031/P190_sleepaccel_bland_altman.csv` | 11,531 | `a3b476ed32009525e03a1bcbcc91f8355e8750cdc237a539767fc27d843b2ef6` |
| `02_raw_experiment_metrics/W050_subject_metrics.csv` | `experiments/EXP-031/W050_subject_metrics.csv` | 8,152 | `c5171ff643ee20d77ec15cbe69c360bc960689c4c80959c56e148de6713f954f` |
| `02_raw_experiment_metrics/W075_subject_metrics.csv` | `experiments/EXP-031/W075_subject_metrics.csv` | 8,142 | `ee502c07036109da39bfe8d6ceda6ea3dea56d790374d7786dd3991d7d88a2d5` |
| `02_raw_experiment_metrics/W125_subject_metrics.csv` | `experiments/EXP-031/W125_subject_metrics.csv` | 8,138 | `615a7036bd8d54abbb01dd9d22e0476477d6506bf77d10bae748b075973402a6` |
| `02_raw_experiment_metrics/W150_subject_metrics.csv` | `experiments/EXP-031/W150_subject_metrics.csv` | 8,149 | `9177222b59bd6dd6a91fe821ad4321e758e1a195e93ada8ce3702ae2eaddfd51` |
| `02_raw_experiment_metrics/W200_subject_metrics.csv` | `experiments/EXP-031/W200_subject_metrics.csv` | 8,146 | `b0879105dca786dd041421926a2a99f63e55e8f736b1dcd3b8e96065f4d2feb5` |
| `02_raw_experiment_metrics/W250_subject_metrics.csv` | `experiments/EXP-031/W250_subject_metrics.csv` | 8,141 | `b65f8c592f0345b066d9a420a0bb577d3ebe2f9d23a384063a1bf3114d5276bc` |
| `02_raw_experiment_metrics/recipe_comparison_table.csv` | `experiments/EXP-031/recipe_comparison_table.csv` | 11,314 | `896d3cc910945432236a30185926e88c5370437c084eda5785acbf38ba6626f9` |
| `02_raw_experiment_metrics/interleaved_cpu_latency.json` | `experiments/EXP-031/interleaved_cpu_latency.json` | 9,052 | `fef17999badd7ab62653fc42036b01820b29bd184a08608ab48ad0cb175905e5` |
| `02_raw_experiment_metrics/interleaved_cpu_latency_fp32_4t_rerun.json` | `docs/verification/interleaved_cpu_latency_fp32_4t_rerun.json` | 7,937 | `8b66da959ea694911fda7046d14885434877fe90e144114020a9aae13e5a4d6a` |
| `02_raw_experiment_metrics/reconciled_references.json` | `experiments/EXP-033/reconciled_references.json` | 6,106 | `3105fb2c5c0b2a9f297c02317de4f7eed8ebbe398a487ca700b9aefd76f4cc5f` |
| `02_raw_experiment_metrics/exp033_distribution_stats.csv` | `experiments/EXP-033/exp033_distribution_stats.csv` | 2,067 | `eec7ff3e605ca620ebef979b73f9a1d168b17aae61d7bd1e732740301d651416` |
| `03_splits_and_data_manifests/fold_manifests.csv` | `review_package/fold_manifests.csv` | 6,043 | `36d840207e937081655438a9aa4170a682cfb90e9bac3fb63c8ec0d9b15adfcf` |
| `03_splits_and_data_manifests/night_inventory.csv` | `review_package/night_inventory.csv` | 32,365 | `d81fccfde64787c55d42eb1780e3be31c0d16e0639f1bdd2e2801e781ecf8dea` |
| `03_splits_and_data_manifests/bidsleep_README.md` | `a-multi-night-instantaneous-heart-rate-and-accelerometry-dataset-with-eeg-sleep-stage-labels-1.0.0/README.md` | 4,269 | `e8549b50505e2fef970a4582d2b0c21ef022abda24e1d69b3dc29618b94df0d9` |
| `03_splits_and_data_manifests/sleepaccel_index.html` | `data/external/sleepaccel_v1.0.0/index.html` | 915 | `4907df7d0770699a14a0a676a867c4dc3e5f5fc9ce2abee38f035d28139a0435` |
| `04_model_architectures_and_tables/TECHNICAL_EXPERIMENTAL_REPORT.md` | `author_report_bundle/TECHNICAL_EXPERIMENTAL_REPORT.md` | 31,989 | `43a4a44102fba6c66ab6e942d58e4015dd7d7e36a699398d0c74e3c37f812f5d` |
| `04_model_architectures_and_tables/architecture_specs.json` | `author_report_bundle/data/architecture_specs.json` | 49,521 | `331c68d7f1a7bc2b6816f1c0f8ab150937222c8e7dd3c05ea8d41278f325fc0b` |
| `04_model_architectures_and_tables/confusion_matrices.json` | `author_report_bundle/data/confusion_matrices.json` | 13,949 | `ab15c5973f369ab2ef597d57918f43722b9fca09104ffb24d5b8c01c59f0fe57` |
| `04_model_architectures_and_tables/final_model_pipeline.py` | `experiments/STAGE2_FINAL_MODEL/final_model_pipeline.py` | 19,513 | `c478196d3882e352a6af1071de3c6836232ef4a036a4251a5cdc74a822b6b32c` |
| `04_model_architectures_and_tables/official_slamss_ifs_adapter.py` | `experiments/EXP-021/official_slamss_ifs_adapter.py` | 18,248 | `bbb47d7856d5a47311f4447d3b4049c303fca76231d76f2cfaf962289b484f82` |
| `04_model_architectures_and_tables/exp029_models.py` | `experiments/EXP-029/exp029_models.py` | 15,641 | `2bb2f456411df42c7518c2880be19c9661b4a017458ab6eee380c7ec3ba1eb71` |
| `04_model_architectures_and_tables/exp030_models.py` | `experiments/EXP-030/exp030_models.py` | 8,505 | `a06fa75f6d37d20ff9dbbb9812bdc2847ae3e9aa0645b6c28b42a437a5025e4a` |
| `04_model_architectures_and_tables/exp031_models.py` | `experiments/EXP-031/exp031_models.py` | 4,960 | `d83befda481746ac93e0a87f0e59c529cefa756d8c170c4706cdb83498e49b57` |
| `04_model_architectures_and_tables/table1_dataset_splits.csv` | `author_report_bundle/tables/table1_dataset_splits.csv` | 308 | `4f11092aa94d74a855a02bbbc8cbb4309db93429b7bfb077b4f767bbaa391de5` |
| `04_model_architectures_and_tables/table2_architecture_layer_breakdown.csv` | `author_report_bundle/tables/table2_architecture_layer_breakdown.csv` | 3,362 | `633f59e7b40b3e34bcc1090651167b81be369dad624ca8d031d3dabffc96088b` |
| `04_model_architectures_and_tables/table2b_exact_math_and_layers.csv` | `author_report_bundle/tables/table2b_exact_math_and_layers.csv` | 29,277 | `a4cf173bfe8ff2c5bf7432ac0320613c7546dccecdb3d5671d4fcea702b7a57e` |
| `04_model_architectures_and_tables/table3_bidsleep_master_comparison.csv` | `author_report_bundle/tables/table3_bidsleep_master_comparison.csv` | 1,296 | `a9fef5cb0a99583a7cc3139527d3dfaa1fb2b0abbeec6f84ea8e1fa35e441852` |
| `04_model_architectures_and_tables/table4_exp031_width_sweep.csv` | `author_report_bundle/tables/table4_exp031_width_sweep.csv` | 2,782 | `6514c3195205c3410b6f17ba75a20511516f7e69b5e5832f4e5915e502d19b0a` |
| `04_model_architectures_and_tables/table5_sleepaccel_zeroshot.csv` | `author_report_bundle/tables/table5_sleepaccel_zeroshot.csv` | 436 | `c23192d8a3253b51b8aad98ebc782b53e79fb85ec727fa6373b0d422d3aec3b6` |
| `04_model_architectures_and_tables/table6_sleepaccel_bland_altman.csv` | `author_report_bundle/tables/table6_sleepaccel_bland_altman.csv` | 2,708 | `0d2d198a06c3aee1343703e42b37a1c7e6518f7d0bbbbf96df0bbe4b4c7fb4e6` |
| `04_model_architectures_and_tables/table7_personalization_k_curve.csv` | `author_report_bundle/tables/table7_personalization_k_curve.csv` | 1,689 | `633c2041630c4a22f7b94461a3ee6bddfcf65410ef788242dcd14783fa71d544` |
| `04_model_architectures_and_tables/table7b_exp020_gate_tau_comparison.csv` | `author_report_bundle/tables/table7b_exp020_gate_tau_comparison.csv` | 354 | `5fa44cac60b040e8db5d2126a21a7488a564d47f8c569b63ca7a5ec02a030307` |
| `04_model_architectures_and_tables/table8_edge_int8_latency_memory.csv` | `author_report_bundle/tables/table8_edge_int8_latency_memory.csv` | 412 | `0b54817cde83c5cb7aca881347ecf82e5328aa8886625cdcf17ea59db5197736` |
| `05_manuscript_and_figures/manuscript_jbhi.tex` | `paper_orchestra_out/manuscript_jbhi.tex` | 33,747 | `43debf8c184cfd31aaf53f0a04a43f4b27598aa9a5a555f4e5facb05836c8a5b` |
| `05_manuscript_and_figures/manuscript_jbhi.pdf` | `paper_orchestra_out/manuscript_jbhi.pdf` | 629,323 | `d3b46a8e79f72373a1bc1568135ff4946c5e8639be06a8ed74be58cf159f0684` |
| `05_manuscript_and_figures/MANUSCRIPT_DRAFT_v2.0.md` | `research_knowledge/updates/MANUSCRIPT_DRAFT_v2.0.md` | 49,613 | `7eace563131ef2c9d45f29a53613510938a93d9dcaa5c0127c362645dcc118ec` |
| `05_manuscript_and_figures/fig1_baseline_vs_proposed_architectures.pdf` | `author_report_bundle/fig1_baseline_vs_proposed_architectures.pdf` | 50,005 | `cf092bd38205c8337b42329c862003c1eaaf66443b2384a2e48ea484dd2b998d` |
| `05_manuscript_and_figures/fig1_baseline_vs_proposed_architectures.png` | `author_report_bundle/fig1_baseline_vs_proposed_architectures.png` | 916,682 | `79cc08a4febcea4ffca57cf8da91af621143b28def8f11b049b8ccdc1b3c6782` |
| `05_manuscript_and_figures/fig1a_model_a.pdf` | `author_report_bundle/fig1a_model_a.pdf` | 30,230 | `605bd4c1e4a059385f392887a7ec1ddc1ebd9d405e56584aa8f240c58318c826` |
| `05_manuscript_and_figures/fig1a_model_a.png` | `author_report_bundle/fig1a_model_a.png` | 158,685 | `84d87585d9305d597d471084a037fdf1800cbdbc4cea9ef257897d322211bbd6` |
| `05_manuscript_and_figures/fig1b_official_slamss_ifs.pdf` | `author_report_bundle/fig1b_official_slamss_ifs.pdf` | 34,524 | `9ce303f4f0f370d069511d9fbb48819d58abf12b30134cf6ea4ac7c559bca88d` |
| `05_manuscript_and_figures/fig1b_official_slamss_ifs.png` | `author_report_bundle/fig1b_official_slamss_ifs.png` | 216,093 | `274148b946d0790d84290f4385ca28eb748cb0e7b8340a0961fa654bab4324ef` |
| `05_manuscript_and_figures/fig1c_full_v5.pdf` | `author_report_bundle/fig1c_full_v5.pdf` | 32,997 | `9520dbd7489c3fd62370650cc885167501e53829199fb33c83284c24678a9bc5` |
| `05_manuscript_and_figures/fig1c_full_v5.png` | `author_report_bundle/fig1c_full_v5.png` | 209,603 | `a6139ec8abea966c8144083d9c0037b0d42c1aab5892bc4be20ab2009d4f33db` |
| `05_manuscript_and_figures/fig1d_p1_100k.pdf` | `author_report_bundle/fig1d_p1_100k.pdf` | 30,779 | `c0fd50ea5f502c736e76ff42bc475c622af7d79ddd7106c8e904698d6f12d3a0` |
| `05_manuscript_and_figures/fig1d_p1_100k.png` | `author_report_bundle/fig1d_p1_100k.png` | 153,564 | `36bcaf36175e153147c852e9142e3fdb4c2f294dce0c8b726fae223b5eed76d2` |
| `05_manuscript_and_figures/fig1e_p190.pdf` | `author_report_bundle/fig1e_p190.pdf` | 29,361 | `10fedd5fb9686824c4ab5b2fa62589cb9a517f30244e10194c34ba09edd0ac8e` |
| `05_manuscript_and_figures/fig1e_p190.png` | `author_report_bundle/fig1e_p190.png` | 151,120 | `f799960413f82486cb7ab675e04dfd9ff916f3d3dfacfd335271b501a442e5ba` |
| `05_manuscript_and_figures/fig2_dataset_and_splits.pdf` | `author_report_bundle/fig2_dataset_and_splits.pdf` | 41,389 | `147bd9a3a50e53dc5787f8723ffe111d7d8e25495bc330d8b335ec11db41b6c3` |
| `05_manuscript_and_figures/fig2_dataset_and_splits.png` | `author_report_bundle/fig2_dataset_and_splits.png` | 518,410 | `ef03554e1b7dad6e789f4d9743f3e026a96099ffa1d2b60b5a98cfdeb5218df5` |
| `05_manuscript_and_figures/fig3_confusion_matrices.pdf` | `author_report_bundle/fig3_confusion_matrices.pdf` | 54,364 | `7fcbef09f5b840289863895ee58fc08cb4b49e4b12b346098fb7a987f9f60d62` |
| `05_manuscript_and_figures/fig3_confusion_matrices.png` | `author_report_bundle/fig3_confusion_matrices.png` | 943,106 | `34d0899c4722f377ea6a5b15c6e35383b7f32cbef5d019e5d067ec6c61eff0b8` |
| `05_manuscript_and_figures/fig4_latency_memory_pareto.pdf` | `author_report_bundle/fig4_latency_memory_pareto.pdf` | 43,984 | `d33d4fdd48a094eec142d3874cab650ba3ba79446e642c2b832748118fd44688` |
| `05_manuscript_and_figures/fig4_latency_memory_pareto.png` | `author_report_bundle/fig4_latency_memory_pareto.png` | 485,333 | `97bf511f0b85487f79c6b3781fcd6ceb0ea3efd1fd0d62d3bea2c91acdd85bfb` |
