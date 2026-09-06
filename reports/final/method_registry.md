# Final Method Registry

| Method | Grids | Seed | Config | Source Report |
|---|---|---|---|---|
| 1_RandomForest | ieee14, ieee39, ieee118 | 42 | sklearn RandomForestRegressor, default Phase-1 hyperparameters | reports/phase1/comparison_table.csv |
| 2_SVR | ieee14, ieee39, ieee118 | 42 | sklearn SVR, default Phase-1 hyperparameters | reports/phase1/comparison_table.csv |
| 3_Centralized_PINN | ieee14, ieee39, ieee118 | 42 | pinn/train_pinn.py:GRID_CONFIG (per-grid width/depth/lambda_phys, cosine LR, grad clip) | reports/phase1/comparison_table.csv, reports/pinn/ |
| 4_Federated_PINN | ieee14, ieee39, ieee118 | 42 | federated/training/federated_trainer.py:FED_CONFIG, FedAvg, 5 clients, 100 rounds | reports/federated/{grid}_federated_metrics.json |
| 5_Poisoned_Federated_PINN | ieee14, ieee39, ieee118 | 42 | attacks/attack_config.py (DEFAULT_LAMBDA_BD, trigger corridor/target bus), 1-of-5 malicious client | reports/phase4/{grid}_attack_metrics.json |
| 6_Original_PhysBDD | ieee14, ieee39, ieee118 | 42 | physbdd/pfis.py:WEIGHTS = {D1:0.35,D2:0.20,D3:0.25,D4:0.20}, physbdd/certificate.py thresholds | reports/phase5/*_pfis_scores.csv, *_evaluation.json |
| 7_Adaptive_Attacker | ieee14, ieee39, ieee118 | 42 | attacks/adaptive/adaptive_config.py, mu in [0, 0.001, 0.01, 0.1, 1.0] | reports/phase7/PHASE7_REPORT.md |
| 8_Retuned_PFIS_global | ieee14, ieee39, ieee118 | 42 | reports/phase8/selected_weights.json: Drop_D2, 0.4375*D1+0.3125*D3+0.25*D4 | reports/phase8/PHASE8_REPORT.md |
| 9_Phase9_IEEE118_Specific | ieee118 | 42 | reports/phase9/ieee118_selected_weights.json: 0.5833*D1+0.4167*D3 (D2=D4=0) | reports/phase9/PHASE9_REPORT.md |
