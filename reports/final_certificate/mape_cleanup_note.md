# MAPE Cleanup Note

The original `reports/phase1/comparison_table.csv` MAPE_% column (unchanged, not deleted) shows values up to 824% on IEEE39. This is a known mathematical artifact: MAPE divides by the true value itself, and voltage-angle targets pass through near-zero on many samples -- a tiny denominator inflates the percentage error even when the absolute error is small. This does not reflect a real 824% prediction failure.

**For all final/paper-facing tables, MAPE is dropped in favor of MAE, RMSE, R^2, and nRMSE% (RMSE normalized by the true target's observed range, grid-independent scale-free comparison).** See `table2_prediction_performance_cleaned.csv`.
