# Milestone 7: Model Improvement

## Evaluation design

Milestone 7 preserves the grouped holdout design from Milestone 6. Canonical full-feature-profile groups are built after the deterministic `ISUZU -> Isuzu` mapping. The grouped holdout contains 3,034 rows and has zero profile groups shared with the 12,201-row training partition.

All cross-validation fits use `build_preprocessor` inside the estimator pipeline. Consequently, brand normalization, imputation, scaling, and one-hot encoding are fitted or applied only inside their relevant training fold.

MAE, MSE, RMSE, and R² are reported for evaluation. MAE is the predeclared model-selection metric because it expresses average error directly in rupees; MSE is included for complete regression-metric coverage and gives additional weight to large errors.

## Experiments

Five-fold grouped-CV baselines found direct-price Random Forest to be best: MAE 102,479.75, compared with 105,106.45 for Extra Trees and 185,365.40 for Ridge.

Target transformation did not improve the top candidate. Random Forest with `log1p(selling_price)` had grouped-CV MAE 102,702.75, worse than the direct-price Random Forest. Extra Trees improved modestly under the log target (104,804.46) but remained behind Random Forest.

## Compact hyperparameter search

To keep iteration practical, Random Forest search used eight sampled configurations and three grouped folds. Its best configuration used 206 trees, maximum depth 30, `max_features=1.0`, `min_samples_leaf=2`, and `min_samples_split=4`; it achieved CV MAE 104,873.72.

The untuned 150-tree Random Forest was evaluated with the same three grouped folds and achieved lower MAE: 104,313.55. It was therefore selected by the predeclared selection metric: same-protocol grouped-CV MAE. The grouped-holdout comparison was retained as a diagnostic only: untuned MAE 99,788.12 versus tuned MAE 100,639.45.

## Final model

The selected final model is a direct-price `RandomForestRegressor` with 150 trees and `random_state=42`, trained on all 15,235 cleaned rows. The saved `ml/models/autoworth_final_model.joblib` embeds the canonical preprocessing pipeline; it contains `brand_Isuzu` and no `brand_ISUZU` feature.

## Scope boundary

This completes modelling selection. The next milestone is the prediction backend, which should load only `autoworth_final_model.joblib`, validate incoming car attributes, and return a price prediction. Do not rebuild preprocessing independently in the API.
