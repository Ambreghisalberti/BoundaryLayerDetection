# Provenance of every notebook cell
Each code cell starts with a `# [from <notebook>, cell N]` line. Cells are copied verbatim, except for the replacements listed here.

**Hand edits after the extraction.** Notebooks 03 and 04 have been edited by hand (see "Later changes" under each
notebook): `tools/build_notebooks.py` + `tools/spec.json` no longer regenerate them as they are now (running the
builder would undo these changes).

## 02_labelled_set_and_model.ipynb
- `GradientBoosting/GradientBoostingBL_Cluster.ipynb` cell 0 (source md5 3954efaa) — imports
    - `from swapp.catalogues import catalogue_to_edges_df` → `from blxline.catalogues import catalogue_to_edges_df` (×2)
    - `from UTime.GradientBoosting import compute_scores, recall_precision_curve, choose_best_fea` → `from blxline.model import compute_scores, recall_precision_curve, choose_best_features` (×1)
    - `from UTime.GradientBoosting import get_all_feature_combinaisons_multiple_choices, find_bes` → `from blxline.model import get_all_feature_combinaisons_multiple_choices, find_best_thresho` (×1)
    - `from UTime.GradientBoosting import temporal_split, x_y_set, add_scores, compute_scores` → `from blxline.model import temporal_split, x_y_set, add_scores, compute_scores` (×1)
    - `from swapp.engineered_features.tangent_to_MP import V_normal_to_Shue, V_tan1_to_Shue, V_ta` → `` (×1)
- `GradientBoosting/GradientBoostingBL_Cluster.ipynb` cell 2 (source md5 30ee3530) — C1 labels from the catalogues (the pred_BL column read here is not used for training)
- `GradientBoosting/GradientBoostingBL_Cluster.ipynb` cell 11 (source md5 de5c7fa7) — MMS1, THA, THB labelled points
- `GradientBoosting/GradientBoostingBL_Cluster.ipynb` cell 15 (source md5 45251dc3)
- **reconstructed cell** — lost step. Bn_MP, Btan1_MP, Btan2_MP (mandatory features) on all labelled points, with the code of TrainingCommonModelChatGPT cell 10 (lines inside the docstring). Checked: same values as labelled_MMS1_THA_THB_C1_2025-08-05.pkl to 1e-14
- `GradientBoosting/GradientBoostingBL_Cluster.ipynb` cell 18 (source md5 7f5af616) — the training cell reads the undated name: written directly under that name (reconstruction of the lost step)
    - `f'/home/ghisalberti/make_datasets/labelled_MMS1_THA_THB_C1_{str(datetime.now())[:10]}.pkl'` → `f'{OUT}/labelled_MMS1_THA_THB_C1.pkl'` (×1)
- `GradientBoosting/GradientBoostingBL_Cluster.ipynb` cell 131 (source md5 3fa1c368) — trains model_MMS_THEMIS_Cluster on 100% of the labelled set
    - `'/home/ghisalberti/make_datasets/labelled_MMS1_THA_THB_C1.pkl'` → `f'{OUT}/labelled_MMS1_THA_THB_C1.pkl'` (×1)
    - `f'/home/ghisalberti/GradientBoosting/diagnostics/model_MMS_THEMIS_Cluster.pkl'` → `f'{OUT}/model_MMS_THEMIS_Cluster.pkl'` (×1)
    - `from UTime.GradientBoosting import pred_ensemble` → `from blxline.model import pred_ensemble` (×1)
    - `f'/home/ghisalberti/GradientBoosting/all_pred/pred_` → `f'{OUT}/all_pred/pred_` (×1)

## 03_predictions_and_BL_dataset.ipynb
- `GradientBoosting/CommonPred.ipynb` cell 1 (source md5 dc914486) — imports
    - `from UTime.GradientBoosting import compute_shap_values_ensemble_learning, get_all_features` → `from blxline.model import get_all_features_ensemble_model, pred_ensemble` (×1)
    - `from UTime.GradientBoosting import get_all_features_ensemble_model` → `` (×1)
    - `from swapp.dataframes import` → `from blxline.dataframes import` (×1)
    - `from swapp.make_plots.plot_maps import` → `from blxline.maps import` (×1)
- `GradientBoosting/CommonPred.ipynb` cell 2 (source md5 366e1d23) — get_common_features
- `GradientBoosting/CommonPred.ipynb` cell 3 (source md5 cb7121e6) — parameters (suffix = _without_cusps_withoutNp<3_all_sat)
- `GradientBoosting/CommonPred.ipynb` cell 6 (source md5 7489ba38) — predictions (all_sat=True -> model_MMS_THEMIS_Cluster.pkl)
    - `#for sat, mission in zip(['MMS1','THA','THB','THC','THD','THE','C1','C3'], ['MMS']+['THEMI` → `for sat, mission in zip(['MMS1','THA','THB','THC','THD','THE','C1','C3'], ['MMS']+['THEMIS` (×1)
    - `f'/home/ghisalberti/GradientBoosting/all_pred/` → `f'{OUT}/all_pred/` (×2)
- `GradientBoosting/CommonPred.ipynb` cell 20 (source md5 f55086d0) — BL selection + closest MSP/MSH
    - `#for sat, mission in zip(['MMS1','THA','THB','THC','THD','THE','C1','C3'], ['MMS']+['THEMI` → `#for sat, mission in zip(['THD'], ['THEMIS']):
#for sat, mission in zip(['THA','THB','THC'` (×1)
    - `f'/home/ghisalberti/GradientBoosting/all_pred/` → `f'{OUT}/all_pred/` (×5)
- `GradientBoosting/CommonPred.ipynb` cell 25 (source md5 8104601d) — neighbour medians (_MSP, _MSH columns)
    - `#satellites = ['MMS1','THA','THB','THC','THD','THE','C1','C3']
satellites = ['C1']` → `satellites = ['MMS1','THA','THB','THC','THD','THE','C1','C3']` (×1)
    - `f'/home/ghisalberti/GradientBoosting/all_pred/` → `f'{OUT}/all_pred/` (×5)
- `GradientBoosting/CommonPred.ipynb` cell 41 (source md5 418abfd1) — merge
    - `f'/home/ghisalberti/GradientBoosting/all_pred/` → `f'{OUT}/all_pred/` (×1)
    - `f'/DATA/ghisalberti/Datasets/BL_MMS1_THEMIS_Cluster` → `f'{OUT}/BL_MMS1_THEMIS_Cluster` (×2)
- `GradientBoosting/CommonPred.ipynb` cell 50 (source md5 1447bd23) — OMNI (Safrankova propagation)
    - `f'/DATA/ghisalberti/Datasets/BL_MMS1_THEMIS_Cluster` → `f'{OUT}/BL_MMS1_THEMIS_Cluster` (×1)

Later changes (by hand):
- cell `[from GradientBoosting/CommonPred.ipynb, cell 2]`: function `get_common_features` moved verbatim to
  `blxline/dataframes.py`; the cell now only imports it (`from blxline.dataframes import get_common_features`).

## 04_map_dataset.ipynb
- `ReorderingTemporalData/DepthComputation.ipynb` cell 0 (source md5 0ebc7a4b) — imports
    - `from UTime.GradientBoosting import choose_best_features` → `from blxline.model import choose_best_features` (×1)
    - `from swapp.make_plots.plot_maps import` → `from blxline.maps import` (×1)
- `ReorderingTemporalData/DepthComputation.ipynb` cell 11 (source md5 d76fd77a) — compute_depth, uniformize_locally (get_features_and_weights is unused)
- `ReorderingTemporalData/DepthComputation.ipynb` cell 14 (source md5 3d9cef6d) — diagnostic plots, called by the next cell
- `ReorderingTemporalData/DepthComputation.ipynb` cell 32 (source md5 dfc2fded) — tilt, depth, uniformization
    - `f'/DATA/ghisalberti/Datasets/BL_MMS1_THEMIS_Cluster_for_depth_without_cusps_withoutNp<3_al` → `f'{OUT}/BL_MMS1_THEMIS_Cluster_without_cusps_withoutNp<3_all_sat_1min_2025-05-06.pkl'` (×1)
- `ReorderingTemporalData/DepthComputation.ipynb` cell 35 (source md5 7a0f9ba5) — save the final map dataset
    - `'/home/ghisalberti/BL_data_for_maps_without_cusps_withoutNp<3_all_sat_1min_2025-05-06.pkl'` → `f'{OUT}/BL_data_for_maps_without_cusps_withoutNp<3_all_sat_1min_2025-05-06.pkl'` (×1)

Later changes (by hand):
- cell `[from ReorderingTemporalData/DepthComputation.ipynb, cell 11]`: functions `get_features_and_weights`,
  `compute_depth`, `uniformize_locally` moved verbatim to the new module `blxline/depth.py`; the cell keeps its comment
  and commented-out string and now imports them (`from blxline.depth import ...`).
- cell `[from ReorderingTemporalData/DepthComputation.ipynb, cell 14]`: function `diagnostic` moved verbatim to
  `blxline/depth.py`; the cell keeps `from matplotlib.colors import LogNorm` and now imports it.
