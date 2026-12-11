# Flood Susceptibility Mapping with Machine Learning — Manipur Valley

Machine learning flood susceptibility mapping for the valley districts of Manipur, India, using four classifiers: Random Forest (RF), XGBoost, k-Nearest Neighbours (KNN) and Naive Bayes (NB). Inputs are a Sentinel-1 SAR-derived flood inventory and 14 conditioning factors.

The repository contains the original **R** workflow used in the study and a **Python** re-implementation of it, with improvements.

Related publication: *Hydro-Geomorphological Flood Susceptibility Modelling using SAR and Machine Learning; A case study of Manipur Valley*, Advances in Space Research (2026). https://doi.org/10.1016/j.asr.2026.09.082

<!-- Add your map here after uploading the PNG to the figures folder:
![RF flood susceptibility](figures/RF_flood_probability.png)
-->

## Repository structure

```
├── GEE/                Google Earth Engine script for flood extent (flood inventory)
│   └── flood_extent_S1.js
├── R/                  Original R (caret) scripts used in the study
│   ├── FS_RF.R
│   ├── FS_XGBoost.R
│   ├── FS_KNN.R
│   └── FS_NB.R
├── python/             Python re-implementation
│   ├── common.py       settings + shared steps (data prep, evaluation, mapping)
│   ├── model_RF.py
│   ├── model_XGBoost.py
│   ├── model_KNN.py
│   └── model_NB.py
├── figures/            Example output maps
└── requirements.txt
```

## Flood inventory (Google Earth Engine)

`GEE/flood_extent_S1.js` maps flood extent by Sentinel-1 SAR change detection:
1. Before and after flood VH backscatter images
2. Speckle filter
3. After/before ratio with threshold
4. Removal of permanent water (JRC Global Surface Water), isolated pixels and slopes ≥ 5°
5. Export of flood pixels (GeoTIFF), flood polygons (shapefile) and the before/after SAR images (GeoTIFF)

The flood pixels were used to create the flood points of the inventory.

To run it, paste the script into the GEE Code Editor (code.earthengine.google.com), replace the study area asset path and the dates, click **Run**, then start the export in the **Tasks** tab.

## Conditioning factors

Elevation, slope, aspect, curvature, topographic position index (TPI), convergence index (CI), topographic wetness index (TWI), stream power index (SPI), distance to river, rainfall, NDVI, land use/land cover, lithology, distance to road.

## Method

1. Flood (1) and non-flood (0) points, split into training and testing sets
2. Aspect grouped into 8 compass classes and land cover one-hot encoded; min-max scaling
3. Hyperparameter tuning with repeated k-fold cross-validation
4. Validation on the independent test set: accuracy, Cohen's kappa, sensitivity, specificity, ROC/AUC
5. Each tuned model is refit on all points and predicts a flood probability map (GeoTIFF)

## Running the Python version

```
conda create -n flood -c conda-forge python=3.11 numpy pandas scikit-learn xgboost rasterio matplotlib spyder
conda activate flood
cd python
python model_RF.py
```

Data paths are set at the top of `python/common.py` (default `D:/Folder/`); in the R scripts they appear as `D:/Folder/...`.

**Inputs:**
- `Training.csv` and `Testing.csv` in `D:/Folder/`: label column (`Training` / `Testing`: 1 = flood, 0 = non-flood) plus one column per factor, named as in `common.py`. Factor values are extracted at the points in ArcGIS/QGIS.
- One GeoTIFF per factor in `D:/Folder/` (ASPECT.tif, SLOPE.tif, ...)

**Outputs:** saved in `outputs/`: performance metrics, ROC curve, variable importance, and the flood probability GeoTIFF/PNG for each model.

Input data are not included in this repository.

## Differences between the R and Python versions

| | R version | Python version |
|---|---|---|
| Scaling | train, test and raster each scaled by their own min/max | all scaled with the training min/max |
| Categorical rasters | bilinear resampling | nearest-neighbour resampling |
| Dummy columns | removed by column position | fixed category lists |
| AUC | test AUC typed in legend | computed and saved automatically |
| Naive Bayes | klaR kernel NB | custom kernel NB with the same bandwidth rule |

Because of these corrections, Python results may differ slightly from the R results.

## Acknowledgement

The R workflow is adapted from landslide susceptibility scripts by **Omar AlThuwaynee** (caret-based RF, XGBoost, KNN and NB, 2019–2020). It was re-purposed for flood susceptibility with flood-specific conditioning factors and a SAR-derived flood inventory. The Python version is a re-implementation by Oinam Nivia.

The Google Earth Engine flood extent script is adapted from the **UN-SPIDER Recommended Practice** on flood mapping with Sentinel-1 SAR data (2019).

## Author

Oinam Nivia — niviaoinam20@gmail.com · [Google Scholar](https://scholar.google.com/citations?user=HQCwolkAAAAJ&hl=en)
