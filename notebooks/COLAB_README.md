# RouteRanker — Colab notebooks

## Run order
1. `01_data_inspection.ipynb`
2. `02_preprocessing.ipynb`
3. `03_feature_engineering.ipynb`
4. `04_eda.ipynb`
5. `05_kmeans_dbscan.ipynb`
6. `06_xgboost_randomforest.ipynb`
7. `07_optimization.ipynb`

## Setup
- Upload/extract the MTC bus-only GTFS files into Google Drive.
- Each notebook mounts Drive and creates `RouteRanker/data/{raw,processed,features}`, `models`, and `outputs`.
- Edit `GTFS_DIR` in the setup cell of each notebook. It must point to the directory containing `routes.txt`, `trips.txt`, `stops.txt`, `stop_times.txt`, and `calendar.txt`.
- `calendar_dates.txt` is optional.
- Run all cells in each notebook in order.

## Important methodological limits
- This implementation is configured for MTC buses only. Filter `route_type=3`; inspect the feed before changing `BUS_ROUTE_TYPES`. Do not include CMRL/metro/intermodal records.
- GTFS describes scheduled service, not actual passenger counts, occupancy, delays, or traffic. The efficiency classes are schedule-derived proxy classes. Do not label them as actual overcrowded/balanced/underutilized routes.
- Estimated route distance is calculated from consecutive stop coordinates using haversine distance. It is not official shape geometry.
- DBSCAN is exploratory and does not provide a native `predict` method for unseen samples.
- Optimization scores are transparent scenario proxies. Validate any proposed frequency/stop changes with demand, operator constraints, and field data before operational use.
- Photon/OSRM calls in notebook 07 are optional and use public demo services with rate/usage limits.

## Generated artifacts
- `data/processed/`: cleaned GTFS tables
- `data/features/`: route and trip feature tables, clustering output
- `models/`: scaler, KMeans, DBSCAN, Random Forest, XGBoost artifacts
- `outputs/`: EDA summaries, metrics, route inference, scenario comparison, recommendations, map HTML
