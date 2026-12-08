# RouteRanker — Public Transit Route Intelligence & Optimization Platform

RouteRanker transforms static GTFS transit schedules (Chennai MTC feed) into an interactive decision-support platform combining schedule analytics, clustering, supervised classification, SHAP explainability, geospatial overlap & coverage analysis, and constraint-aware schedule optimization.

## Architecture

```
RouteRanker/
├── MTC_GTFS/                     # Raw GTFS feed (routes, trips, stops, stop_times, calendar)
├── data/
│   ├── processed/                # Cleaned bus GTFS tables (parquet + CSV)
│   └── features/                 # Trip-level, route-level, and clustered feature tables
├── models/                       # Saved scaler, KMeans, DBSCAN, RandomForest, XGBoost artifacts
├── outputs/                      # Precomputed metrics, inference, optimization & recommendations
├── notebooks/                    # Original 7 Google Colab pipeline notebooks
├── src/
│   ├── config.py                 # Paths, exact model feature order, cluster metadata, palette
│   ├── data_loader.py            # Fault-tolerant data/model loaders & master route join
│   ├── data_preprocessing.py     # Raw-to-clean validation & Data Quality audit report
│   ├── feature_engineering.py    # Feature matrix builder & hourly peak/off-peak profiles
│   ├── route_ranking.py          # Transparent 0–100 RouteRanker schedule composite score
│   ├── clustering.py             # K-Means + DBSCAN + PCA projection + nearest-core assignment
│   ├── classification.py         # Leakage-free GroupShuffleSplit evaluation (RF & XGBoost)
│   ├── evaluation.py             # Accuracy, weighted P/R/F1, confusion matrix & reports
│   ├── inference.py              # Single-route & batch prediction with probability outputs
│   ├── explainability.py         # SHAP TreeExplainer global & local route explanations
│   ├── geospatial.py             # Representative stop-sequence extraction & Folium mapping
│   ├── route_overlap.py          # Stop-set overlap, Jaccard similarity & dual-route maps
│   ├── coverage_analysis.py      # cKDTree stop density & buffer coverage gap analysis
│   ├── optimization.py           # Constraint-aware multi-scenario schedule evaluation engine
│   └── recommendations.py        # 8-field explainable route recommendations
└── app/
    ├── app.py                    # Streamlit navigation entrypoint
    ├── styles/theme.css          # Minimal enterprise light theme
    ├── components/ui.py          # Caching wrappers, KPI cards, Plotly layout helpers
    └── pages/
        ├── 1_Network_Overview.py
        ├── 2_Route_Intelligence.py
        ├── 3_ML_Intelligence.py
        ├── 4_Geospatial_Intelligence.py
        └── 5_Optimization_Recommendations.py
```

## Setup & Execution

```bash
pip install -r requirements.txt
streamlit run app/app.py
```

## Dataset Summary

- **Raw GTFS (`MTC_GTFS/`)**: 5,402 routes (4,611 bus `route_type=3`, 791 metro `route_type=1`), 48,435 trips, 6,542 stops, 1,389,081 stop-time rows.
- **Processed Bus Feed (`data/processed/`)**: 4,611 bus routes, 47,047 valid trips, 6,542 stops, 1,360,443 ordered stop-time records.
- **Engineered Features (`data/features/route_features.csv`)**: 3,933 active bus routes across 9 schedule-derived features (`trip_count`, `median_trip_duration_min`, `median_trip_distance_km`, `unique_stops`, `stop_density_per_km`, `scheduled_speed_kmh`, `operating_span_hours`, `peak_departure_share`, `median_headway_min`).

## Machine Learning Methodology

- **Clustering (`models/kmeans.pkl`, `models/dbscan.pkl`, `models/scaler.pkl`)**:
  - **K-Means (`k=3`)**: Selected by silhouette score (`0.235`), partitioning routes into *High-Frequency Trunk* (Cluster 2, 320 routes), *Long-Distance Low-Frequency* (Cluster 0, 1,596 routes), and *Short-Hop Low-Frequency* (Cluster 1, 2,017 routes).
  - **DBSCAN (`eps=1.8`, `min_samples=5`)**: Identifies 2 dense clusters plus 36 outlier routes (`0.92%`). Unseen observations are assigned via documented nearest-core-point Euclidean distance (`<= eps`), never via `dbscan.predict()`.
- **Classification (`models/random_forest.pkl`, `models/xgboost_compat.json`)**:
  - Evaluated on the exact held-out `GroupShuffleSplit(test_size=0.25, random_state=42)` split (`n=984` routes).
  - **Important**: Target labels originate from K-Means cluster IDs, so classifiers verify cluster-boundary reproducibility rather than external ridership performance.
- **Explainability**: `shap.TreeExplainer` computes global feature importance, class-specific summary distributions, and per-route local feature contributions.

## Optimization Methodology

RouteRanker evaluates **Baseline**, **Conservative**, **Increased-Frequency**, **Reduced-Frequency**, **User-Defined**, and **Optimal Feasible** schedule scenarios under a transparent weighted proxy objective (`0–100`):

```
J = 100 * (0.30*S_freq + 0.25*S_headway + 0.20*S_span + 0.15*S_stops + 0.10*(1 - P_duration) - 0.05*P_overlap)
```

Scenarios are audited against operational constraints including headway bounds (`4–180 min`), minimum stop count (`>=2`), headway–span consistency, and implied concurrent vehicle jumps.

## Known Limitations

- Static GTFS schedules contain **no passenger boarding/alighting counts, AFC smart-card taps, or live AVL delay telemetry**.
- Route distances and speeds use straight-line Haversine stop-to-stop paths rather than road-network geometries.
- Single-trip routes (`trip_count == 1`) have undefined headways that were median-imputed (`64.0 min`) during notebook preprocessing; RouteRanker flags these explicitly in scoring, ranking, and recommendations.
- `models/xgboost.pkl` saved in an earlier Colab environment is preserved alongside `models/xgboost_compat.json` for XGBoost 3.x runtime compatibility.
