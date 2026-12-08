"""Central configuration, schemas, and minimal visual palette for RouteRanker."""

from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
RAW_GTFS_DIR = ROOT_DIR / "MTC_GTFS"
DATA_DIR = ROOT_DIR / "data"
PROCESSED_DIR = DATA_DIR / "processed"
FEATURES_DIR = DATA_DIR / "features"
MODELS_DIR = ROOT_DIR / "models"
OUTPUTS_DIR = ROOT_DIR / "outputs"

MODEL_FEATURES = [
    "trip_count",
    "median_trip_duration_min",
    "median_trip_distance_km",
    "unique_stops",
    "stop_density_per_km",
    "scheduled_speed_kmh",
    "operating_span_hours",
    "peak_departure_share",
    "median_headway_min",
]

FEATURE_LABELS = {
    "trip_count": "Scheduled Trips",
    "median_trip_duration_min": "Median Duration (min)",
    "median_trip_distance_km": "Median Distance (km)",
    "unique_stops": "Unique Stops",
    "stop_density_per_km": "Stop Density (/km)",
    "scheduled_speed_kmh": "Scheduled Speed (km/h)",
    "operating_span_hours": "Operating Span (hrs)",
    "peak_departure_share": "Peak Departure Share",
    "median_headway_min": "Median Headway (min)",
}

# Derived from K-Means cluster medians in outputs/cluster_profiles.csv:
# Cluster 2: 67 median trips, 14.25 min headway, 55 min duration, proxy 0.889
# Cluster 0: 4 median trips, 75.0 min headway, 64 min duration, 24.3 km/h speed, proxy 0.667
# Cluster 1: 3 median trips, 64.0 min headway, 26 min duration, 19.3 km/h speed, proxy 0.444
CLUSTER_METADATA = {
    2: {
        "name": "High-Frequency Trunk",
        "tier": "Higher schedule-intensity profile",
        "short": "Trunk / High-Freq",
        "color": "#2563EB",
        "summary": "High scheduled trip volume, short median headways (~14 min), broad operating span.",
    },
    0: {
        "name": "Long-Distance Low-Frequency",
        "tier": "Moderate schedule-intensity profile",
        "short": "Long-Haul / Low-Freq",
        "color": "#0F766E",
        "summary": "Longer corridor durations (~64 min) and higher scheduled speed, with wide headways.",
    },
    1: {
        "name": "Short-Hop Low-Frequency",
        "tier": "Lower schedule-intensity profile",
        "short": "Short-Hop / Low-Freq",
        "color": "#64748B",
        "summary": "Shorter trips (~26 min), lower trip counts, and wide scheduled departure gaps.",
    },
}

ROUTE_TYPE_LABELS = {
    "0": "Tram / Light Rail",
    "1": "Metro / Subway",
    "2": "Rail",
    "3": "Bus",
    "4": "Ferry",
}

PALETTE = {
    "bg": "#F8FAFC",
    "card": "#FFFFFF",
    "ink": "#0F172A",
    "muted": "#64748B",
    "border": "#E2E8F0",
    "accent": "#2563EB",
    "accent_soft": "#DBEAFE",
    "teal": "#0F766E",
    "amber": "#B45309",
    "red": "#B91C1C",
    "slate": "#475569",
}
