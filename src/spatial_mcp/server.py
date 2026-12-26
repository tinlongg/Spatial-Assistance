"""MCP Spatial Assistant server providing deterministic geospatial tools over stdio."""

from __future__ import annotations

import math
import os
from pathlib import Path
from typing import Any, Literal

import geopandas as gpd
import numpy as np
import pandas as pd
import pyogrio
from mcp.server.mcpserver import MCPServer
from mcp.types import ToolAnnotations
from pyproj import CRS

SUPPORTED_EXTENSIONS: frozenset[str] = frozenset({".gpkg", ".geojson", ".shp", ".parquet"})
VALID_PREDICATES: frozenset[str] = frozenset({"intersects", "within", "contains"})
VALID_EXPORT_FORMATS: frozenset[str] = frozenset({"gpkg", "geojson"})
READ_ONLY_ANNOTATIONS = ToolAnnotations(read_only_hint=True, destructive_hint=False, idempotent_hint=True)
WRITE_ANNOTATIONS = ToolAnnotations(read_only_hint=False, destructive_hint=False, idempotent_hint=True)

mcp = MCPServer(
    name="spatial-mcp",
    instructions=(
        "Deterministic geospatial tools backed by GeoPandas, Shapely, and PyProj. "
        "Always inspect available layers with list_layers before querying or buffering."
    ),
)


def get_data_dir() -> Path:
    """Return the resolved root directory allowed for spatial data access."""
    raw = os.environ.get("SPATIAL_DATA_DIR", "./data")
    return Path(raw).expanduser().resolve()


def get_max_rows() -> int:
    """Return the maximum number of preview rows allowed per tool response."""
    raw = os.environ.get("SPATIAL_MAX_ROWS", "20")
    try:
        value = int(raw)
    except ValueError:
        return 20
    return max(1, value)


def resolve_safe_path(user_path: str, must_exist: bool = True) -> Path:
    """Resolve a user-supplied path inside SPATIAL_DATA_DIR, blocking path traversal."""
    if not user_path or not user_path.strip():
        raise ValueError("Path must not be empty.")

    data_dir = get_data_dir()
    candidate = Path(user_path).expanduser()
    resolved = (data_dir / candidate).resolve() if not candidate.is_absolute() else candidate.resolve()

    if not resolved.is_relative_to(data_dir):
        raise ValueError(
            f"Access denied: '{user_path}' resolves outside the allowed data directory ({data_dir})."
        )

    if must_exist and not resolved.exists():
        raise FileNotFoundError(f"Layer not found: '{user_path}' (resolved to {resolved}).")

    return resolved


def resolve_export_path(output_name: str, output_format: str) -> Path:
    """Resolve an export file path strictly inside SPATIAL_DATA_DIR/exports/."""
    if not output_name or not output_name.strip():
        raise ValueError("output_name must not be empty.")
    if output_format not in VALID_EXPORT_FORMATS:
        raise ValueError(
            f"Unsupported export format '{output_format}'. Must be one of {sorted(VALID_EXPORT_FORMATS)}."
        )

    exports_dir = (get_data_dir() / "exports").resolve()
    candidate = Path(output_name).expanduser()
    if candidate.is_absolute():
        raise ValueError(f"Access denied: absolute export paths are not allowed ('{output_name}').")

    expected_suffix = f".{output_format}"
    if candidate.suffix.lower() != expected_suffix:
        candidate = candidate.with_suffix(expected_suffix)

    resolved = (exports_dir / candidate).resolve()
    if not resolved.is_relative_to(exports_dir):
        raise ValueError(
            f"Access denied: '{output_name}' resolves outside the exports directory ({exports_dir})."
        )

    return resolved


def read_vector_layer(path: Path) -> gpd.GeoDataFrame:
    """Read a vector dataset (.gpkg, .geojson, .shp, .parquet) into a GeoDataFrame."""
    suffix = path.suffix.lower()
    if suffix not in SUPPORTED_EXTENSIONS:
        raise ValueError(
            f"Unsupported file format '{suffix}'. Supported formats: {sorted(SUPPORTED_EXTENSIONS)}"
        )

    if suffix == ".parquet":
        return gpd.read_parquet(path)
    return gpd.read_file(path)


def require_crs(gdf: gpd.GeoDataFrame, label: str) -> CRS:
    """Ensure a GeoDataFrame has a defined CRS and return it as a pyproj CRS."""
    if gdf.crs is None:
        raise ValueError(
            f"Layer '{label}' has no CRS defined. Refusing to assume a coordinate reference system."
        )
    return CRS.from_user_input(gdf.crs)


def select_metric_crs(gdf: gpd.GeoDataFrame) -> CRS:
    """Select an appropriate projected metric CRS (local UTM zone or EPSG:3857 fallback)."""
    crs = require_crs(gdf, "layer_a")
    wgs84_gdf = gdf if crs.to_epsg() == 4326 else gdf.to_crs("EPSG:4326")
    minx, miny, maxx, maxy = (float(v) for v in wgs84_gdf.total_bounds)
    center_lon = (minx + maxx) / 2.0
    center_lat = (miny + maxy) / 2.0
    lon_span = maxx - minx
    lat_span = maxy - miny

    if (
        not all(math.isfinite(v) for v in (center_lon, center_lat, lon_span, lat_span))
        or abs(center_lat) > 80.0
        or lon_span > 18.0
        or lat_span > 16.0
    ):
        return CRS.from_epsg(3857)

    zone = max(1, min(60, int((center_lon + 180.0) // 6.0) + 1))
    epsg = (32600 if center_lat >= 0.0 else 32700) + zone
    return CRS.from_epsg(epsg)


def _to_json_scalar(value: Any) -> Any:
    """Convert numpy/pandas scalars and missing values into JSON-serializable Python types."""
    if value is None or value is pd.NA:
        return None
    if isinstance(value, float) and (math.isnan(value) or math.isinf(value)):
        return None
    if isinstance(value, np.generic):
        py_val = value.item()
        if isinstance(py_val, float) and (math.isnan(py_val) or math.isinf(py_val)):
            return None
        return py_val
    if isinstance(value, pd.Timestamp):
        return value.isoformat()
    if pd.isna(value):
        return None
    return value


def _rows_to_preview(gdf: gpd.GeoDataFrame, limit: int) -> list[dict[str, Any]]:
    """Drop geometry and convert up to `limit` rows into JSON-safe dictionaries."""
    geom_col = gdf.geometry.name
    attr_df = gdf.drop(columns=[geom_col], errors="ignore").head(limit)
    records: list[dict[str, Any]] = []
    for row in attr_df.to_dict(orient="records"):
        records.append({str(k): _to_json_scalar(v) for k, v in row.items()})
    return records


def _inspect_layer_metadata(path: Path, data_dir: Path) -> dict[str, Any]:
    """Extract lightweight metadata for a vector file."""
    rel_name = str(path.relative_to(data_dir))
    suffix = path.suffix.lower()

    if suffix == ".parquet":
        gdf = gpd.read_parquet(path)
        return {
            "name": rel_name,
            "format": "parquet",
            "feature_count": int(len(gdf)),
            "crs": str(gdf.crs) if gdf.crs is not None else None,
            "columns": [str(col) for col in gdf.columns if col != gdf.geometry.name],
        }

    info = pyogrio.read_info(path)
    return {
        "name": rel_name,
        "format": suffix.lstrip("."),
        "feature_count": int(info["features"]),
        "crs": info.get("crs"),
        "columns": [str(col) for col in info.get("fields", [])],
    }


@mcp.tool(annotations=READ_ONLY_ANNOTATIONS)
def list_layers(directory: str | None = None) -> dict[str, Any]:
    """Scan the allowed data directory for vector layers (.gpkg, .geojson, .shp, .parquet).

    Returns layer names (relative to SPATIAL_DATA_DIR), file format, feature count,
    CRS string, and attribute column names.
    """
    data_dir = get_data_dir()
    scan_dir = data_dir if directory is None else resolve_safe_path(directory, must_exist=True)
    if not scan_dir.is_dir():
        raise ValueError(f"Target path is not a directory: '{directory}'.")

    files = sorted(
        p for p in scan_dir.rglob("*") if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS
    )
    layers = [_inspect_layer_metadata(p, data_dir) for p in files]
    return {
        "data_directory": str(scan_dir.relative_to(data_dir)) if scan_dir != data_dir else ".",
        "layer_count": len(layers),
        "layers": layers,
    }


@mcp.tool(annotations=READ_ONLY_ANNOTATIONS)
def summarize_layer(layer_path: str) -> dict[str, Any]:
    """Return CRS, geometry types, bounding box, row count, null counts, and numeric stats."""
    resolved = resolve_safe_path(layer_path, must_exist=True)
    gdf = read_vector_layer(resolved)

    geom_types = sorted(gdf.geometry.geom_type.dropna().unique().tolist())
    bounds = [round(float(v), 6) for v in gdf.total_bounds] if len(gdf) > 0 else []

    null_counts = {str(col): int(gdf[col].isna().sum()) for col in gdf.columns}

    numeric_cols = gdf.select_dtypes(include=[np.number]).columns.tolist()
    numeric_summary: dict[str, dict[str, float | None]] = {}
    for col in numeric_cols:
        series = gdf[col].dropna()
        if series.empty:
            numeric_summary[str(col)] = {"min": None, "max": None, "mean": None, "median": None}
        else:
            numeric_summary[str(col)] = {
                "min": round(float(series.min()), 4),
                "max": round(float(series.max()), 4),
                "mean": round(float(series.mean()), 4),
                "median": round(float(series.median()), 4),
            }

    crs_obj = CRS.from_user_input(gdf.crs) if gdf.crs is not None else None
    return {
        "layer_path": str(resolved.relative_to(get_data_dir())),
        "row_count": int(len(gdf)),
        "crs": str(gdf.crs) if gdf.crs is not None else None,
        "is_geographic": bool(crs_obj.is_geographic) if crs_obj is not None else None,
        "geometry_types": geom_types,
        "bbox": bounds,
        "null_counts": null_counts,
        "numeric_summary": numeric_summary,
    }


def _run_spatial_join(
    target_gdf: gpd.GeoDataFrame,
    boundary_gdf: gpd.GeoDataFrame,
    target_label: str,
    boundary_label: str,
    predicate: str,
) -> tuple[gpd.GeoDataFrame, bool]:
    """Validate CRSs, reproject boundary if needed, and return deduplicated sjoin result."""
    if predicate not in VALID_PREDICATES:
        raise ValueError(f"Invalid predicate '{predicate}'. Must be one of {sorted(VALID_PREDICATES)}.")

    target_crs = require_crs(target_gdf, target_label)
    boundary_crs = require_crs(boundary_gdf, boundary_label)

    reprojected = False
    if target_crs != boundary_crs:
        boundary_gdf = boundary_gdf.to_crs(target_crs)
        reprojected = True

    boundary_geom_only = boundary_gdf[[boundary_gdf.geometry.name]]
    joined = gpd.sjoin(target_gdf, boundary_geom_only, how="inner", predicate=predicate)
    joined = joined.drop(columns=["index_right"], errors="ignore")
    joined = joined[~joined.index.duplicated(keep="first")]
    return joined, reprojected


@mcp.tool(annotations=READ_ONLY_ANNOTATIONS)
def spatial_filter(
    target_layer: str,
    boundary_layer: str,
    predicate: Literal["intersects", "within", "contains"] = "intersects",
    limit: int = 20,
) -> dict[str, Any]:
    """Filter target_layer features against boundary_layer using a spatial predicate.

    Validates CRS on both layers, reprojects boundary_layer to target_layer's CRS if needed,
    runs geopandas.sjoin, and returns total_matched plus up to `limit` preview rows without WKT.
    """
    max_rows = get_max_rows()
    effective_limit = min(max(1, limit), max_rows)

    target_path = resolve_safe_path(target_layer, must_exist=True)
    boundary_path = resolve_safe_path(boundary_layer, must_exist=True)

    target_gdf = read_vector_layer(target_path)
    boundary_gdf = read_vector_layer(boundary_path)

    joined, reprojected = _run_spatial_join(
        target_gdf, boundary_gdf, target_layer, boundary_layer, predicate
    )

    total_matched = int(len(joined))
    preview_rows = _rows_to_preview(joined, effective_limit)

    return {
        "target_layer": str(target_path.relative_to(get_data_dir())),
        "boundary_layer": str(boundary_path.relative_to(get_data_dir())),
        "predicate": predicate,
        "crs": str(target_gdf.crs),
        "reprojected_boundary": reprojected,
        "total_matched": total_matched,
        "returned_count": len(preview_rows),
        "limit_applied": effective_limit,
        "preview_rows": preview_rows,
    }


@mcp.tool(annotations=READ_ONLY_ANNOTATIONS)
def buffer_and_count(
    layer_a: str,
    layer_b: str,
    distance_m: float,
) -> dict[str, Any]:
    """Project both layers to a metric CRS, buffer layer_a by distance_m meters, and count intersecting layer_b features."""
    if distance_m <= 0:
        raise ValueError("distance_m must be strictly positive (> 0).")

    path_a = resolve_safe_path(layer_a, must_exist=True)
    path_b = resolve_safe_path(layer_b, must_exist=True)

    gdf_a = read_vector_layer(path_a)
    gdf_b = read_vector_layer(path_b)

    require_crs(gdf_a, layer_a)
    require_crs(gdf_b, layer_b)

    metric_crs = select_metric_crs(gdf_a)
    gdf_a_metric = gdf_a.to_crs(metric_crs)
    gdf_b_metric = gdf_b.to_crs(metric_crs)

    buffered_a = gdf_a_metric[[gdf_a_metric.geometry.name]].copy()
    buffered_a[buffered_a.geometry.name] = buffered_a.geometry.buffer(distance_m)

    joined = gpd.sjoin(
        gdf_b_metric[[gdf_b_metric.geometry.name]],
        buffered_a,
        how="inner",
        predicate="intersects",
    )
    unique_b_count = int(joined.index.nunique())

    return {
        "layer_a": str(path_a.relative_to(get_data_dir())),
        "layer_b": str(path_b.relative_to(get_data_dir())),
        "distance_m": float(distance_m),
        "metric_crs": metric_crs.to_string(),
        "layer_a_feature_count": int(len(gdf_a)),
        "layer_b_feature_count": int(len(gdf_b)),
        "intersecting_layer_b_count": unique_b_count,
    }


@mcp.tool(annotations=WRITE_ANNOTATIONS)
def export_subset(
    target_layer: str,
    output_name: str,
    boundary_layer: str | None = None,
    predicate: Literal["intersects", "within", "contains"] = "intersects",
    buffer_distance_m: float | None = None,
    output_format: Literal["gpkg", "geojson"] = "gpkg",
) -> dict[str, Any]:
    """Filter and/or buffer target_layer and save the result inside SPATIAL_DATA_DIR/exports/."""
    target_path = resolve_safe_path(target_layer, must_exist=True)
    result_gdf = read_vector_layer(target_path)
    target_crs = require_crs(result_gdf, target_layer)

    if boundary_layer is not None:
        boundary_path = resolve_safe_path(boundary_layer, must_exist=True)
        boundary_gdf = read_vector_layer(boundary_path)
        result_gdf, _ = _run_spatial_join(
            result_gdf, boundary_gdf, target_layer, boundary_layer, predicate
        )

    if buffer_distance_m is not None:
        if buffer_distance_m <= 0:
            raise ValueError("buffer_distance_m must be strictly positive (> 0).")
        if not result_gdf.empty:
            metric_crs = select_metric_crs(result_gdf)
            buffered_metric = result_gdf.to_crs(metric_crs)
            buffered_metric[buffered_metric.geometry.name] = buffered_metric.geometry.buffer(
                buffer_distance_m
            )
            result_gdf = buffered_metric.to_crs(target_crs)

    out_path = resolve_export_path(output_name, output_format)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    driver = "GPKG" if output_format == "gpkg" else "GeoJSON"
    result_gdf.to_file(out_path, driver=driver)

    return {
        "output_path": str(out_path.relative_to(get_data_dir())),
        "format": output_format,
        "feature_count": int(len(result_gdf)),
        "crs": str(result_gdf.crs),
        "buffered_meters": float(buffer_distance_m) if buffer_distance_m is not None else None,
    }


def main() -> None:
    """Run the Spatial MCP server over stdio transport."""
    mcp.run(transport="stdio")


if __name__ == "__main__":
    main()
