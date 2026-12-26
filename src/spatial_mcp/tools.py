"""Deterministic geospatial tools backed by GeoPandas, Shapely, and PyProj."""

from __future__ import annotations

import math
import os
from pathlib import Path
from typing import Any, Callable, Literal

import geopandas as gpd
import numpy as np
import pandas as pd
import pyogrio
from pyproj import CRS

from spatial_mcp.models import (
    AttributeFilterResponse,
    BufferAndCountResponse,
    ExportSubsetResponse,
    LayerMetadata,
    ListLayersResponse,
    NumericStats,
    SpatialFilterResponse,
    SummarizeLayerResponse,
    ToolError,
)

SUPPORTED_EXTENSIONS: frozenset[str] = frozenset({".gpkg", ".geojson", ".shp", ".parquet"})
VALID_PREDICATES: frozenset[str] = frozenset({"intersects", "within", "contains"})
VALID_EXPORT_FORMATS: frozenset[str] = frozenset({"gpkg", "geojson"})
VALID_OPERATORS: frozenset[str] = frozenset({"==", "!=", ">", ">=", "<", "<=", "contains"})


class _ToolStructuredError(Exception):
    """Internal exception carrying LLM-friendly hint and available options."""

    def __init__(
        self,
        error: str,
        hint: str | None = None,
        available_options: list[str] | None = None,
    ) -> None:
        super().__init__(error)
        self.error = error
        self.hint = hint
        self.available_options = available_options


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


def _list_available_layer_names(limit: int = 50) -> list[str]:
    """Return sorted relative layer names inside SPATIAL_DATA_DIR for error hints."""
    data_dir = get_data_dir()
    if not data_dir.exists():
        return []
    files = sorted(
        str(p.relative_to(data_dir))
        for p in data_dir.rglob("*")
        if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS
    )
    return files[:limit]


def _error_response(exc: Exception) -> dict[str, Any]:
    """Convert an internal or validation exception into a structured ToolError dict."""
    if isinstance(exc, _ToolStructuredError):
        return ToolError(
            error=exc.error,
            hint=exc.hint,
            available_options=exc.available_options,
        ).model_dump()

    msg = str(exc)
    if isinstance(exc, FileNotFoundError):
        return ToolError(
            error=msg,
            hint="Call list_layers() to see available layer names in SPATIAL_DATA_DIR.",
            available_options=_list_available_layer_names(),
        ).model_dump()

    hint: str | None = None
    if "no CRS defined" in msg:
        hint = "Assign or reproject the layer with a valid CRS (e.g., EPSG:4326) before spatial operations."
    elif "Access denied" in msg:
        hint = "Use a relative path inside SPATIAL_DATA_DIR."

    return ToolError(error=msg, hint=hint).model_dump()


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
        raise _ToolStructuredError(
            error=f"Unsupported export format '{output_format}'.",
            hint="Use one of the supported export formats.",
            available_options=sorted(VALID_EXPORT_FORMATS),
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
        raise _ToolStructuredError(
            error=f"Unsupported file format '{suffix}'.",
            hint="Provide a vector layer with a supported extension.",
            available_options=sorted(SUPPORTED_EXTENSIONS),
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
    """Select an appropriate projected metric CRS (local UTM zone from centroid or EPSG:3857 fallback)."""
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


def _clean_geometries(gdf: gpd.GeoDataFrame) -> tuple[gpd.GeoDataFrame, int, int]:
    """Drop null/empty geometries and repair invalid geometries using make_valid().

    Returns (cleaned_gdf, repaired_count, dropped_count).
    """
    if gdf.empty:
        return gdf, 0, 0

    geom_col = gdf.geometry.name
    geom = gdf[geom_col]
    missing_or_empty = geom.isna() | geom.is_empty
    dropped_count = int(missing_or_empty.sum())
    cleaned = gdf[~missing_or_empty].copy()

    if cleaned.empty:
        return cleaned, 0, dropped_count

    invalid_mask = ~cleaned.geometry.is_valid
    repaired_count = 0
    if invalid_mask.any():
        cleaned.loc[invalid_mask, geom_col] = cleaned.loc[invalid_mask, geom_col].make_valid()
        still_bad = (
            cleaned[geom_col].isna() | cleaned[geom_col].is_empty | (~cleaned.geometry.is_valid)
        )
        bad_after_repair = int(still_bad.sum())
        repaired_count = int(invalid_mask.sum()) - bad_after_repair
        if bad_after_repair > 0:
            dropped_count += bad_after_repair
            cleaned = cleaned[~still_bad].copy()

    return cleaned, max(0, repaired_count), dropped_count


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
    """Drop all geometry columns and convert up to `limit` rows into JSON-safe dictionaries."""
    geom_cols = [
        col
        for col in gdf.columns
        if col == gdf.geometry.name or isinstance(gdf[col].dtype, gpd.array.GeometryDtype)
    ]
    attr_df = gdf.drop(columns=geom_cols, errors="ignore").head(limit)
    records: list[dict[str, Any]] = []
    for row in attr_df.to_dict(orient="records"):
        records.append({str(k): _to_json_scalar(v) for k, v in row.items()})
    return records


def _inspect_layer_metadata(path: Path, data_dir: Path) -> LayerMetadata:
    """Extract lightweight metadata for a vector file."""
    rel_name = str(path.relative_to(data_dir))
    suffix = path.suffix.lower()

    if suffix == ".parquet":
        gdf = gpd.read_parquet(path)
        return LayerMetadata(
            name=rel_name,
            format="parquet",
            feature_count=int(len(gdf)),
            crs=str(gdf.crs) if gdf.crs is not None else None,
            columns=[str(col) for col in gdf.columns if col != gdf.geometry.name],
        )

    info = pyogrio.read_info(path)
    return LayerMetadata(
        name=rel_name,
        format=suffix.lstrip("."),
        feature_count=int(info["features"]),
        crs=info.get("crs"),
        columns=[str(col) for col in info.get("fields", [])],
    )


def _run_spatial_join(
    target_gdf: gpd.GeoDataFrame,
    boundary_gdf: gpd.GeoDataFrame,
    target_label: str,
    boundary_label: str,
    predicate: str,
) -> tuple[gpd.GeoDataFrame, bool]:
    """Validate CRSs, reproject boundary if needed, and return deduplicated sjoin result."""
    if predicate not in VALID_PREDICATES:
        raise _ToolStructuredError(
            error=f"Invalid predicate '{predicate}'.",
            hint="Choose one of the supported spatial predicates.",
            available_options=sorted(VALID_PREDICATES),
        )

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


def list_layers(directory: str | None = None) -> dict[str, Any]:
    """Scan the allowed data directory for vector layers (.gpkg, .geojson, .shp, .parquet).

    Returns layer names (relative to SPATIAL_DATA_DIR), file format, feature count,
    CRS string, and attribute column names.
    """
    try:
        data_dir = get_data_dir()
        data_dir.mkdir(parents=True, exist_ok=True)
        scan_dir = data_dir if directory is None else resolve_safe_path(directory, must_exist=True)
        if not scan_dir.is_dir():
            raise ValueError(f"Target path is not a directory: '{directory}'.")

        files = sorted(
            p for p in scan_dir.rglob("*") if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS
        )
        layers = [_inspect_layer_metadata(p, data_dir) for p in files]
        return ListLayersResponse(
            data_directory=str(scan_dir.relative_to(data_dir)) if scan_dir != data_dir else ".",
            layer_count=len(layers),
            layers=layers,
        ).model_dump()
    except (_ToolStructuredError, FileNotFoundError, ValueError) as exc:
        return _error_response(exc)


def summarize_layer(layer_path: str) -> dict[str, Any]:
    """Return CRS, geometry types, bounding box, row count, null counts, and numeric stats."""
    try:
        resolved = resolve_safe_path(layer_path, must_exist=True)
        gdf = read_vector_layer(resolved)

        geom = gdf.geometry
        empty_mask = geom.isna() | geom.is_empty
        empty_geometry_count = int(empty_mask.sum())
        non_empty = gdf[~empty_mask]
        invalid_geometry_count = int((~non_empty.geometry.is_valid).sum()) if not non_empty.empty else 0

        geom_types = sorted(gdf.geometry.geom_type.dropna().unique().tolist())
        bounds = [round(float(v), 6) for v in gdf.total_bounds] if len(gdf) > 0 else []

        null_counts = {str(col): int(gdf[col].isna().sum()) for col in gdf.columns}

        numeric_cols = gdf.select_dtypes(include=[np.number]).columns.tolist()
        numeric_summary: dict[str, NumericStats] = {}
        for col in numeric_cols:
            series = gdf[col].dropna()
            if series.empty:
                numeric_summary[str(col)] = NumericStats()
            else:
                numeric_summary[str(col)] = NumericStats(
                    min=round(float(series.min()), 4),
                    max=round(float(series.max()), 4),
                    mean=round(float(series.mean()), 4),
                    median=round(float(series.median()), 4),
                )

        crs_obj = CRS.from_user_input(gdf.crs) if gdf.crs is not None else None
        return SummarizeLayerResponse(
            layer_path=str(resolved.relative_to(get_data_dir())),
            row_count=int(len(gdf)),
            crs=str(gdf.crs) if gdf.crs is not None else None,
            is_geographic=bool(crs_obj.is_geographic) if crs_obj is not None else None,
            geometry_types=geom_types,
            bbox=bounds,
            null_counts=null_counts,
            numeric_summary=numeric_summary,
            invalid_geometry_count=invalid_geometry_count,
            empty_geometry_count=empty_geometry_count,
        ).model_dump()
    except (_ToolStructuredError, FileNotFoundError, ValueError) as exc:
        return _error_response(exc)


def spatial_filter(
    target_layer: str,
    boundary_layer: str,
    predicate: Literal["intersects", "within", "contains"] = "intersects",
    limit: int = 20,
) -> dict[str, Any]:
    """Filter target_layer features against boundary_layer using a spatial predicate.

    Validates CRS on both layers, cleans invalid/empty geometries, reprojects boundary_layer
    to target_layer's CRS if needed, runs geopandas.sjoin, and returns total_matched plus
    up to `limit` preview rows without WKT.
    """
    try:
        max_rows = get_max_rows()
        effective_limit = min(max(1, limit), max_rows)

        target_path = resolve_safe_path(target_layer, must_exist=True)
        boundary_path = resolve_safe_path(boundary_layer, must_exist=True)

        target_gdf = read_vector_layer(target_path)
        boundary_gdf = read_vector_layer(boundary_path)

        require_crs(target_gdf, target_layer)
        require_crs(boundary_gdf, boundary_layer)

        target_gdf, target_repaired, target_dropped = _clean_geometries(target_gdf)
        boundary_gdf, boundary_repaired, boundary_dropped = _clean_geometries(boundary_gdf)

        joined, reprojected = _run_spatial_join(
            target_gdf, boundary_gdf, target_layer, boundary_layer, predicate
        )

        total_matched = int(len(joined))
        preview_rows = _rows_to_preview(joined, effective_limit)

        return SpatialFilterResponse(
            target_layer=str(target_path.relative_to(get_data_dir())),
            boundary_layer=str(boundary_path.relative_to(get_data_dir())),
            predicate=predicate,
            crs=str(target_gdf.crs),
            reprojected_boundary=reprojected,
            total_matched=total_matched,
            returned_count=len(preview_rows),
            limit_applied=effective_limit,
            preview_rows=preview_rows,
            target_geometries_repaired=target_repaired,
            target_geometries_dropped=target_dropped,
            boundary_geometries_repaired=boundary_repaired,
            boundary_geometries_dropped=boundary_dropped,
        ).model_dump()
    except (_ToolStructuredError, FileNotFoundError, ValueError) as exc:
        return _error_response(exc)


def buffer_and_count(
    layer_a: str,
    layer_b: str,
    distance_m: float,
) -> dict[str, Any]:
    """Project both layers to a metric CRS, buffer layer_a by distance_m meters, and count intersecting layer_b features."""
    try:
        if distance_m <= 0:
            raise _ToolStructuredError(
                error="distance_m must be strictly positive (> 0).",
                hint="Provide a positive buffer distance in meters.",
            )

        path_a = resolve_safe_path(layer_a, must_exist=True)
        path_b = resolve_safe_path(layer_b, must_exist=True)

        gdf_a = read_vector_layer(path_a)
        gdf_b = read_vector_layer(path_b)

        require_crs(gdf_a, layer_a)
        require_crs(gdf_b, layer_b)

        gdf_a, a_repaired, a_dropped = _clean_geometries(gdf_a)
        gdf_b, b_repaired, b_dropped = _clean_geometries(gdf_b)

        metric_crs = select_metric_crs(gdf_a)
        if gdf_a.empty or gdf_b.empty:
            unique_b_count = 0
        else:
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

        return BufferAndCountResponse(
            layer_a=str(path_a.relative_to(get_data_dir())),
            layer_b=str(path_b.relative_to(get_data_dir())),
            distance_m=float(distance_m),
            metric_crs=metric_crs.to_string(),
            layer_a_feature_count=int(len(gdf_a)),
            layer_b_feature_count=int(len(gdf_b)),
            intersecting_layer_b_count=unique_b_count,
            layer_a_geometries_repaired=a_repaired,
            layer_a_geometries_dropped=a_dropped,
            layer_b_geometries_repaired=b_repaired,
            layer_b_geometries_dropped=b_dropped,
        ).model_dump()
    except (_ToolStructuredError, FileNotFoundError, ValueError) as exc:
        return _error_response(exc)


def _apply_attribute_filter(
    gdf: gpd.GeoDataFrame,
    column: str,
    operator: str,
    value: str | int | float,
) -> gpd.GeoDataFrame:
    """Filter a GeoDataFrame by a single column comparison."""
    if operator not in VALID_OPERATORS:
        raise _ToolStructuredError(
            error=f"Invalid operator '{operator}'.",
            hint="Choose one of the supported comparison operators.",
            available_options=sorted(VALID_OPERATORS),
        )

    available_columns = [str(c) for c in gdf.columns if c != gdf.geometry.name]
    if column not in gdf.columns or column == gdf.geometry.name:
        raise _ToolStructuredError(
            error=f"Column '{column}' not found.",
            hint="Choose one of the available attribute columns.",
            available_options=available_columns,
        )

    series = gdf[column]
    if operator == "contains":
        mask = series.astype(str).str.contains(str(value), case=False, na=False)
        return gdf[mask]

    cmp_val: Any = value
    if pd.api.types.is_numeric_dtype(series):
        try:
            cmp_val = float(value)
        except (TypeError, ValueError) as exc:
            raise _ToolStructuredError(
                error=f"Column '{column}' is numeric; cannot compare with '{value}'.",
                hint="Provide a numeric value for this column or use operator='contains'.",
            ) from exc

    ops = {
        "==": series == cmp_val,
        "!=": series != cmp_val,
        ">": series > cmp_val,
        ">=": series >= cmp_val,
        "<": series < cmp_val,
        "<=": series <= cmp_val,
    }
    return gdf[ops[operator].fillna(False)]


def attribute_filter(
    layer_path: str,
    column: str,
    operator: Literal["==", "!=", ">", ">=", "<", "<=", "contains"],
    value: str | int | float,
    limit: int = 20,
) -> dict[str, Any]:
    """Filter a layer's features by an attribute condition and return total_matched + preview rows."""
    try:
        resolved = resolve_safe_path(layer_path, must_exist=True)
        gdf = read_vector_layer(resolved)
        filtered = _apply_attribute_filter(gdf, column, operator, value)

        effective_limit = min(max(1, limit), get_max_rows())
        preview_rows = _rows_to_preview(filtered, effective_limit)
        return AttributeFilterResponse(
            layer_path=str(resolved.relative_to(get_data_dir())),
            column=column,
            operator=operator,
            value=value,
            total_matched=int(len(filtered)),
            returned_count=len(preview_rows),
            limit_applied=effective_limit,
            preview_rows=preview_rows,
        ).model_dump()
    except (_ToolStructuredError, FileNotFoundError, ValueError) as exc:
        return _error_response(exc)


def export_subset(
    target_layer: str,
    output_name: str,
    boundary_layer: str | None = None,
    predicate: Literal["intersects", "within", "contains"] = "intersects",
    buffer_distance_m: float | None = None,
    where_column: str | None = None,
    where_operator: Literal["==", "!=", ">", ">=", "<", "<=", "contains"] | None = None,
    where_value: str | int | float | None = None,
    output_format: Literal["gpkg", "geojson"] = "gpkg",
) -> dict[str, Any]:
    """Filter (spatially and/or by attribute) and/or buffer target_layer, saving inside SPATIAL_DATA_DIR/exports/."""
    try:
        target_path = resolve_safe_path(target_layer, must_exist=True)
        result_gdf = read_vector_layer(target_path)
        target_crs = require_crs(result_gdf, target_layer)

        result_gdf, repaired_count, dropped_count = _clean_geometries(result_gdf)

        if where_column is not None or where_operator is not None or where_value is not None:
            if where_column is None or where_operator is None or where_value is None:
                raise _ToolStructuredError(
                    error="where_column, where_operator, and where_value must all be provided together.",
                    hint="Provide all three where_* arguments or omit all of them.",
                )
            result_gdf = _apply_attribute_filter(result_gdf, where_column, where_operator, where_value)

        if boundary_layer is not None:
            boundary_path = resolve_safe_path(boundary_layer, must_exist=True)
            boundary_gdf = read_vector_layer(boundary_path)
            require_crs(boundary_gdf, boundary_layer)
            boundary_gdf, _, _ = _clean_geometries(boundary_gdf)
            result_gdf, _ = _run_spatial_join(
                result_gdf, boundary_gdf, target_layer, boundary_layer, predicate
            )

        if buffer_distance_m is not None:
            if buffer_distance_m <= 0:
                raise _ToolStructuredError(
                    error="buffer_distance_m must be strictly positive (> 0).",
                    hint="Provide a positive buffer distance in meters.",
                )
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

        return ExportSubsetResponse(
            output_path=str(out_path.relative_to(get_data_dir())),
            format=output_format,
            feature_count=int(len(result_gdf)),
            crs=str(result_gdf.crs),
            buffered_meters=float(buffer_distance_m) if buffer_distance_m is not None else None,
            geometries_repaired=repaired_count,
            geometries_dropped=dropped_count,
        ).model_dump()
    except (_ToolStructuredError, FileNotFoundError, ValueError) as exc:
        return _error_response(exc)


TOOL_FUNCTIONS: dict[str, Callable[..., dict[str, Any]]] = {
    "list_layers": list_layers,
    "summarize_layer": summarize_layer,
    "attribute_filter": attribute_filter,
    "spatial_filter": spatial_filter,
    "buffer_and_count": buffer_and_count,
    "export_subset": export_subset,
}
