"""Pydantic response and structured error schemas for Spatial MCP tools."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


class ToolError(BaseModel):
    """Structured, LLM-friendly error returned instead of raw tracebacks."""

    error: str
    hint: str | None = None
    available_options: list[str] | None = None


class LayerMetadata(BaseModel):
    """Lightweight metadata for a single vector layer in SPATIAL_DATA_DIR."""

    name: str
    format: str
    feature_count: int
    crs: str | None = None
    columns: list[str] = Field(default_factory=list)


class ListLayersResponse(BaseModel):
    """Response schema for `list_layers`."""

    data_directory: str
    layer_count: int
    layers: list[LayerMetadata]


class NumericStats(BaseModel):
    """Summary statistics for a numeric attribute column."""

    min: float | None = None
    max: float | None = None
    mean: float | None = None
    median: float | None = None


class SummarizeLayerResponse(BaseModel):
    """Response schema for `summarize_layer`."""

    layer_path: str
    row_count: int
    crs: str | None = None
    is_geographic: bool | None = None
    geometry_types: list[str]
    bbox: list[float]
    null_counts: dict[str, int]
    numeric_summary: dict[str, NumericStats]
    invalid_geometry_count: int = 0
    empty_geometry_count: int = 0


class SpatialFilterResponse(BaseModel):
    """Response schema for `spatial_filter`."""

    target_layer: str
    boundary_layer: str
    predicate: str
    crs: str
    reprojected_boundary: bool
    total_matched: int
    returned_count: int
    limit_applied: int
    preview_rows: list[dict[str, Any]]
    target_geometries_repaired: int = 0
    target_geometries_dropped: int = 0
    boundary_geometries_repaired: int = 0
    boundary_geometries_dropped: int = 0


class BufferAndCountResponse(BaseModel):
    """Response schema for `buffer_and_count`."""

    layer_a: str
    layer_b: str
    distance_m: float
    metric_crs: str
    layer_a_feature_count: int
    layer_b_feature_count: int
    intersecting_layer_b_count: int
    layer_a_geometries_repaired: int = 0
    layer_a_geometries_dropped: int = 0
    layer_b_geometries_repaired: int = 0
    layer_b_geometries_dropped: int = 0


class AttributeFilterResponse(BaseModel):
    """Response schema for `attribute_filter`."""

    layer_path: str
    column: str
    operator: str
    value: str | int | float
    total_matched: int
    returned_count: int
    limit_applied: int
    preview_rows: list[dict[str, Any]]


class ExportSubsetResponse(BaseModel):
    """Response schema for `export_subset`."""

    output_path: str
    format: str
    feature_count: int
    crs: str
    buffered_meters: float | None = None
    geometries_repaired: int = 0
    geometries_dropped: int = 0
