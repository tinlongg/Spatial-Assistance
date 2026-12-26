"""Unit tests for spatial_mcp tools, Pydantic schemas, and safety invariants."""

from __future__ import annotations

from pathlib import Path

import geopandas as gpd
import pytest
from pyproj import Transformer
from shapely.geometry import Point, Polygon, box

from spatial_mcp.models import (
    BufferAndCountResponse,
    ExportSubsetResponse,
    ListLayersResponse,
    SpatialFilterResponse,
    SummarizeLayerResponse,
    ToolError,
)
from spatial_mcp.server import (
    attribute_filter,
    buffer_and_count,
    export_subset,
    list_layers,
    spatial_filter,
    summarize_layer,
)


@pytest.fixture()
def spatial_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Create an isolated SPATIAL_DATA_DIR with synthetic test layers."""
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    monkeypatch.setenv("SPATIAL_DATA_DIR", str(data_dir))
    monkeypatch.delenv("SPATIAL_MAX_ROWS", raising=False)

    # 35 points in EPSG:4326 inside a 1x1 deg box around Washington, D.C.
    points = [Point(-77.05 + i * 0.001, 38.90) for i in range(35)]
    pts_gdf = gpd.GeoDataFrame(
        {"idx": list(range(35)), "label": [f"pt_{i}" for i in range(35)]},
        geometry=points,
        crs="EPSG:4326",
    )
    pts_gdf.to_file(data_dir / "points_wgs84.geojson", driver="GeoJSON")

    # Boundary polygon in EPSG:32618 (UTM Zone 18N) covering those points
    poly_wgs84 = gpd.GeoDataFrame(
        {"name": ["dc_box"]},
        geometry=[box(-77.10, 38.85, -76.95, 38.95)],
        crs="EPSG:4326",
    )
    poly_utm = poly_wgs84.to_crs("EPSG:32618")
    poly_utm.to_file(data_dir / "boundary_utm18n.gpkg", driver="GPKG")

    # Layer with no CRS defined (Shapefile without .prj)
    no_crs_gdf = gpd.GeoDataFrame({"id": [1]}, geometry=[Point(-77.0, 38.9)])
    no_prj_path = data_dir / "missing_crs.shp"
    no_crs_gdf.to_file(no_prj_path)
    prj_file = no_prj_path.with_suffix(".prj")
    if prj_file.exists():
        prj_file.unlink()

    return data_dir


def test_list_and_summarize_layers(spatial_env: Path) -> None:
    listed = list_layers()
    parsed_list = ListLayersResponse(**listed)
    names = {layer.name for layer in parsed_list.layers}
    assert "points_wgs84.geojson" in names
    assert "boundary_utm18n.gpkg" in names

    summary = summarize_layer("points_wgs84.geojson")
    parsed_summary = SummarizeLayerResponse(**summary)
    assert parsed_summary.row_count == 35
    assert parsed_summary.crs == "EPSG:4326"
    assert parsed_summary.is_geographic is True
    assert parsed_summary.geometry_types == ["Point"]
    assert parsed_summary.numeric_summary["idx"].min == 0.0
    assert parsed_summary.numeric_summary["idx"].max == 34.0
    assert parsed_summary.invalid_geometry_count == 0
    assert parsed_summary.empty_geometry_count == 0


def test_crs_mismatch_reprojection_and_missing_crs(spatial_env: Path) -> None:
    # target is EPSG:4326, boundary is EPSG:32618 -> should reproject boundary cleanly
    res = spatial_filter(
        target_layer="points_wgs84.geojson",
        boundary_layer="boundary_utm18n.gpkg",
        predicate="within",
        limit=10,
    )
    parsed = SpatialFilterResponse(**res)
    assert parsed.reprojected_boundary is True
    assert parsed.crs == "EPSG:4326"
    assert parsed.total_matched == 35
    assert parsed.returned_count == 10

    # Missing CRS (.shp without .prj) must return structured ToolError
    err_filter = ToolError(**spatial_filter("missing_crs.shp", "boundary_utm18n.gpkg"))
    assert "no CRS defined" in err_filter.error
    assert err_filter.hint is not None

    err_buffer = ToolError(**buffer_and_count("missing_crs.shp", "boundary_utm18n.gpkg", distance_m=500.0))
    assert "no CRS defined" in err_buffer.error
    assert err_buffer.hint is not None


def test_buffer_distance_accuracy_in_meters(spatial_env: Path) -> None:
    # Construct two points in EPSG:32618 separated by exactly 1000 meters, then save as EPSG:4326
    to_wgs84 = Transformer.from_crs("EPSG:32618", "EPSG:4326", always_xy=True)
    x0, y0 = 323000.0, 4307000.0
    lon0, lat0 = to_wgs84.transform(x0, y0)
    lon1, lat1 = to_wgs84.transform(x0 + 1000.0, y0)

    gpd.GeoDataFrame({"id": [1]}, geometry=[Point(lon0, lat0)], crs="EPSG:4326").to_file(
        spatial_env / "origin.geojson", driver="GeoJSON"
    )
    gpd.GeoDataFrame({"id": [2]}, geometry=[Point(lon1, lat1)], crs="EPSG:4326").to_file(
        spatial_env / "target_1km.geojson", driver="GeoJSON"
    )

    within_900 = BufferAndCountResponse(
        **buffer_and_count("origin.geojson", "target_1km.geojson", distance_m=900.0)
    )
    assert within_900.metric_crs == "EPSG:32618"
    assert within_900.intersecting_layer_b_count == 0

    within_1100 = BufferAndCountResponse(
        **buffer_and_count("origin.geojson", "target_1km.geojson", distance_m=1100.0)
    )
    assert within_1100.metric_crs == "EPSG:32618"
    assert within_1100.intersecting_layer_b_count == 1

    err_zero = ToolError(**buffer_and_count("origin.geojson", "target_1km.geojson", distance_m=0.0))
    assert "strictly positive" in err_zero.error
    assert err_zero.hint is not None


def test_invalid_and_empty_geometry_cleanup(spatial_env: Path) -> None:
    # Self-intersecting bowtie polygon + empty geometry + valid point
    bowtie = Polygon([(-77.06, 38.89), (-77.02, 38.91), (-77.02, 38.89), (-77.06, 38.91), (-77.06, 38.89)])
    assert not bowtie.is_valid

    dirty_gdf = gpd.GeoDataFrame(
        {"name": ["bowtie", "empty_geom"]},
        geometry=[bowtie, Point()],
        crs="EPSG:4326",
    )
    dirty_gdf.to_file(spatial_env / "dirty_boundary.gpkg", driver="GPKG")

    summary = SummarizeLayerResponse(**summarize_layer("dirty_boundary.gpkg"))
    assert summary.invalid_geometry_count == 1
    assert summary.empty_geometry_count == 1

    filtered = SpatialFilterResponse(
        **spatial_filter(
            target_layer="points_wgs84.geojson",
            boundary_layer="dirty_boundary.gpkg",
            predicate="intersects",
        )
    )
    assert filtered.boundary_geometries_repaired == 1
    assert filtered.boundary_geometries_dropped == 1
    assert filtered.total_matched > 0

    buffered = BufferAndCountResponse(
        **buffer_and_count("dirty_boundary.gpkg", "points_wgs84.geojson", distance_m=100.0)
    )
    assert buffered.layer_a_geometries_repaired == 1
    assert buffered.layer_a_geometries_dropped == 1
    assert buffered.intersecting_layer_b_count > 0

    exported = ExportSubsetResponse(
        **export_subset(
            target_layer="dirty_boundary.gpkg",
            output_name="cleaned_boundary",
            output_format="gpkg",
        )
    )
    assert exported.geometries_repaired == 1
    assert exported.geometries_dropped == 1
    assert exported.feature_count == 1


def test_structured_error_hints(spatial_env: Path) -> None:
    # Misspelled layer name returns available layers
    missing_res = summarize_layer("point_wgs84_typo.geojson")
    missing_err = ToolError(**missing_res)
    assert "not found" in missing_err.error.lower()
    assert missing_err.hint is not None
    assert missing_err.available_options is not None
    assert "points_wgs84.geojson" in missing_err.available_options

    # Bad column name returns available_columns
    col_res = attribute_filter("points_wgs84.geojson", column="nonexistent", operator="==", value="1")
    col_err = ToolError(**col_res)
    assert "not found" in col_err.error.lower()
    assert col_err.available_options == ["idx", "label"]

    # Invalid predicate returns supported predicates
    pred_res = spatial_filter(
        "points_wgs84.geojson",
        "boundary_utm18n.gpkg",
        predicate="overlaps",  # type: ignore[arg-type]
    )
    pred_err = ToolError(**pred_res)
    assert "Invalid predicate" in pred_err.error
    assert pred_err.available_options == ["contains", "intersects", "within"]


def test_row_capping_and_no_geometry_in_preview(spatial_env: Path) -> None:
    res = spatial_filter(
        target_layer="points_wgs84.geojson",
        boundary_layer="boundary_utm18n.gpkg",
        predicate="intersects",
        limit=100,
    )
    assert res["total_matched"] == 35
    assert res["limit_applied"] == 20
    assert res["returned_count"] == 20
    assert all("geometry" not in row for row in res["preview_rows"])


def test_path_traversal_blocking(spatial_env: Path, tmp_path: Path) -> None:
    outside_file = tmp_path / "secret.geojson"
    gpd.GeoDataFrame({"a": [1]}, geometry=[Point(0, 0)], crs="EPSG:4326").to_file(
        outside_file, driver="GeoJSON"
    )

    for res in (
        summarize_layer("../secret.geojson"),
        summarize_layer(str(outside_file)),
        list_layers(".."),
        export_subset("points_wgs84.geojson", output_name="../escape", output_format="gpkg"),
        export_subset(
            "points_wgs84.geojson",
            output_name=str(tmp_path / "escape.geojson"),
            output_format="geojson",
        ),
    ):
        err = ToolError(**res)
        assert "Access denied" in err.error
        assert err.hint is not None


def test_export_subset_gpkg_and_geojson(spatial_env: Path) -> None:
    gpkg_res = export_subset(
        target_layer="points_wgs84.geojson",
        output_name="dc_points_buffered",
        boundary_layer="boundary_utm18n.gpkg",
        predicate="within",
        buffer_distance_m=250.0,
        output_format="gpkg",
    )
    assert gpkg_res["output_path"] == "exports/dc_points_buffered.gpkg"
    assert gpkg_res["feature_count"] == 35
    assert gpkg_res["buffered_meters"] == 250.0

    exported_gpkg = gpd.read_file(spatial_env / "exports" / "dc_points_buffered.gpkg")
    assert len(exported_gpkg) == 35
    assert exported_gpkg.geometry.geom_type.unique().tolist() == ["Polygon"]

    geojson_res = export_subset(
        target_layer="points_wgs84.geojson",
        output_name="dc_points.geojson",
        output_format="geojson",
    )
    assert geojson_res["output_path"] == "exports/dc_points.geojson"
    assert (spatial_env / "exports" / "dc_points.geojson").exists()


def test_attribute_filter_and_export_where(spatial_env: Path) -> None:
    filtered = attribute_filter("points_wgs84.geojson", column="idx", operator=">=", value=30)
    assert filtered["total_matched"] == 5
    assert filtered["returned_count"] == 5

    exported = export_subset(
        target_layer="points_wgs84.geojson",
        output_name="idx_gt_30",
        where_column="idx",
        where_operator=">",
        where_value="31",
        output_format="geojson",
    )
    assert exported["feature_count"] == 3
    gdf_out = gpd.read_file(spatial_env / "exports" / "idx_gt_30.geojson")
    assert len(gdf_out) == 3
