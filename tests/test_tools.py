"""Unit tests for spatial_mcp.server tools and safety invariants."""

from __future__ import annotations

from pathlib import Path

import geopandas as gpd
import pytest
from pyproj import Transformer
from shapely.geometry import Point, box

from spatial_mcp.server import (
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

    # Layer with no CRS defined
    no_crs_gdf = gpd.GeoDataFrame({"id": [1]}, geometry=[Point(-77.0, 38.9)])
    no_crs_gdf.to_file(data_dir / "no_crs.geojson", driver="GeoJSON")
    # GeoJSON defaults to CRS84 on read in some GDAL builds, so also create a Shapefile without .prj
    no_prj_path = data_dir / "missing_crs.shp"
    no_crs_gdf.to_file(no_prj_path)
    prj_file = no_prj_path.with_suffix(".prj")
    if prj_file.exists():
        prj_file.unlink()

    return data_dir


def test_list_and_summarize_layers(spatial_env: Path) -> None:
    listed = list_layers()
    names = {layer["name"] for layer in listed["layers"]}
    assert "points_wgs84.geojson" in names
    assert "boundary_utm18n.gpkg" in names

    summary = summarize_layer("points_wgs84.geojson")
    assert summary["row_count"] == 35
    assert summary["crs"] == "EPSG:4326"
    assert summary["is_geographic"] is True
    assert summary["geometry_types"] == ["Point"]
    assert summary["numeric_summary"]["idx"]["min"] == 0.0
    assert summary["numeric_summary"]["idx"]["max"] == 34.0


def test_crs_mismatch_reprojection_and_missing_crs(spatial_env: Path) -> None:
    # target is EPSG:4326, boundary is EPSG:32618 -> should reproject boundary cleanly
    res = spatial_filter(
        target_layer="points_wgs84.geojson",
        boundary_layer="boundary_utm18n.gpkg",
        predicate="within",
        limit=10,
    )
    assert res["reprojected_boundary"] is True
    assert res["crs"] == "EPSG:4326"
    assert res["total_matched"] == 35
    assert res["returned_count"] == 10

    # Missing CRS (.shp without .prj) must be rejected
    with pytest.raises(ValueError, match="no CRS defined"):
        spatial_filter("missing_crs.shp", "boundary_utm18n.gpkg")

    with pytest.raises(ValueError, match="no CRS defined"):
        buffer_and_count("missing_crs.shp", "boundary_utm18n.gpkg", distance_m=500.0)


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

    within_900 = buffer_and_count("origin.geojson", "target_1km.geojson", distance_m=900.0)
    assert within_900["metric_crs"] == "EPSG:32618"
    assert within_900["intersecting_layer_b_count"] == 0

    within_1100 = buffer_and_count("origin.geojson", "target_1km.geojson", distance_m=1100.0)
    assert within_1100["intersecting_layer_b_count"] == 1

    with pytest.raises(ValueError, match="strictly positive"):
        buffer_and_count("origin.geojson", "target_1km.geojson", distance_m=0.0)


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

    with pytest.raises(ValueError, match="Access denied"):
        summarize_layer("../secret.geojson")

    with pytest.raises(ValueError, match="Access denied"):
        summarize_layer(str(outside_file))

    with pytest.raises(ValueError, match="Access denied"):
        list_layers("..")

    with pytest.raises(ValueError, match="Access denied"):
        export_subset("points_wgs84.geojson", output_name="../escape", output_format="gpkg")

    with pytest.raises(ValueError, match="Access denied"):
        export_subset(
            "points_wgs84.geojson",
            output_name=str(tmp_path / "escape.geojson"),
            output_format="geojson",
        )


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
