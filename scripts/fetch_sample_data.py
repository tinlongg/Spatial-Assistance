"""Download lightweight public geospatial sample datasets into SPATIAL_DATA_DIR (default: ./data)."""

from __future__ import annotations

import argparse
import os
from dataclasses import dataclass
from pathlib import Path

import geopandas as gpd
import httpx


@dataclass(frozen=True)
class SampleDataset:
    """Metadata for a public sample dataset."""

    name: str
    filename: str
    url: str
    description: str


DATASETS: tuple[SampleDataset, ...] = (
    SampleDataset(
        name="Natural Earth 1:110m Countries",
        filename="ne_110m_admin_0_countries.geojson",
        url=(
            "https://raw.githubusercontent.com/nvkelso/natural-earth-vector/"
            "master/geojson/ne_110m_admin_0_countries.geojson"
        ),
        description="Global country boundaries (1:110m scale, Public Domain)",
    ),
    SampleDataset(
        name="U.S. Census TIGERweb Tracts (Washington, D.C.)",
        filename="dc_census_tracts.geojson",
        url=(
            "https://tigerweb.geo.census.gov/arcgis/rest/services/TIGERweb/"
            "Tracts_Blocks/MapServer/0/query"
            "?where=STATE%3D%2711%27+AND+COUNTY%3D%27001%27"
            "&outFields=GEOID,NAME,BASENAME,AREALAND,AREAWATER,CENTLAT,CENTLON"
            "&f=geojson"
        ),
        description="District of Columbia census tracts from U.S. Census TIGERweb (Public Domain)",
    ),
)


def resolve_data_dir() -> Path:
    """Return the target data directory from SPATIAL_DATA_DIR or ./data."""
    raw_dir = os.environ.get("SPATIAL_DATA_DIR", "./data")
    return Path(raw_dir).expanduser().resolve()


def format_size(num_bytes: int) -> str:
    """Format byte size into a human-readable string."""
    size = float(num_bytes)
    for unit in ("B", "KB", "MB", "GB"):
        if size < 1024.0 or unit == "GB":
            return f"{size:.1f} {unit}"
        size /= 1024.0
    return f"{num_bytes} B"


def download_dataset(client: httpx.Client, dataset: SampleDataset, dest_dir: Path, force: bool) -> Path:
    """Download a dataset to dest_dir unless it already exists and force is False."""
    dest_path = dest_dir / dataset.filename
    if dest_path.exists() and not force:
        print(f"[skip] {dataset.filename} already exists (use --force to re-download)")
        return dest_path

    print(f"[fetch] {dataset.name} -> {dest_path.name}")
    response = client.get(dataset.url)
    response.raise_for_status()

    # Validate JSON/GeoJSON structure before writing to disk
    payload = response.json()
    if payload.get("type") != "FeatureCollection" or not payload.get("features"):
        raise ValueError(f"Unexpected GeoJSON payload from {dataset.url}")

    dest_path.write_bytes(response.content)
    return dest_path


def summarize_dataset(path: Path) -> None:
    """Load a vector dataset with GeoPandas and print a concise summary."""
    gdf = gpd.read_file(path)
    geom_types = ", ".join(sorted(gdf.geometry.geom_type.dropna().unique().tolist()))
    crs_str = str(gdf.crs) if gdf.crs is not None else "None"
    file_size = format_size(path.stat().st_size)
    print(
        f"  -> {path.name}: rows={len(gdf)}, crs={crs_str}, "
        f"geometry=[{geom_types}], size={file_size}"
    )


def main() -> None:
    """CLI entry point for fetching sample datasets."""
    parser = argparse.ArgumentParser(description="Fetch public geospatial sample datasets.")
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-download datasets even if they already exist locally.",
    )
    args = parser.parse_args()

    data_dir = resolve_data_dir()
    data_dir.mkdir(parents=True, exist_ok=True)
    print(f"Target data directory: {data_dir}")

    with httpx.Client(timeout=30.0, follow_redirects=True) as client:
        for dataset in DATASETS:
            path = download_dataset(client, dataset, data_dir, force=args.force)
            summarize_dataset(path)


if __name__ == "__main__":
    main()
