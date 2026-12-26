# Spatial-Assistance (MCP Spatial Assistant)

A local **Model Context Protocol (`MCPServer`)** server that equips local Ollama models (such as `qwen2.5:14b`) with deterministic geospatial tools powered by `geopandas`, `shapely`, and `pyproj`.

## Demo

![MCP Spatial Assistant Demo](docs/demo.gif)

- **Recording checklist:** Drag GeoJSON → ask question → inspect tool trace + map update.

## Local-First Privacy

All geospatial datasets, uploaded layers, and exported outputs stay strictly on your local machine inside `SPATIAL_DATA_DIR`. Inference runs locally through Ollama and deterministic Python tooling (`geopandas`, `shapely`, `pyproj`)—user data is never uploaded to external APIs or third-party cloud services.

## Features & Tools

All tools run over `stdio` transport, enforce strict CRS validation, cap preview rows (`SPATIAL_MAX_ROWS`, default `20`), and restrict file access to `SPATIAL_DATA_DIR` (default `./data`):

| Tool | Purpose |
| :--- | :--- |
| `list_layers` | Scans `SPATIAL_DATA_DIR` for `.gpkg`, `.geojson`, `.shp`, and `.parquet` files and returns format, feature count, CRS, and column names. |
| `summarize_layer` | Returns row count, CRS, `is_geographic`, geometry types, bounding box, null counts, and `min`/`max`/`mean`/`median` numeric stats. |
| `spatial_filter` | Validates/reprojects CRS, runs `geopandas.sjoin` (`intersects`, `within`, `contains`), and returns total matched count + capped attribute preview rows (no WKT). |
| `buffer_and_count` | Projects both layers to an automatic metric CRS (local UTM zone or `EPSG:3857` fallback), buffers `layer_a` in meters, and counts intersecting `layer_b` features. |
| `export_subset` | Filters and/or buffers a layer in meters and writes `.gpkg` or `.geojson` output strictly inside `SPATIAL_DATA_DIR/exports/`. |

## Repository Layout

```text
Spatial-Assistance/
├── data/                     # Local geospatial datasets & exports/ (git-ignored)
├── scripts/
│   └── fetch_sample_data.py  # Downloads lightweight public GeoJSON datasets
├── src/
│   └── spatial_mcp/
│       ├── __init__.py
│       ├── models.py         # Pydantic models & schemas
│       ├── server.py         # MCP stdio server
│       ├── tools.py          # Shared deterministic geospatial tools
│       ├── web.py            # Optional FastAPI local web UI
│       └── static/
│           └── index.html    # Single-page MapLibre + chat UI
├── tests/
│   └── test_tools.py         # Pytest unit tests
├── .env.example              # Environment configuration template
├── .gitignore                # Excludes raw geospatial files, .env, caches
├── pyproject.toml            # Project metadata and dependencies
└── README.md
```

## Setup

Create a virtual environment (Python 3.11+ recommended; tested on Python 3.13 on macOS Apple Silicon) and install dependencies:

```bash
python3.13 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

Optionally copy `.env.example` to `.env` and adjust `SPATIAL_DATA_DIR` (defaults to `./data`):

```bash
cp .env.example .env
```

## Quickstart: Local Web UI (No MCP Client Required)

1. **Fetch sample data** (or drag-and-drop your own `.geojson`, `.gpkg`, `.parquet`, or zipped `.shp` in the UI):
   ```bash
   python scripts/fetch_sample_data.py
   ```
2. **Ensure Ollama has `qwen2.5:14b`** running (`ollama serve` & `ollama pull qwen2.5:14b`).
3. **Launch the web UI** (opens `http://127.0.0.1:8000` automatically):
   ```bash
   spatial-mcp-ui
   ```
   *(Or run `python -m spatial_mcp.web`.)*

### Web UI Highlights

- **Full-Bleed Dark-Mode Map**: Built with MapLibre GL JS, floating glassmorphic layer/chat panels, cyan vector overlays, and dark-themed feature attribute popups on click.
- **Basemap Switcher with Previews**: Switch between Carto Dark Matter, Positron, Voyager, Esri Satellite, World Topo, and OpenStreetMap from a visual preview grid.
- **Compact AI Model Popover**: Click the status pill in the top-right header to switch between **Local Ollama**, **Google Gemini**, and **Anthropic Claude**, pick a model, or adjust temperature under **Advanced**.
- **Markdown & Tool Traces**: Assistant responses render formatted lists, bold text, inline code pills, and expandable MCP tool-call execution cards.

## Sample Data

Fetch the two public sample datasets into `./data/`:

```bash
python scripts/fetch_sample_data.py
```

Pass `--force` to re-download existing files.

### Dataset Sources & Licenses

1. **Natural Earth 1:110m Countries** (`ne_110m_admin_0_countries.geojson`)
   - **Source:** `https://raw.githubusercontent.com/nvkelso/natural-earth-vector/master/geojson/ne_110m_admin_0_countries.geojson`
   - **License:** Public Domain (Natural Earth terms of use)
2. **U.S. Census TIGERweb Census Tracts — Washington, D.C.** (`dc_census_tracts.geojson`)
   - **Source:** `https://tigerweb.geo.census.gov/arcgis/rest/services/TIGERweb/Tracts_Blocks/MapServer/0/query?where=STATE%3D%2711%27+AND+COUNTY%3D%27001%27&outFields=GEOID,NAME,BASENAME,AREALAND,AREAWATER,CENTLAT,CENTLON&f=geojson`
   - **License:** Public Domain (U.S. Census Bureau / U.S. Government work)

## Ollama Setup (`qwen2.5:14b`)

Ollama defaults to a `2048`–`4096` token context window, which can truncate MCP tool schemas and multi-step spatial summaries. Bump `num_ctx` to `16384` using a custom `Modelfile`:

1. Pull the base model:
   ```bash
   ollama pull qwen2.5:14b
   ```

2. Create a `Modelfile` (do not commit personal paths) with `num_ctx 16384`:
   ```dockerfile
   FROM qwen2.5:14b
   PARAMETER num_ctx 16384
   PARAMETER temperature 0.1
   ```

3. Build and verify the context-extended model:
   ```bash
   ollama create qwen2.5-spatial:14b -f Modelfile
   ollama show qwen2.5-spatial:14b --modelfile
   ```

Select `qwen2.5-spatial:14b` in your MCP client.

## MCP Client Configuration

Replace `/path/to/Spatial-Assistance` with your local clone path.

### AnythingLLM Desktop

Add this entry to your `anythingllm_mcp_servers.json` configuration:

```json
{
  "mcpServers": {
    "spatial-assistant": {
      "command": "/path/to/Spatial-Assistance/.venv/bin/python",
      "args": ["-m", "spatial_mcp.server"],
      "env": {
        "SPATIAL_DATA_DIR": "/path/to/Spatial-Assistance/data",
        "SPATIAL_MAX_ROWS": "20"
      }
    }
  }
}
```

### Claude Code / Generic `stdio` MCP Clients

Add to `.mcp.json` (or your client's `mcpServers` config):

```json
{
  "mcpServers": {
    "spatial-assistant": {
      "type": "stdio",
      "command": "/path/to/Spatial-Assistance/.venv/bin/spatial-mcp",
      "args": [],
      "env": {
        "SPATIAL_DATA_DIR": "/path/to/Spatial-Assistance/data",
        "SPATIAL_MAX_ROWS": "20"
      }
    }
  }
}
```

## Example Test Prompts (Multi-Step Tool Chaining)

Once `qwen2.5-spatial:14b` is connected to the `spatial-assistant` MCP server, try these prompts against the downloaded sample datasets:

1. **Discovery & Profiling (`list_layers` → `summarize_layer`)**
   > "List all available geospatial layers in my data directory, then summarize `dc_census_tracts.geojson` including its CRS, geometry type, bounding box, and mean land area (`AREALAND`)."

2. **Cross-Layer Spatial Filter (`list_layers` → `spatial_filter`)**
   > "Check which layers exist, then find how many features in `dc_census_tracts.geojson` are `within` `ne_110m_admin_0_countries.geojson` and show me the first 5 matching tract names."

3. **Metric Buffer Analysis (`summarize_layer` → `buffer_and_count`)**
   > "Inspect the CRS of `dc_census_tracts.geojson`, then buffer its tracts by 500 meters in an appropriate metric CRS and count how many features in `ne_110m_admin_0_countries.geojson` intersect the buffered area."

4. **Filter, Buffer & Export (`spatial_filter` → `export_subset`)**
   > "Filter `dc_census_tracts.geojson` to tracts that intersect `ne_110m_admin_0_countries.geojson`, apply a 250-meter buffer, and export the result as a GeoPackage named `dc_tracts_250m`."

## Running Tests

```bash
.venv/bin/pytest -v
```
