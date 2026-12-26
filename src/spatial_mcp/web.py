"""Optional local FastAPI web interface for the MCP Spatial Assistant."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import threading
import time
import webbrowser
import zipfile
from pathlib import Path, PurePosixPath
from typing import Any, Literal

import httpx
import uvicorn
from dotenv import load_dotenv
from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel, Field

from spatial_mcp.tools import (
    TOOL_FUNCTIONS,
    get_data_dir,
    list_layers,
    read_vector_layer,
    require_crs,
    resolve_safe_path,
)

load_dotenv()

STATIC_DIR = Path(__file__).resolve().parent / "static"
ALLOWED_UPLOAD_EXTENSIONS = frozenset({".geojson", ".gpkg", ".parquet", ".zip"})
MAX_UPLOAD_BYTES = 100 * 1024 * 1024  # 100 MB
UPLOAD_CHUNK_SIZE = 1024 * 1024  # 1 MB
MAX_TOOL_STEPS = 5
DEFAULT_OLLAMA_URL = "http://localhost:11434"
DEFAULT_OLLAMA_MODEL = "qwen2.5:14b"

SYSTEM_PROMPT = (
    "You are a helpful geospatial assistant with deterministic Python spatial tools. "
    "Always inspect available layers with `list_layers` before referencing filenames unless the user "
    "already gave exact layer names. Never fabricate coordinates, counts, or CRS values—use the tools. "
    "When the user asks to highlight or filter features by an attribute (e.g. AREAWATER > 75000), "
    "use `attribute_filter` and/or `export_subset` with `where_column`, `where_operator`, `where_value`, "
    "and `output_format='geojson'` so the map UI automatically displays the filtered subset. "
    "Keep responses concise and cite exact numbers from tool outputs."
)

OLLAMA_TOOLS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "list_layers",
            "description": "Scan the allowed data directory for vector layers (.gpkg, .geojson, .shp, .parquet).",
            "parameters": {
                "type": "object",
                "properties": {
                    "directory": {
                        "type": "string",
                        "description": "Optional subdirectory inside SPATIAL_DATA_DIR to scan.",
                    }
                },
                "required": [],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "summarize_layer",
            "description": "Return CRS, geometry types, bounding box, row count, null counts, and numeric stats for a layer.",
            "parameters": {
                "type": "object",
                "properties": {
                    "layer_path": {
                        "type": "string",
                        "description": "Relative path to the layer inside SPATIAL_DATA_DIR (e.g. 'dc_census_tracts.geojson').",
                    }
                },
                "required": ["layer_path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "attribute_filter",
            "description": "Filter a layer by an attribute condition (==, !=, >, >=, <, <=, contains) and return matched count + preview rows.",
            "parameters": {
                "type": "object",
                "properties": {
                    "layer_path": {"type": "string", "description": "Relative path to the layer."},
                    "column": {"type": "string", "description": "Attribute column name to filter on."},
                    "operator": {
                        "type": "string",
                        "enum": ["==", "!=", ">", ">=", "<", "<=", "contains"],
                        "description": "Comparison operator.",
                    },
                    "value": {"type": "string", "description": "Comparison value (numeric or text)."},
                    "limit": {"type": "integer", "description": "Max preview rows to return (default 20)."},
                },
                "required": ["layer_path", "column", "operator", "value"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "spatial_filter",
            "description": "Filter target_layer features against boundary_layer using a spatial predicate (intersects, within, contains).",
            "parameters": {
                "type": "object",
                "properties": {
                    "target_layer": {"type": "string", "description": "Relative path to target layer."},
                    "boundary_layer": {"type": "string", "description": "Relative path to boundary layer."},
                    "predicate": {
                        "type": "string",
                        "enum": ["intersects", "within", "contains"],
                        "description": "Spatial predicate to evaluate (default: intersects).",
                    },
                    "limit": {
                        "type": "integer",
                        "description": "Maximum preview rows to return (capped at SPATIAL_MAX_ROWS, default 20).",
                    },
                },
                "required": ["target_layer", "boundary_layer"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "buffer_and_count",
            "description": "Project both layers to a metric CRS, buffer layer_a by distance_m meters, and count intersecting layer_b features.",
            "parameters": {
                "type": "object",
                "properties": {
                    "layer_a": {"type": "string", "description": "Relative path to layer to buffer."},
                    "layer_b": {"type": "string", "description": "Relative path to layer to count intersections against."},
                    "distance_m": {"type": "number", "description": "Buffer distance in meters (> 0)."},
                },
                "required": ["layer_a", "layer_b", "distance_m"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "export_subset",
            "description": "Filter and/or buffer target_layer and save the result as .gpkg or .geojson inside exports/.",
            "parameters": {
                "type": "object",
                "properties": {
                    "target_layer": {"type": "string", "description": "Relative path to target layer."},
                    "output_name": {"type": "string", "description": "Output filename (saved inside exports/)."},
                    "boundary_layer": {"type": "string", "description": "Optional boundary layer for spatial filtering."},
                    "predicate": {
                        "type": "string",
                        "enum": ["intersects", "within", "contains"],
                        "description": "Spatial predicate if boundary_layer is provided.",
                    },
                    "buffer_distance_m": {
                        "type": "number",
                        "description": "Optional positive buffer distance in meters.",
                    },
                    "where_column": {"type": "string", "description": "Optional attribute column to filter on before exporting."},
                    "where_operator": {
                        "type": "string",
                        "enum": ["==", "!=", ">", ">=", "<", "<=", "contains"],
                        "description": "Comparison operator for where_column.",
                    },
                    "where_value": {"type": "string", "description": "Comparison value for where_column."},
                    "output_format": {
                        "type": "string",
                        "enum": ["gpkg", "geojson"],
                        "description": "Output format (default: gpkg).",
                    },
                },
                "required": ["target_layer", "output_name"],
            },
        },
    },
]

app = FastAPI(title="MCP Spatial Assistant Web UI", version="0.1.0")


class ChatMessage(BaseModel):
    role: str
    content: str


class ChatRequest(BaseModel):
    message: str = Field(..., min_length=1)
    history: list[ChatMessage] = Field(default_factory=list)
    provider: Literal["ollama", "gemini", "claude"] = "ollama"
    model: str | None = None
    api_key: str | None = None


def get_ollama_url() -> str:
    return os.environ.get("OLLAMA_BASE_URL", DEFAULT_OLLAMA_URL).rstrip("/")


def get_ollama_model() -> str:
    return os.environ.get("OLLAMA_MODEL", DEFAULT_OLLAMA_MODEL)


@app.get("/")
async def index() -> FileResponse:
    """Serve the single-page web UI."""
    index_path = STATIC_DIR / "index.html"
    if not index_path.exists():
        raise HTTPException(status_code=404, detail="UI index.html not found.")
    return FileResponse(index_path)


@app.get("/api/health")
async def health_check() -> dict[str, Any]:
    """Check if Ollama is reachable and the configured model is pulled."""
    ollama_url = get_ollama_url()
    target_model = get_ollama_model()
    try:
        async with httpx.AsyncClient(timeout=3.0) as client:
            resp = await client.get(f"{ollama_url}/api/tags")
            resp.raise_for_status()
            models = [m.get("name", "") for m in resp.json().get("models", [])]
    except Exception as exc:
        return {
            "ollama_running": False,
            "model_available": False,
            "target_model": target_model,
            "available_models": [],
            "warning": (
                f"Ollama is not reachable at {ollama_url} ({exc}). "
                "Start it with `ollama serve` to enable chat."
            ),
        }

    base_name = target_model.split(":")[0]
    model_available = target_model in models or any(
        m == target_model or m.startswith(f"{base_name}:") for m in models
    )
    warning = None
    if not model_available:
        warning = (
            f"Model '{target_model}' is not pulled in Ollama yet. "
            f"Run `ollama pull {target_model}` to enable chat."
        )

    return {
        "ollama_running": True,
        "model_available": model_available,
        "target_model": target_model,
        "available_models": models,
        "env_keys": {
            "gemini": bool(os.environ.get("GEMINI_API_KEY")),
            "claude": bool(os.environ.get("ANTHROPIC_API_KEY")),
        },
        "warning": warning,
    }


@app.get("/api/layers")
def api_list_layers() -> dict[str, Any]:
    """List vector layers in SPATIAL_DATA_DIR (including exports/)."""
    result = list_layers()
    for layer in result["layers"]:
        layer["is_export"] = str(layer["name"]).replace("\\", "/").startswith("exports/")
    return result


@app.delete("/api/layers/{filename:path}")
def api_delete_layer(filename: str) -> dict[str, str]:
    """Delete a vector layer inside SPATIAL_DATA_DIR (including shapefile sidecars)."""
    try:
        resolved = resolve_safe_path(filename, must_exist=True)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    if not resolved.is_file():
        raise HTTPException(status_code=400, detail="Target is not a file.")

    if resolved.suffix.lower() == ".shp":
        for ext in (".dbf", ".shx", ".prj", ".cpg", ".sbn", ".sbx", ".qix"):
            resolved.with_suffix(ext).unlink(missing_ok=True)
    resolved.unlink()
    return {"deleted": filename}


@app.post("/api/upload")
async def api_upload_layer(file: UploadFile = File(...)) -> dict[str, Any]:
    """Upload a .geojson, .gpkg, .parquet, or zipped .shp into SPATIAL_DATA_DIR."""
    if not file.filename:
        raise HTTPException(status_code=400, detail="Missing filename.")

    safe_name = Path(file.filename).name
    suffix = Path(safe_name).suffix.lower()
    if suffix not in ALLOWED_UPLOAD_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type '{suffix}'. Allowed: {sorted(ALLOWED_UPLOAD_EXTENSIONS)}",
        )

    data_dir = get_data_dir()
    data_dir.mkdir(parents=True, exist_ok=True)
    dest_path = (data_dir / safe_name).resolve()
    if not dest_path.is_relative_to(data_dir):
        raise HTTPException(status_code=400, detail="Invalid filename.")

    total_bytes = 0
    try:
        with dest_path.open("wb") as buffer:
            while chunk := await file.read(UPLOAD_CHUNK_SIZE):
                total_bytes += len(chunk)
                if total_bytes > MAX_UPLOAD_BYTES:
                    raise HTTPException(
                        status_code=413,
                        detail=(
                            f"File exceeds maximum upload size of "
                            f"{MAX_UPLOAD_BYTES // (1024 * 1024)} MB."
                        ),
                    )
                buffer.write(chunk)
    except HTTPException:
        dest_path.unlink(missing_ok=True)
        raise

    if suffix == ".zip":
        extract_dir = (data_dir / dest_path.stem).resolve()
        if not extract_dir.is_relative_to(data_dir):
            dest_path.unlink(missing_ok=True)
            raise HTTPException(status_code=400, detail="Invalid archive name.")
        extract_dir.mkdir(parents=True, exist_ok=True)
        try:
            with zipfile.ZipFile(dest_path, "r") as zf:
                for member in zf.infolist():
                    norm_name = member.filename.replace("\\", "/")
                    posix_path = PurePosixPath(norm_name)
                    is_symlink = ((member.external_attr >> 16) & 0o170000) == 0o120000
                    if (
                        is_symlink
                        or posix_path.is_absolute()
                        or ".." in posix_path.parts
                        or not (extract_dir / norm_name).resolve().is_relative_to(extract_dir)
                    ):
                        raise HTTPException(
                            status_code=400,
                            detail=f"Unsafe path inside zip archive: '{member.filename}'.",
                        )
                zf.extractall(extract_dir)
            shp_files = list(extract_dir.rglob("*.shp"))
            if not shp_files:
                raise HTTPException(status_code=400, detail="Zip archive does not contain a .shp file.")
            gdf = read_vector_layer(shp_files[0])
            uploaded_rel = str(shp_files[0].relative_to(data_dir))
        except HTTPException:
            shutil.rmtree(extract_dir, ignore_errors=True)
            raise
        except Exception as exc:
            shutil.rmtree(extract_dir, ignore_errors=True)
            raise HTTPException(status_code=400, detail=f"Invalid shapefile archive: {exc}") from exc
        finally:
            dest_path.unlink(missing_ok=True)

        return {"uploaded": uploaded_rel, "feature_count": int(len(gdf))}

    try:
        gdf = read_vector_layer(dest_path)
    except Exception as exc:
        dest_path.unlink(missing_ok=True)
        raise HTTPException(status_code=400, detail=f"Failed to read uploaded layer: {exc}") from exc

    return {"uploaded": safe_name, "feature_count": int(len(gdf))}


@app.get("/api/geojson/{filename:path}")
def api_get_geojson(
    filename: str,
    max_features: int = Query(default=500, ge=1, le=2000),
) -> JSONResponse:
    """Serve a layer as simplified, capped WGS84 GeoJSON for live MapLibre preview."""
    try:
        resolved = resolve_safe_path(filename, must_exist=True)
        gdf = read_vector_layer(resolved)
        crs = require_crs(gdf, filename)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    total_features = int(len(gdf))
    if crs.to_epsg() != 4326:
        gdf = gdf.to_crs("EPSG:4326")

    preview_gdf = gdf.head(max_features).copy()
    if total_features > 100 and not preview_gdf.empty:
        preview_gdf[preview_gdf.geometry.name] = preview_gdf.geometry.simplify(
            0.0005, preserve_topology=True
        )

    for col in preview_gdf.columns:
        if col != preview_gdf.geometry.name and str(preview_gdf[col].dtype).startswith("datetime"):
            preview_gdf[col] = preview_gdf[col].astype(str)

    geojson_data = json.loads(preview_gdf.to_json())
    headers = {
        "X-Total-Features": str(total_features),
        "X-Returned-Features": str(len(preview_gdf)),
    }
    return JSONResponse(content=geojson_data, headers=headers)


def _execute_tool(
    tool_name: str,
    args: dict[str, Any],
    tool_trace: list[dict[str, Any]],
    exported_layers: list[str],
) -> dict[str, Any]:
    """Execute a registered geospatial tool and record its timed trace."""
    started = time.perf_counter()
    func = TOOL_FUNCTIONS.get(tool_name)
    ok = False
    if func is None:
        result: dict[str, Any] = {"error": f"Unknown tool '{tool_name}'."}
    else:
        try:
            result = func(**args)
            ok = not (isinstance(result, dict) and "error" in result)
            if ok and tool_name == "export_subset" and "output_path" in result:
                exported_layers.append(result["output_path"])
        except Exception as exc:
            result = {"error": str(exc)}

    duration_ms = round((time.perf_counter() - started) * 1000, 2)
    tool_trace.append(
        {
            "name": tool_name,
            "args": args,
            "duration_ms": duration_ms,
            "ok": ok,
        }
    )
    return result


def _max_steps_response(
    tool_trace: list[dict[str, Any]],
    exported_layers: list[str],
) -> dict[str, Any]:
    """Return a graceful summary when the tool-calling loop hits MAX_TOOL_STEPS."""
    steps_summary = (
        ", ".join(f"{t['name']} ({'ok' if t['ok'] else 'error'})" for t in tool_trace)
        or "none"
    )
    answer = (
        f"Stopped after reaching the maximum of {MAX_TOOL_STEPS} tool-calling steps. "
        f"Tools executed: {steps_summary}."
    )
    if exported_layers:
        answer += f" Exported layers: {', '.join(exported_layers)}."
    return {
        "answer": answer,
        "tool_trace": tool_trace,
        "exported_layers": exported_layers,
    }


async def _run_ollama_chat(
    req: ChatRequest, model: str
) -> dict[str, Any]:
    """Run tool-calling chat loop against local Ollama."""
    ollama_url = get_ollama_url()
    messages: list[dict[str, Any]] = [{"role": "system", "content": SYSTEM_PROMPT}]
    for item in req.history[-10:]:
        messages.append({"role": item.role, "content": item.content})
    messages.append({"role": "user", "content": req.message})

    tool_trace: list[dict[str, Any]] = []
    exported_layers: list[str] = []

    async with httpx.AsyncClient(timeout=httpx.Timeout(300.0, connect=10.0)) as client:
        for _ in range(MAX_TOOL_STEPS):
            try:
                resp = await client.post(
                    f"{ollama_url}/api/chat",
                    json={
                        "model": model,
                        "messages": messages,
                        "tools": OLLAMA_TOOLS,
                        "stream": False,
                        "options": {"num_ctx": 16384, "temperature": 0},
                    },
                )
                resp.raise_for_status()
            except httpx.HTTPError as exc:
                err_detail = str(exc) or type(exc).__name__
                raise HTTPException(
                    status_code=503,
                    detail=(
                        f"Ollama request failed ({err_detail}). "
                        f"Ensure Ollama is running and '{model}' is pulled."
                    ),
                ) from exc

            data = resp.json()
            assistant_msg = data.get("message", {})
            messages.append(assistant_msg)

            requested_calls = assistant_msg.get("tool_calls") or []
            if not requested_calls:
                return {
                    "answer": assistant_msg.get("content", ""),
                    "tool_trace": tool_trace,
                    "exported_layers": exported_layers,
                }

            for call in requested_calls:
                fn_info = call.get("function", {})
                tool_name = fn_info.get("name", "")
                raw_args = fn_info.get("arguments", {})
                if isinstance(raw_args, str):
                    try:
                        args = json.loads(raw_args)
                    except json.JSONDecodeError:
                        args = {}
                else:
                    args = dict(raw_args)

                result = _execute_tool(tool_name, args, tool_trace, exported_layers)
                messages.append({"role": "tool", "content": json.dumps(result)})

    return _max_steps_response(tool_trace, exported_layers)


async def _run_gemini_chat(
    req: ChatRequest, model: str, api_key: str
) -> dict[str, Any]:
    """Run tool-calling chat loop against Google Gemini REST API."""
    gemini_tools = [
        {
            "functionDeclarations": [
                {
                    "name": t["function"]["name"],
                    "description": t["function"]["description"],
                    "parameters": t["function"]["parameters"],
                }
                for t in OLLAMA_TOOLS
            ]
        }
    ]

    contents: list[dict[str, Any]] = []
    for item in req.history[-10:]:
        role = "model" if item.role == "assistant" else "user"
        contents.append({"role": role, "parts": [{"text": item.content}]})
    contents.append({"role": "user", "parts": [{"text": req.message}]})

    tool_trace: list[dict[str, Any]] = []
    exported_layers: list[str] = []
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"

    async with httpx.AsyncClient(timeout=httpx.Timeout(120.0, connect=10.0)) as client:
        for _ in range(MAX_TOOL_STEPS):
            try:
                resp = await client.post(
                    url,
                    headers={"x-goog-api-key": api_key},
                    json={
                        "systemInstruction": {"parts": [{"text": SYSTEM_PROMPT}]},
                        "contents": contents,
                        "tools": gemini_tools,
                        "generationConfig": {"temperature": 0.1},
                    },
                )
                resp.raise_for_status()
            except httpx.HTTPStatusError as exc:
                raise HTTPException(
                    status_code=exc.response.status_code,
                    detail=f"Gemini API error: {exc.response.text}",
                ) from exc
            except httpx.HTTPError as exc:
                raise HTTPException(status_code=503, detail=f"Gemini request failed: {exc}") from exc

            data = resp.json()
            candidate = (data.get("candidates") or [{}])[0]
            content = candidate.get("content", {})
            parts = content.get("parts") or []
            contents.append({"role": "model", "parts": parts})

            fn_calls = [p["functionCall"] for p in parts if "functionCall" in p]
            if not fn_calls:
                text_parts = [p.get("text", "") for p in parts if "text" in p]
                return {
                    "answer": "\n".join(text_parts).strip(),
                    "tool_trace": tool_trace,
                    "exported_layers": exported_layers,
                }

            response_parts: list[dict[str, Any]] = []
            for fc in fn_calls:
                tool_name = fc.get("name", "")
                args = dict(fc.get("args") or {})
                result = _execute_tool(tool_name, args, tool_trace, exported_layers)
                response_parts.append(
                    {
                        "functionResponse": {
                            "name": tool_name,
                            "response": result,
                        }
                    }
                )
            contents.append({"role": "user", "parts": response_parts})

    return _max_steps_response(tool_trace, exported_layers)


async def _run_claude_chat(
    req: ChatRequest, model: str, api_key: str
) -> dict[str, Any]:
    """Run tool-calling chat loop against Anthropic Claude Messages API."""
    claude_tools = [
        {
            "name": t["function"]["name"],
            "description": t["function"]["description"],
            "input_schema": t["function"]["parameters"],
        }
        for t in OLLAMA_TOOLS
    ]

    messages: list[dict[str, Any]] = []
    for item in req.history[-10:]:
        messages.append({"role": item.role, "content": item.content})
    messages.append({"role": "user", "content": req.message})

    tool_trace: list[dict[str, Any]] = []
    exported_layers: list[str] = []

    async with httpx.AsyncClient(timeout=httpx.Timeout(120.0, connect=10.0)) as client:
        for _ in range(MAX_TOOL_STEPS):
            try:
                resp = await client.post(
                    "https://api.anthropic.com/v1/messages",
                    headers={
                        "x-api-key": api_key,
                        "anthropic-version": "2023-06-01",
                        "content-type": "application/json",
                    },
                    json={
                        "model": model,
                        "max_tokens": 2048,
                        "system": SYSTEM_PROMPT,
                        "messages": messages,
                        "tools": claude_tools,
                        "temperature": 0.1,
                    },
                )
                resp.raise_for_status()
            except httpx.HTTPStatusError as exc:
                raise HTTPException(
                    status_code=exc.response.status_code,
                    detail=f"Claude API error: {exc.response.text}",
                ) from exc
            except httpx.HTTPError as exc:
                raise HTTPException(status_code=503, detail=f"Claude request failed: {exc}") from exc

            data = resp.json()
            content_blocks = data.get("content") or []
            messages.append({"role": "assistant", "content": content_blocks})

            tool_uses = [b for b in content_blocks if b.get("type") == "tool_use"]
            if not tool_uses:
                text_parts = [b.get("text", "") for b in content_blocks if b.get("type") == "text"]
                return {
                    "answer": "\n".join(text_parts).strip(),
                    "tool_trace": tool_trace,
                    "exported_layers": exported_layers,
                }

            tool_results: list[dict[str, Any]] = []
            for tu in tool_uses:
                tool_name = tu.get("name", "")
                args = dict(tu.get("input") or {})
                result = _execute_tool(tool_name, args, tool_trace, exported_layers)
                tool_results.append(
                    {
                        "type": "tool_result",
                        "tool_use_id": tu["id"],
                        "content": json.dumps(result),
                    }
                )
            messages.append({"role": "user", "content": tool_results})

    return _max_steps_response(tool_trace, exported_layers)


@app.post("/api/chat")
async def api_chat(req: ChatRequest) -> dict[str, Any]:
    """Run a tool-calling chat loop with Ollama, Gemini, or Claude using shared tools."""
    if req.provider == "ollama":
        return await _run_ollama_chat(req, req.model or get_ollama_model())

    if req.provider == "gemini":
        api_key = (req.api_key or os.environ.get("GEMINI_API_KEY", "")).strip()
        if not api_key:
            raise HTTPException(
                status_code=400,
                detail="Gemini API key required. Enter it in the UI or set GEMINI_API_KEY.",
            )
        return await _run_gemini_chat(req, req.model or "gemini-3.5-flash-lite", api_key)

    if req.provider == "claude":
        api_key = (req.api_key or os.environ.get("ANTHROPIC_API_KEY", "")).strip()
        if not api_key:
            raise HTTPException(
                status_code=400,
                detail="Anthropic API key required. Enter it in the UI or set ANTHROPIC_API_KEY.",
            )
        return await _run_claude_chat(req, req.model or "claude-sonnet-4-20250514", api_key)

    raise HTTPException(status_code=400, detail=f"Unsupported provider: {req.provider}")


def main() -> None:
    """Launch the local web UI and open the default browser."""
    parser = argparse.ArgumentParser(description="Launch the MCP Spatial Assistant Web UI.")
    parser.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8000, help="Bind port (default: 8000)")
    parser.add_argument("--no-browser", action="store_true", help="Do not open a browser automatically.")
    args = parser.parse_args()

    url = f"http://{args.host}:{args.port}"
    if not args.no_browser:
        threading.Timer(1.0, lambda: webbrowser.open(url)).start()

    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
