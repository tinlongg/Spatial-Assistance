"""MCP Spatial Assistant server providing deterministic geospatial tools over stdio."""

from __future__ import annotations

from mcp.server.mcpserver import MCPServer
from mcp.types import ToolAnnotations

from spatial_mcp.tools import (
    attribute_filter,
    buffer_and_count,
    export_subset,
    list_layers,
    spatial_filter,
    summarize_layer,
)

READ_ONLY_ANNOTATIONS = ToolAnnotations(read_only_hint=True, destructive_hint=False, idempotent_hint=True)
WRITE_ANNOTATIONS = ToolAnnotations(read_only_hint=False, destructive_hint=False, idempotent_hint=True)

mcp = MCPServer(
    name="spatial-mcp",
    instructions=(
        "Deterministic geospatial tools backed by GeoPandas, Shapely, and PyProj. "
        "Always inspect available layers with list_layers before querying or buffering."
    ),
)

mcp.tool(annotations=READ_ONLY_ANNOTATIONS)(list_layers)
mcp.tool(annotations=READ_ONLY_ANNOTATIONS)(summarize_layer)
mcp.tool(annotations=READ_ONLY_ANNOTATIONS)(attribute_filter)
mcp.tool(annotations=READ_ONLY_ANNOTATIONS)(spatial_filter)
mcp.tool(annotations=READ_ONLY_ANNOTATIONS)(buffer_and_count)
mcp.tool(annotations=WRITE_ANNOTATIONS)(export_subset)


def main() -> None:
    """Run the Spatial MCP server over stdio transport."""
    mcp.run(transport="stdio")


if __name__ == "__main__":
    main()
