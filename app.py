"""
MCP OCR Server — DeepSeek-OCR-v2 via Modal GPU, exposed via stdio MCP interface.
No external API calls — model runs entirely on Modal GPU.
"""

import os
import base64
import json
import sys
import logging
import asyncio
from typing import Any

from mcp.server import Server
from mcp.server.stdio import stdio_server
from mcp.types import Tool, TextContent

import modal

from modal_worker import ocr_pdf

# Logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
    stream=sys.stderr,
)
logger = logging.getLogger("modal-ocr-mcp")

# Server instance
server = Server("modal-ocr")


@server.list_tools()
async def list_tools() -> list[Tool]:
    """Declare available MCP tools."""
    return [
        Tool(
            name="pdf_to_text",
            description="Convert a PDF document to plain text using DeepSeek-OCR-v2 running on Modal GPU. "
            "Accepts a base64-encoded PDF and returns extracted text.",
            inputSchema={
                "type": "object",
                "properties": {
                    "pdf_data": {
                        "type": "string",
                        "description": "PDF file as base64-encoded string",
                    },
                    "language": {
                        "type": "string",
                        "description": "Language code (e.g., 'en', 'fi', 'sv') or 'auto' for detection",
                        "default": "auto",
                    },
                },
                "required": ["pdf_data"],
            },
        ),
        Tool(
            name="health",
            description="Health check for the Modal OCR MCP service.",
            inputSchema={"type": "object", "properties": {}},
        ),
    ]


@server.call_tool()
async def call_tool(name: str, arguments: dict[str, Any]) -> list[TextContent]:
    """Handle incoming tool calls."""
    if name == "health":
        return [TextContent(type="text", text=json.dumps({"status": "ok", "service": "modal-ocr-mcp"}))]

    if name == "pdf_to_text":
        return await handle_pdf_to_text(arguments)

    raise ValueError(f"Unknown tool: {name}")


async def handle_pdf_to_text(args: dict) -> list[TextContent]:
    """Process a PDF to text request."""
    pdf_b64 = args.get("pdf_data", "")
    language = args.get("language", "auto")

    # Validate base64
    try:
        pdf_bytes = base64.b64decode(pdf_b64)
    except Exception as e:
        logger.error(f"Base64 decode error: {e}")
        return [TextContent(type="text", text=json.dumps({"error": f"Invalid base64 encoding: {e}"}))]

    if not pdf_bytes:
        return [TextContent(type="text", text=json.dumps({"error": "Empty PDF data"}))]

    # Check for PDF magic bytes
    if pdf_bytes[:4] != b"%PDF":
        return [TextContent(type="text", text=json.dumps({"error": "Data is not a valid PDF (missing %PDF header)"}))]

    try:
        # Call Modal remote function (runs on Modal GPU)
        logger.info(f"Calling Modal OCR for PDF ({len(pdf_bytes)} bytes), language={language}")

        result = ocr_pdf.remote(pdf_bytes, language=language)

        logger.info(f"OCR complete: {result['pages']} pages")
        return [TextContent(type="text", text=json.dumps(result))]

    except modal.exception.AuthError as e:
        logger.error(f"Modal auth error: {e}")
        return [TextContent(type="text", text=json.dumps({"error": f"Modal authentication failed: {e}"}))]
    except Exception as e:
        logger.error(f"OCR error: {e}")
        return [TextContent(type="text", text=json.dumps({"error": f"OCR processing failed: {e}"}))]


async def main():
    """Start the MCP stdio server."""
    logger.info("Starting Modal OCR MCP server...")

    # Validate required Modal env vars at startup
    missing = []
    if not os.environ.get("MODAL_TOKEN_ID"):
        missing.append("MODAL_TOKEN_ID")
    if not os.environ.get("MODAL_TOKEN_SECRET"):
        missing.append("MODAL_TOKEN_SECRET")

    if missing:
        logger.warning(f"Missing Modal env vars at startup: {missing} (will fail on first call if not set)")

    async with stdio_server() as (read_stream, write_stream):
        await server.run(
            read_stream,
            write_stream,
            server.create_initialization_options(),
        )


if __name__ == "__main__":
    import asyncio
    asyncio.run(main())
