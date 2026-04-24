#!/usr/bin/env python3
"""
Integration test for Modal OCR MCP service.
Sends real MCP JSON-RPC requests via subprocess and validates responses.
"""

import subprocess
import json
import sys
import base64
import time

# Minimal valid PDF (1 page, empty content)
MINIMAL_PDF = b"""%PDF-1.4
1 0 obj<</Type/Catalog/Pages 2 0 R>>endobj
2 0 obj<</Type/Pages/Kids[3 0 R]/Count 1>>endobj
3 0 obj<</Type/Page/Parent 2 0 R/MediaBox[0 0 612 792]/Resources<<>>>>endobj
xref
0 4
0000000000 65536 f
0000000009 00000 n
0000000058 00000 n
0000000115 00000 n
trailer<</Size 4/Root 1 0 R>>
startxref
196
%%EOF"""


def make_mcp_request(method, req_id, params=None):
    req = {"jsonrpc": "2.0", "id": req_id, "method": method}
    if params:
        req["params"] = params
    return req


def send_mcp_requests_and_get(requests, timeout=60):
    """
    Send MCP requests to the container. Returns (stdout_lines, stderr).
    Uses shell=True + echo to properly pipe JSON lines to docker stdin.
    """
    input_data = "\n".join(json.dumps(r) for r in requests) + "\n"

    docker_cmd = (
        "docker run --rm -i "
        "-e MODAL_TOKEN_ID=test-token-id "
        "-e MODAL_TOKEN_SECRET=test-token-secret "
        "-e DEEPSEEK_API_KEY=test-key "
        "modal-ocr-mcp"
    )

    shell_cmd = f"echo {repr(input_data)} | {docker_cmd}"

    result = subprocess.run(
        shell_cmd,
        shell=True,
        input=input_data.encode(),
        timeout=timeout,
        capture_output=True,
    )

    stdout_decoded = result.stdout.decode().strip()
    stderr_decoded = result.stderr.decode().strip()

    lines = [l for l in stdout_decoded.split("\n") if l]
    return lines, stderr_decoded


def test_health():
    """Test that the MCP server responds to initialize + health."""
    print("\n=== test_health ===")

    lines, stderr = send_mcp_requests_and_get([
        make_mcp_request("initialize", 1, {
            "protocolVersion": "2024-11-05",
            "capabilities": {},
            "clientInfo": {"name": "test", "version": "1.0"},
        }),
        make_mcp_request("tools/call", 2, {
            "name": "health",
            "arguments": {},
        }),
    ])

    print(f"Received {len(lines)} lines (stderr: {stderr[:100]})")

    assert len(lines) >= 2, f"Expected at least 2 responses, got {len(lines)}: {lines}"

    # Response 1: initialize result
    init_resp = json.loads(lines[0])
    assert init_resp["id"] == 1
    assert "result" in init_resp
    assert init_resp["result"]["serverInfo"]["name"] == "modal-ocr"

    # Response 2: health result
    health_resp = json.loads(lines[1])
    assert health_resp["id"] == 2
    assert "result" in health_resp
    content = json.loads(health_resp["result"]["content"][0]["text"])
    assert content["status"] == "ok"
    assert content["service"] == "modal-ocr-mcp"

    print("✓ Health test passed")


def test_invalid_base64():
    """Test that invalid base64 returns an appropriate error."""
    print("\n=== test_invalid_base64 ===")

    lines, stderr = send_mcp_requests_and_get([
        make_mcp_request("initialize", 1, {
            "protocolVersion": "2024-11-05",
            "capabilities": {},
            "clientInfo": {"name": "test", "version": "1.0"},
        }),
        make_mcp_request("tools/call", 2, {
            "name": "pdf_to_text",
            "arguments": {
                "pdf_data": "not-valid-base64!!!",
                "language": "auto",
            },
        }),
    ])

    print(f"Received {len(lines)} lines")

    pdf_resp = json.loads(lines[-1])
    assert pdf_resp["id"] == 2
    content = json.loads(pdf_resp["result"]["content"][0]["text"])
    assert "error" in content
    assert "base64" in content["error"].lower() or "invalid" in content["error"].lower(), \
        f"Expected base64 error, got: {content}"

    print("✓ Invalid base64 test passed")


def test_invalid_pdf():
    """Test that non-PDF data returns an appropriate error."""
    print("\n=== test_invalid_pdf ===")

    pdf_b64 = base64.b64encode(b"NOT A PDF").decode()

    lines, stderr = send_mcp_requests_and_get([
        make_mcp_request("initialize", 1, {
            "protocolVersion": "2024-11-05",
            "capabilities": {},
            "clientInfo": {"name": "test", "version": "1.0"},
        }),
        make_mcp_request("tools/call", 2, {
            "name": "pdf_to_text",
            "arguments": {
                "pdf_data": pdf_b64,
                "language": "auto",
            },
        }),
    ])

    print(f"Received {len(lines)} lines")

    pdf_resp = json.loads(lines[-1])
    assert pdf_resp["id"] == 2
    content = json.loads(pdf_resp["result"]["content"][0]["text"])
    assert "error" in content
    assert "valid PDF" in content["error"] or "not a valid PDF" in content["error"].lower(), \
        f"Expected PDF validation error, got: {content}"

    print("✓ Invalid PDF test passed")


if __name__ == "__main__":
    # Verify the container is built
    result = subprocess.run(
        ["docker", "image", "inspect", "modal-ocr-mcp:latest"],
        capture_output=True,
    )
    if result.returncode != 0:
        print("Building container first...")
        build_result = subprocess.run(
            ["docker", "build", "-t", "modal-ocr-mcp:latest", "/tmp/modal-ocr-mcp"],
            capture_output=True,
            text=True,
            timeout=300,
        )
        if build_result.returncode != 0:
            print(f"BUILD FAILED:\n{build_result.stderr}")
            sys.exit(1)
        print("Build successful!\n")

    test_health()
    test_invalid_base64()
    test_invalid_pdf()

    print("\n✓ All tests passed!")
