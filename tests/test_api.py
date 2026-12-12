"""End-to-end tests for FastAPI REST endpoints via ASGI transport."""

import asyncio

import cv2
import httpx
import numpy as np

from src.api import create_app


async def _run_api_flow(tmp_path):
    app = create_app(
        db_path=tmp_path / "api_test.db",
        checkpoint_path=tmp_path / "missing.pt",
    )
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
        health = await client.get("/health")
        assert health.status_code == 200
        assert health.json()["status"] == "ok"

        create_resp = await client.post(
            "/documents/extract-text",
            json={
                "raw_text": (
                    "MedPlus Pharmacy\n"
                    "Rx No: RX-777 Date: 2026-12-11\n"
                    "Vitamin C x2 Rs 120.00\n"
                    "GST: Rs 6.00\n"
                    "Grand Total: Rs 126.00"
                ),
                "save": True,
            },
        )
        assert create_resp.status_code == 201
        created = create_resp.json()
        doc_id = created["id"]
        assert created["vendor"] == "MedPlus Pharmacy"
        assert created["total"] == 126.0
        assert len(created["line_items"]) == 1

        # Also test multipart image upload endpoint
        img = np.full((120, 240, 3), 255, dtype=np.uint8)
        ok, encoded = cv2.imencode(".png", img)
        assert ok
        img_resp = await client.post(
            "/documents/extract",
            files={"file": ("receipt.png", encoded.tobytes(), "image/png")},
            data={
                "fallback_text": "FreshMart\nMilk x1 Rs 60.00\nTotal: Rs 60.00",
                "save": "true",
            },
        )
        assert img_resp.status_code == 201
        assert img_resp.json()["vendor"] == "FreshMart"

        list_resp = await client.get("/documents", params={"vendor": "MedPlus"})
        assert list_resp.status_code == 200
        assert len(list_resp.json()) == 1

        summary_resp = await client.get("/analytics/summary")
        assert summary_resp.status_code == 200
        assert summary_resp.json()["document_count"] == 2
        assert summary_resp.json()["total_amount"] == 186.0

        del_resp = await client.delete(f"/documents/{doc_id}")
        assert del_resp.status_code == 200
        missing_resp = await client.get(f"/documents/{doc_id}")
        assert missing_resp.status_code == 404


def test_fastapi_extract_list_analytics_and_delete(tmp_path):
    asyncio.run(_run_api_flow(tmp_path))
