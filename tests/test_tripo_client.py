from __future__ import annotations

import httpx

from golem.tripo_client import TripoClient


def test_balance_uses_v3_contract() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/v3/account/balance"
        assert request.headers["Authorization"] == "Bearer test-key"
        return httpx.Response(200, json={"code": 0, "data": {"balance": 25000, "frozen": 0}})

    with TripoClient(api_key="test-key", transport=httpx.MockTransport(handler)) as client:
        assert client.balance() == {"balance": 25000, "frozen": 0}


def test_task_query_contract() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "code": 0,
                "data": {
                    "task_id": "task_1",
                    "status": "success",
                    "output": {"model_url": "https://example.test/model.glb"},
                },
            },
        )

    with TripoClient(api_key="test-key", transport=httpx.MockTransport(handler)) as client:
        result = client.get_task("task_1")
    assert result.status == "success"
    assert result.output["model_url"].endswith("model.glb")
