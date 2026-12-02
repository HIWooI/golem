from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Self

import httpx

BASE_URL = "https://openapi.tripo3d.ai/v3"
TERMINAL_STATUSES = {"success", "failed", "cancelled", "banned"}


class TripoError(RuntimeError):
    pass


@dataclass(frozen=True)
class TaskResult:
    task_id: str
    status: str
    payload: dict[str, Any]

    @property
    def output(self) -> dict[str, Any]:
        return dict(self.payload.get("output") or {})


class TripoClient:
    """Small v3 client with explicit task polling and no credential logging."""

    def __init__(
        self,
        api_key: str | None = None,
        *,
        base_url: str = BASE_URL,
        timeout_s: float = 60.0,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        self.api_key = api_key or os.environ.get("TRIPO_API_KEY")
        if not self.api_key:
            raise TripoError("TRIPO_API_KEY is not set")
        self.client = httpx.Client(
            base_url=base_url,
            headers={"Authorization": f"Bearer {self.api_key}"},
            timeout=timeout_s,
            follow_redirects=True,
            transport=transport,
        )

    def close(self) -> None:
        self.client.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    @staticmethod
    def _data(response: httpx.Response) -> Any:
        response.raise_for_status()
        payload = response.json()
        if payload.get("code") != 0:
            message = payload.get("message") or payload.get("error") or "unknown Tripo error"
            raise TripoError(f"Tripo API rejected the request: {message}")
        return payload.get("data")

    def balance(self) -> dict[str, Any]:
        return dict(self._data(self.client.get("/account/balance")))

    def upload(self, path: Path) -> str:
        path = path.expanduser().resolve()
        if not path.is_file():
            raise FileNotFoundError(path)
        with path.open("rb") as handle:
            data = self._data(self.client.post("/files", files={"file": (path.name, handle)}))
        return str(data["file_token"])

    def create_task(self, endpoint: str, body: dict[str, Any]) -> str:
        data = self._data(self.client.post(endpoint, json=body))
        return str(data["task_id"])

    def get_task(self, task_id: str) -> TaskResult:
        data = dict(self._data(self.client.get(f"/tasks/{task_id}")))
        return TaskResult(task_id=task_id, status=str(data.get("status")), payload=data)

    def wait_task(
        self,
        task_id: str,
        *,
        timeout_s: float = 600.0,
        poll_interval_s: float = 2.0,
    ) -> TaskResult:
        deadline = time.monotonic() + timeout_s
        while True:
            task = self.get_task(task_id)
            if task.status in TERMINAL_STATUSES:
                if task.status != "success":
                    detail = task.payload.get("error") or task.payload.get("message") or "no detail"
                    raise TripoError(f"task {task_id} ended as {task.status}: {detail}")
                return task
            if time.monotonic() >= deadline:
                raise TimeoutError(f"task {task_id} exceeded {timeout_s:.0f}s")
            time.sleep(poll_interval_s)

    def download(self, url: str, destination: Path) -> Path:
        destination = destination.resolve()
        destination.parent.mkdir(parents=True, exist_ok=True)
        with httpx.stream("GET", url, timeout=120.0, follow_redirects=True) as response:
            response.raise_for_status()
            with destination.open("wb") as handle:
                for chunk in response.iter_bytes():
                    handle.write(chunk)
        return destination


def read_manifest(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {"schema_version": 1, "provider": "tripo", "operations": {}}
    return json.loads(path.read_text(encoding="utf-8"))


def write_manifest(path: Path, manifest: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def run_generation_pipeline(
    *,
    image: Path,
    character_id: str,
    artifact_root: Path,
    segment: bool,
    decimate: bool,
    face_limit: int,
    generation_model: str = "v3.1-20260211",
) -> Path:
    """Run or resume image-to-model and optional processing tasks."""

    root = artifact_root / "characters" / character_id / "generation"
    manifest_path = root / "manifest.json"
    manifest = read_manifest(manifest_path)
    manifest.update(
        {
            "character_id": character_id,
            "source_image": str(image.resolve()),
            "generation_model": generation_model,
        }
    )
    operations = manifest.setdefault("operations", {})

    with TripoClient() as client:
        manifest["balance_before"] = client.balance()

        if "upload" not in operations:
            operations["upload"] = {"file_token": client.upload(image)}
            write_manifest(manifest_path, manifest)
        input_token = operations["upload"]["file_token"]

        if operations.get("generation", {}).get("status") != "success":
            task_id = operations.get("generation", {}).get("task_id")
            if not task_id:
                task_id = client.create_task(
                    "/generation/image-to-model",
                    {
                        "input": input_token,
                        "model": generation_model,
                        "texture": True,
                        "pbr": True,
                        "texture_quality": "detailed",
                        "enable_image_autofix": True,
                        "orientation": "align_image",
                    },
                )
                operations["generation"] = {"task_id": task_id, "status": "submitted"}
                write_manifest(manifest_path, manifest)
            result = client.wait_task(task_id)
            operations["generation"] = result.payload
            write_manifest(manifest_path, manifest)
        generation = operations["generation"]
        model_url = generation["output"]["model_url"]
        client.download(model_url, root / "model.glb")

        previous_task = generation["task_id"]
        if segment:
            if operations.get("segmentation", {}).get("status") != "success":
                task_id = operations.get("segmentation", {}).get("task_id")
                if not task_id:
                    task_id = client.create_task(
                        "/mesh/segment",
                        {
                            "input": previous_task,
                            "model": "v2.0-20260430",
                            "segmentation_granularity": "balanced",
                            "split_by_connectivity": True,
                        },
                    )
                    operations["segmentation"] = {
                        "task_id": task_id,
                        "status": "submitted",
                    }
                    write_manifest(manifest_path, manifest)
                result = client.wait_task(task_id)
                operations["segmentation"] = result.payload
                write_manifest(manifest_path, manifest)
                segmented_url = result.output.get("model_url")
                if segmented_url:
                    client.download(segmented_url, root / "segmented.glb")
            previous_task = operations["segmentation"]["task_id"]

        if decimate and operations.get("decimation", {}).get("status") != "success":
            task_id = operations.get("decimation", {}).get("task_id")
            if not task_id:
                task_id = client.create_task(
                    "/mesh/decimate",
                    {
                        "input": previous_task,
                        "model": "v2.0",
                        "face_limit": face_limit,
                        "quad": False,
                        "bake": True,
                    },
                )
                operations["decimation"] = {"task_id": task_id, "status": "submitted"}
                write_manifest(manifest_path, manifest)
            result = client.wait_task(task_id)
            operations["decimation"] = result.payload
            write_manifest(manifest_path, manifest)
            decimated_url = result.output.get("model_url")
            if decimated_url:
                client.download(decimated_url, root / "decimated.glb")

        manifest["balance_after"] = client.balance()
        write_manifest(manifest_path, manifest)
    return manifest_path
