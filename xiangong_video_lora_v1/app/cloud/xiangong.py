from __future__ import annotations

import time
from typing import Any, Callable

import httpx


class XiangongAPIError(RuntimeError):
    pass


class XiangongClient:
    """Small client for Xiangongyun's official Open API."""

    def __init__(self, token: str, base_url: str = "https://api.xiangongyun.com",
                 timeout: float = 30, transport: httpx.BaseTransport | None = None) -> None:
        if not token.strip():
            raise ValueError("缺少仙宫云 API Token")
        self.client = httpx.Client(
            base_url=base_url.rstrip('/'), timeout=timeout, transport=transport,
            headers={"Authorization": f"Bearer {token.strip()}", "Accept": "application/json"},
        )

    def close(self) -> None:
        self.client.close()

    def __enter__(self) -> "XiangongClient":
        return self

    def __exit__(self, *_args) -> None:
        self.close()

    @staticmethod
    def _unwrap(payload: Any) -> Any:
        if not isinstance(payload, dict):
            raise XiangongAPIError("仙宫云 API 返回了非 JSON 对象")
        if payload.get('success') is False or (payload.get('code') not in (None, 0, 200)):
            raise XiangongAPIError(payload.get('msg') or f"仙宫云 API 错误: {payload.get('code')}")
        return payload.get('data', payload)

    def _request(self, method: str, path: str, **kwargs) -> Any:
        # Status polling can briefly hit a dropped TLS connection while an
        # instance is booting. Retry idempotent reads; never replay mutations.
        attempts = 3 if method.upper() == 'GET' else 1
        for attempt in range(attempts):
            try:
                response = self.client.request(method, path, **kwargs)
                response.raise_for_status()
                return self._unwrap(response.json())
            except httpx.HTTPStatusError as exc:
                detail = exc.response.text[:500]
                raise XiangongAPIError(f"仙宫云 API HTTP {exc.response.status_code}: {detail}") from exc
            except (httpx.HTTPError, ValueError) as exc:
                if attempt + 1 < attempts:
                    time.sleep(1.0 * (attempt + 1))
                    continue
                raise XiangongAPIError(f"无法访问仙宫云 API: {exc}") from exc

    def whoami(self) -> dict[str, Any]:
        return self._request('GET', '/open/whoami')

    def balance(self) -> dict[str, Any]:
        return self._request('GET', '/open/balance')

    def list_instances(self) -> list[dict[str, Any]]:
        payload = self._request('GET', '/open/instances')
        return payload.get('list', []) if isinstance(payload, dict) else []

    def get_instance(self, instance_id: str) -> dict[str, Any]:
        return self._request('GET', f'/open/instance/{instance_id}')

    def boot(self, instance_id: str) -> None:
        self._request('POST', '/open/instance/boot', json={'id': instance_id})

    def shutdown_release_gpu(self, instance_id: str) -> None:
        self._request('POST', '/open/instance/shutdown_release_gpu', json={'id': instance_id})

    def wait_for_status(self, instance_id: str, accepted: set[str], timeout: float,
                        interval: float = 5, progress: Callable[[dict[str, Any]], None] | None = None) -> dict[str, Any]:
        deadline = time.monotonic() + timeout
        last: dict[str, Any] = {}
        while time.monotonic() < deadline:
            try:
                last = self.get_instance(instance_id)
            except XiangongAPIError as exc:
                # A booting instance can outlive a short API/TLS hiccup.
                # Keep polling until the configured deadline instead of
                # abandoning a successfully accepted boot request.
                if not str(exc).startswith('无法访问仙宫云 API:'):
                    raise
                time.sleep(interval)
                continue
            if progress:
                progress(last)
            if last.get('status') in accepted:
                return last
            if last.get('status') in {'destroyed', 'freeze'}:
                raise XiangongAPIError(f"实例不可用: {last.get('status')}")
            time.sleep(interval)
        raise TimeoutError(f"等待仙宫云实例超时，最后状态: {last.get('status', 'unknown')}")
