"""Fetch a web page and extract its main text, under a byte cap and a time cap."""

from __future__ import annotations

import asyncio
import ipaddress
import logging
import socket
from typing import Any

import httpx
import trafilatura

from assay.tools import SourceDoc, Tool

log = logging.getLogger(__name__)

USER_AGENT = "assay-research/0.1 (+https://github.com/zaidwhy)"
MAX_REDIRECTS = 5


class FetchRefused(ValueError):
    """The URL is not something this service will fetch."""


def _is_public(address: str) -> bool:
    ip = ipaddress.ip_address(address)
    # ::ffff:127.0.0.1 is the IPv4 loopback written as IPv6; judge the address inside.
    return (getattr(ip, "ipv4_mapped", None) or ip).is_global


async def _public_addresses(url: httpx.URL) -> list[str]:
    """Every address the URL's host resolves to, or FetchRefused when any of them is not public."""
    if url.scheme not in ("http", "https"):
        raise FetchRefused(f"url scheme must be http or https, got {url.scheme!r}")
    if not url.host:
        raise FetchRefused("url has no host")
    # Page text can steer the model toward internal addresses; refuse anything that is not public.
    infos = await asyncio.get_running_loop().getaddrinfo(url.host, None, type=socket.SOCK_STREAM)
    addresses = list(dict.fromkeys(str(info[4][0]) for info in infos))
    for address in addresses:
        if not _is_public(address):
            raise FetchRefused(f"host {url.host} resolves to non-public address {address}")
    return addresses


class _PublicOnlyTransport(httpx.AsyncBaseTransport):
    """Checks the host of every request, redirects included, and connects to the address it checked.

    The client sends each redirect hop through its transport, so no hop skips the check. Connecting
    to the checked address, not the name, means a second lookup cannot give a different answer. The
    Host header and the TLS certificate check still use the name.
    """

    def __init__(self) -> None:
        # No connection reuse: the pool is keyed by address, so two names on one server would share a
        # connection, and the second name's certificate would never be checked.
        self._inner = httpx.AsyncHTTPTransport(limits=httpx.Limits(max_keepalive_connections=0))

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        addresses = await _public_addresses(request.url)
        for position, address in enumerate(addresses, start=1):
            pinned = httpx.Request(
                request.method, request.url.copy_with(host=address), headers=request.headers,
                stream=request.stream, extensions={**request.extensions, "sni_hostname": request.url.host},
            )
            try:
                return await self._inner.handle_async_request(pinned)
            except (httpx.ConnectError, httpx.ConnectTimeout):
                if position == len(addresses):
                    raise
        raise FetchRefused(f"host {request.url.host} has no address")

    async def aclose(self) -> None:
        await self._inner.aclose()


async def fetch_page(url: str, *, max_bytes: int, timeout_s: float) -> SourceDoc:
    # A given transport also turns off proxies from the environment, which would do their own lookup.
    async with httpx.AsyncClient(
        transport=_PublicOnlyTransport(), timeout=timeout_s, follow_redirects=True, max_redirects=MAX_REDIRECTS,
        headers={"User-Agent": USER_AGENT},
    ) as client:
        async with client.stream("GET", url) as response:
            response.raise_for_status()
            body = bytearray()
            async for piece in response.aiter_bytes():
                body.extend(piece)
                if len(body) > max_bytes:
                    log.info("fetch of %s stopped at the %d byte cap", url, max_bytes)
                    del body[max_bytes:]
                    break
            content_type = response.headers.get("content-type", "")
            final_url = str(response.url)
    html = bytes(body).decode("utf-8", errors="replace")
    if "html" in content_type or html.lstrip()[:1] == "<":
        # Extraction is CPU-bound and can take a second on a large page; keep it off the event loop.
        text, title = await asyncio.to_thread(_extract, html)
        title = title or final_url
    else:
        text, title = html, final_url
    return SourceDoc(url=final_url, title=title, text=text[:max_bytes], origin="web")


def _extract(html: str) -> tuple[str, str]:
    text = trafilatura.extract(html, include_comments=False, include_tables=True) or ""
    metadata = trafilatura.extract_metadata(html)
    return text, (metadata.title if metadata and metadata.title else "")


def make_fetch_tool(*, max_bytes: int, timeout_s: float) -> Tool:
    async def run(args: dict[str, Any]) -> list[SourceDoc]:
        url = str(args.get("url", "")).strip()
        if not url or len(url) > 2048:
            raise ValueError("fetch.url must be 1-2048 characters")
        page = await fetch_page(url, max_bytes=max_bytes, timeout_s=timeout_s)
        return [page] if page.text.strip() else []

    return Tool(
        name="fetch",
        description="Fetch one web page by URL and return its main text.",
        parameters={
            "type": "object",
            "properties": {"url": {"type": "string", "description": "http or https URL"}},
            "required": ["url"],
        },
        run=run,
    )
