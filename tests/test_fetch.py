"""The fetch tool checks every hop before requesting it. Name lookup and the connection are faked, except
in the last test, which talks to a server on this machine."""

from __future__ import annotations

import asyncio
import socket

import httpx
import pytest

from assay.tools import fetch

PUBLIC = "93.184.215.14"


class FakeNet:
    """Answers lookups from `names` and requests from `pages`, and records where each request went."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch, names: dict[str, list[str]], pages: dict[str, httpx.Response]):
        self.names, self.pages = names, pages
        self.lookups: list[str] = []
        self.requests: list[httpx.Request] = []
        self.unreachable: set[str] = set()
        net = self

        def getaddrinfo(host, port, *args, **kwargs):  # noqa: ANN001, ANN002, ANN003, ANN202
            net.lookups.append(host)
            answers = net.names.get(host, [host])
            return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", (a, port or 0)) for a in answers]

        async def send(self, request: httpx.Request) -> httpx.Response:  # noqa: ANN001
            net.requests.append(request)
            if request.url.host in net.unreachable:
                raise httpx.ConnectError("unreachable", request=request)
            return net.pages[request.headers["host"] + request.url.path]

        monkeypatch.setattr(socket, "getaddrinfo", getaddrinfo)
        monkeypatch.setattr(httpx.AsyncHTTPTransport, "handle_async_request", send)

    @property
    def hosts_asked(self) -> list[str]:
        return [r.headers["host"] for r in self.requests]


def redirect(to: str) -> httpx.Response:
    return httpx.Response(302, headers={"Location": to})


def page(text: str) -> httpx.Response:
    return httpx.Response(200, text=text, headers={"Content-Type": "text/plain"})


async def get(url: str):  # noqa: ANN201
    return await fetch.fetch_page(url, max_bytes=10_000, timeout_s=2.0)


@pytest.mark.parametrize("target", ["127.0.0.1", "10.0.0.5", "169.254.10.20", "[::1]", "[::ffff:127.0.0.1]"])
async def test_a_redirect_to_a_non_public_address_is_refused_before_it_is_requested(
        monkeypatch: pytest.MonkeyPatch, target: str) -> None:
    net = FakeNet(monkeypatch, {"site.example": [PUBLIC]}, {
        "site.example/": redirect(f"http://{target}/inside"), f"{target}/inside": page("internal")})
    with pytest.raises(fetch.FetchRefused, match="non-public"):
        await get("http://site.example/")
    assert net.hosts_asked == ["site.example"]


async def test_a_redirect_to_a_name_with_a_private_address_is_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    net = FakeNet(monkeypatch, {"site.example": [PUBLIC], "inside.example": [PUBLIC, "192.168.1.9"]}, {
        "site.example/": redirect("http://inside.example/"), "inside.example/": page("internal")})
    with pytest.raises(fetch.FetchRefused, match="non-public"):
        await get("http://site.example/")
    assert net.hosts_asked == ["site.example"]


async def test_a_normal_redirect_is_followed_and_reported_under_its_name(monkeypatch: pytest.MonkeyPatch) -> None:
    net = FakeNet(monkeypatch, {"site.example": [PUBLIC], "www.site.example": [PUBLIC]}, {
        "site.example/": redirect("https://www.site.example/a"), "www.site.example/a": page("hello")})
    doc = await get("http://site.example/")
    assert (doc.text, doc.url) == ("hello", "https://www.site.example/a")
    assert net.hosts_asked == ["site.example", "www.site.example"]


async def test_too_many_redirects_stop(monkeypatch: pytest.MonkeyPatch) -> None:
    pages = {f"site.example/{i}": redirect(f"/{i + 1}") for i in range(30)}
    net = FakeNet(monkeypatch, {"site.example": [PUBLIC]}, pages)
    with pytest.raises(httpx.TooManyRedirects):
        await get("http://site.example/0")
    assert len(net.requests) == 6  # the first request and five redirects


async def test_the_connection_goes_to_the_address_that_was_checked(monkeypatch: pytest.MonkeyPatch) -> None:
    net = FakeNet(monkeypatch, {"site.example": [PUBLIC]}, {"site.example/": page("hello")})
    await get("https://site.example/")
    [request] = net.requests
    assert request.url.host == PUBLIC
    assert request.headers["host"] == "site.example"
    assert request.extensions["sni_hostname"] == "site.example"
    assert net.lookups == ["site.example"]


async def test_the_next_checked_address_is_tried_when_one_is_unreachable(monkeypatch: pytest.MonkeyPatch) -> None:
    net = FakeNet(monkeypatch, {"site.example": ["8.8.8.8", PUBLIC]}, {"site.example/": page("hello")})
    net.unreachable = {"8.8.8.8"}
    assert (await get("http://site.example/")).text == "hello"
    assert [r.url.host for r in net.requests] == ["8.8.8.8", PUBLIC]


async def test_two_names_on_one_address_do_not_share_a_connection(monkeypatch: pytest.MonkeyPatch) -> None:
    opened = 0

    async def serve(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        nonlocal opened
        opened += 1
        try:
            while True:
                if (await reader.readuntil(b"\r\n\r\n")).startswith(b"GET /first "):
                    reply = f"HTTP/1.1 302 Found\r\nLocation: http://two.example:{port}/\r\nContent-Length: 0\r\n\r\n"
                else:
                    reply = "HTTP/1.1 200 OK\r\nContent-Type: text/plain\r\nContent-Length: 5\r\n\r\nhello"
                writer.write(reply.encode())
                await writer.drain()
        except (asyncio.IncompleteReadError, ConnectionError):
            writer.close()

    async def local(url: httpx.URL) -> list[str]:
        return ["127.0.0.1"]

    monkeypatch.setattr(fetch, "_public_addresses", local)
    server = await asyncio.start_server(serve, "127.0.0.1", 0)
    port = server.sockets[0].getsockname()[1]
    try:
        assert (await get(f"http://one.example:{port}/first")).text == "hello"
    finally:
        server.close()
    assert opened == 2
