"""Web tools with a fake network (httpx.MockTransport) and a fake DNS. No internet needed."""

from __future__ import annotations

import httpx
import pytest

from app.tools.web_tools import SafeFetcher, SearxClient, WebError, is_public_address

ARTICLE = """<html><head><title>Solar panels explained</title></head><body>
<nav>Home | About | Contact</nav>
<article><h1>Solar panels explained</h1>
<p>Solar panels turn sunlight into electricity using photovoltaic cells made of silicon.
A typical home system in India produces about four units of electricity per kilowatt each day.</p>
<p>Panels last twenty five years or more and need little maintenance apart from cleaning.</p>
</article><footer>Copyright 2026</footer></body></html>"""

DNS = {"example.com": ["93.184.215.14"], "good.org": ["151.101.1.1"],
       "evil.test": ["127.0.0.1"], "lan.test": ["192.168.1.1"], "meta.test": ["169.254.169.254"]}


def resolver(host):
    if host not in DNS:
        raise OSError("no such host")
    return DNS[host]


def fetcher(handler, **kw):
    return SafeFetcher(resolver=resolver, transport=httpx.MockTransport(handler), **kw)


def ok_handler(request):
    if request.url.path == "/robots.txt":
        return httpx.Response(200, text="User-agent: *\nDisallow: /private\n")
    return httpx.Response(200, html=ARTICLE)


def test_public_address_rules():
    assert is_public_address("93.184.215.14")
    for ip in ("127.0.0.1", "10.0.0.5", "192.168.1.1", "172.16.0.1", "169.254.169.254", "::1",
               "fe80::1", "0.0.0.0", "100.64.0.1", "::ffff:127.0.0.1"):
        assert not is_public_address(ip), ip


def test_fetch_extracts_main_text_without_menus():
    page = fetcher(ok_handler).fetch("https://example.com/solar")
    assert page.ok and "photovoltaic" in page.text
    assert "Home | About" not in page.text and page.title == "Solar panels explained"


@pytest.mark.parametrize("url, reason", [
    ("http://evil.test/", "private or local"),
    ("http://lan.test/admin", "private or local"),
    ("http://meta.test/latest", "private or local"),
    ("http://127.0.0.1:11434/api/tags", "standard web ports"),
    ("http://127.0.0.1/", "private or local"),
    ("file:///etc/passwd", "Only http and https"),
    ("https://user:pw@example.com/", "user name or password"),
    ("https://nowhere.invalid/", "Couldn't find"),
])
def test_unsafe_urls_are_refused(url, reason):
    page = fetcher(ok_handler).fetch(url)
    assert not page.ok and reason in page.error


def test_redirect_to_local_address_is_refused():
    def handler(request):
        if request.url.path == "/robots.txt":
            return httpx.Response(404)
        return httpx.Response(302, headers={"location": "http://evil.test/steal"})

    page = fetcher(handler).fetch("https://example.com/go")
    assert not page.ok and "private or local" in page.error


def test_robots_txt_is_respected():
    page = fetcher(ok_handler).fetch("https://example.com/private/page")
    assert not page.ok and "robots.txt" in page.error


def test_size_limit_and_content_type():
    def handler(request):
        if request.url.path == "/robots.txt":
            return httpx.Response(404)
        if request.url.path == "/file.zip":
            return httpx.Response(200, content=b"PK..", headers={"content-type": "application/zip"})
        return httpx.Response(200, html=ARTICLE + "<p>" + "x" * 50_000 + "</p>")

    f = fetcher(handler, max_bytes=5_000)
    assert "not a web page" in f.fetch("https://example.com/file.zip").error
    page = f.fetch("https://example.com/big")  # cut at 5 KB but still readable
    assert page.ok and "photovoltaic" in page.text


def test_searx_client_parses_and_dedupes():
    def handler(request):
        assert request.url.params["format"] == "json"
        return httpx.Response(200, json={"results": [
            {"title": "A", "url": "https://example.com/a", "content": "snippet a"},
            {"title": "A again", "url": "https://example.com/a"},
            {"title": "Bad", "url": "javascript:alert(1)"},
            {"title": "B", "url": "https://good.org/b", "publishedDate": "2026-11-01"},
        ]})

    results = SearxClient("http://127.0.0.1:8888", transport=httpx.MockTransport(handler)).search("q")
    assert [r.url for r in results] == ["https://example.com/a", "https://good.org/b"]
    assert results[1].published == "2026-11-01"


def test_searx_down_gives_start_instructions():
    def handler(request):
        raise httpx.ConnectError("refused")

    with pytest.raises(WebError, match="docker compose up"):
        SearxClient("http://127.0.0.1:8888", transport=httpx.MockTransport(handler)).search("q")


def test_page_date_comes_from_the_header():
    from app.tools.web_tools import extract_main_text
    body = "<p>" + "The board today announced the change, effective immediately. " * 6 + "</p>"
    dated = ('<html><head><title>News</title><meta property="article:published_time" '
             f'content="2026-11-23T08:00:00Z"></head><body><article>{body}</article></body></html>')
    title, text, published, updated = extract_main_text(dated, "https://example.com/n")
    assert (title, published, updated) == ("News", "2026-11-23", "") and "effective immediately" in text
    undated = f"<html><head><title>N</title></head><body><article>{body}</article></body></html>"
    assert extract_main_text(undated, "https://example.com/n")[2:] == ("", "")
    # a wiki: created in 2005, edited this week (Wikipedia reported only the 2005 date)
    wiki = ('<html><head><title>Jensen Huang</title><script type="application/ld+json">'
            '{"@type":"Article","datePublished":"2005-06-26T19:43:17Z","dateModified":"2026-12-10T08:12:44Z"}'
            f'</script></head><body><article>{body}</article><footer><li id="footer-info-lastmod"> This page '
            'was last edited on 10 December 2026, at 08:12 (UTC).</li></footer></body></html>')
    assert extract_main_text(wiki, "https://en.wikipedia.org/wiki/X")[2:] == ("2005-06-26", "2026-12-10")


def test_searx_client_remembers_engines_that_did_not_answer():
    # seen on the laptop: DuckDuckGo and Google CSE blocked, so "Nipha virus" found nothing
    def handler(request):
        return httpx.Response(200, json={"results": [], "unresponsive_engines": [
            ["duckduckgo", "CAPTCHA"], ["google cse", "Suspended: access denied"], ["qwant", ""]]})

    client = SearxClient("http://127.0.0.1:8888", transport=httpx.MockTransport(handler))
    assert client.search("Nipha virus") == []
    assert client.unresponsive == ["duckduckgo: CAPTCHA", "google cse: Suspended: access denied", "qwant"]


def test_searxng_settings_enable_several_web_engines():
    import yaml
    from pathlib import Path

    settings = yaml.safe_load((Path(__file__).parents[1] / "deploy/searxng/config/settings.yml").read_text())
    enabled = {e["name"] for e in settings["engines"] if e.get("disabled") is False}
    assert {"bing", "brave", "google", "yahoo", "qwant"} <= enabled
    assert settings["server"]["limiter"] is False and "json" in settings["search"]["formats"]
    assert "secret_key" not in settings.get("server", {})        # the secret stays in .env


def test_searxng_container_cannot_take_over_its_config():
    # seen on the laptop: the image's start-up "chown -R" made the config folder the
    # container's, and "git pull" failed with "unable to unlink old ... settings.yml"
    import yaml
    from pathlib import Path

    compose = yaml.safe_load((Path(__file__).parents[1] / "deploy/searxng/docker-compose.yml").read_text())
    svc = compose["services"]["searxng"]
    assert "./config:/etc/searxng:ro" in svc["volumes"]
    assert "FORCE_OWNERSHIP=false" in svc["environment"]
    assert svc["ports"] == ["127.0.0.1:8888:8080"]                # still local only


def test_searx_client_skips_links_without_a_site():
    # seen on the laptop: a source "http:///go/v1/AbUGJ7..." ended up in the PDF
    def handler(request):
        return httpx.Response(200, json={"results": [
            {"url": "http:///go/v1/AbUGJ7DK", "title": "broken"},
            {"url": "https://www.who.int/nipah", "title": "WHO"}]})

    results = SearxClient("http://127.0.0.1:8888", transport=httpx.MockTransport(handler)).search("q")
    assert [r.url for r in results] == ["https://www.who.int/nipah"]
