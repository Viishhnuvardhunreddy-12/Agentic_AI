"""Web tools (Stage 6): search through the local SearXNG and fetch pages safely. No model.

Safety rules enforced here, not by the model:
  * search goes only to the configured SearXNG (127.0.0.1:8888 by default)
  * page fetches allow only http/https on ports 80/443, and refuse any host that resolves to
    a private, loopback, link-local or otherwise internal address. Every redirect is checked
    the same way. So a search result or a page can't point the assistant at Ollama, your
    router or anything else on your machine or network ("SSRF")
  * robots.txt is respected; the user agent says who we are; nothing bypasses logins
  * size and time limits on every download; only HTML and plain text are read
  * page text is DATA: callers must clean it (app.security.injection) and present it as untrusted
"""

from __future__ import annotations

import ipaddress
import logging
import re
import socket
import urllib.robotparser
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from urllib.parse import urljoin, urlsplit

import httpx

log = logging.getLogger(__name__)

USER_AGENT = "LocalAssistant/0.1 (personal research assistant; respects robots.txt)"


class WebError(Exception):
    """Search or fetch failed. The message is safe to show the user."""


@dataclass
class SearchResult:
    title: str
    url: str
    snippet: str
    published: str = ""


@dataclass
class Page:
    url: str          # final URL after redirects
    title: str
    text: str         # extracted main text (untrusted)
    ok: bool = True
    error: str = ""
    published: str = ""  # the page's own first-published date (YYYY-MM-DD), else ""
    updated: str = ""    # its last-updated date when later than published (wikis, live pages)


Resolver = Callable[[str], list[str]]


def system_resolver(host: str) -> list[str]:
    return sorted({info[4][0] for info in socket.getaddrinfo(host, None)})


def is_public_address(ip: str) -> bool:
    addr = ipaddress.ip_address(ip)
    if isinstance(addr, ipaddress.IPv6Address) and addr.ipv4_mapped:
        addr = addr.ipv4_mapped
    return addr.is_global and not addr.is_multicast


# --------------------------------------------------------------------------- search


class SearxClient:
    def __init__(self, base_url: str, *, timeout_s: float = 10.0,
                 transport: httpx.BaseTransport | None = None) -> None:
        self.base_url = base_url.rstrip("/")
        # trust_env=False: SearXNG is local, so never send its traffic through a system proxy
        self.client = httpx.Client(timeout=timeout_s, transport=transport, trust_env=False,
                                   headers={"User-Agent": USER_AGENT})
        self.unresponsive: list[str] = []  # engines that didn't answer the last search

    def search(self, query: str, *, limit: int = 8) -> list[SearchResult]:
        try:
            resp = self.client.get(f"{self.base_url}/search",
                                   params={"q": query, "format": "json", "safesearch": 1})
        except httpx.HTTPError as exc:
            raise WebError(
                "Web search isn't reachable. Start it with: "
                "cd deploy/searxng && sudo docker compose up -d"
            ) from exc
        if resp.status_code != 200:
            raise WebError(f"Web search answered with an error (HTTP {resp.status_code}).")
        try:
            data = resp.json()
        except ValueError as exc:
            raise WebError("Web search returned something that isn't JSON. Is format json enabled?") from exc
        # engines that timed out or were blocked, e.g. [["google", "timeout"]]: an empty result
        # then means "try again", not "nothing exists"
        self.unresponsive = [f"{e[0]}: {e[1]}" if len(e) > 1 and e[1] else str(e[0])
                             for e in data.get("unresponsive_engines") or [] if e]
        if self.unresponsive:
            log.info("Search engines that didn't respond: %s", data.get("unresponsive_engines"))
        out, seen = [], set()
        for r in data.get("results", []):
            url = str(r.get("url") or "")
            # an engine once returned "http:///go/v1/..." (no site name): useless as a source
            if not url.startswith(("http://", "https://")) or not urlsplit(url).hostname or url in seen:
                continue
            seen.add(url)
            out.append(SearchResult(title=str(r.get("title") or url)[:200], url=url,
                                    snippet=str(r.get("content") or "")[:500],
                                    published=str(r.get("publishedDate") or "")[:30]))
            if len(out) >= limit:
                break
        return out


# --------------------------------------------------------------------------- fetch


class SafeFetcher:
    def __init__(self, *, timeout_s: float = 8.0, max_bytes: int = 2 * 2**20,
                 max_redirects: int = 3, respect_robots: bool = True,
                 resolver: Resolver = system_resolver,
                 transport: httpx.BaseTransport | None = None) -> None:
        self.max_bytes = max_bytes
        self.max_redirects = max_redirects
        self.respect_robots = respect_robots
        self.resolve = resolver
        self.client = httpx.Client(timeout=timeout_s, transport=transport, follow_redirects=False,
                                   headers={"User-Agent": USER_AGENT,
                                            "Accept": "text/html,text/plain;q=0.9,*/*;q=0.1",
                                            # without it a site showed Hindi dates (it guessed
                                            # from the location); answers are written in the
                                            # user's language anyway
                                            "Accept-Language": "en;q=1.0, hi;q=0.5, te;q=0.5"})
        self._robots: dict[str, urllib.robotparser.RobotFileParser | None] = {}

    # ------------------------------------------------------------------ checks
    def check_url(self, url: str) -> None:
        """Raise WebError unless the URL is a public http(s) address on port 80/443."""
        parts = urlsplit(url)
        if parts.scheme not in ("http", "https"):
            raise WebError(f"Only http and https links are fetched (not {parts.scheme or 'none'}).")
        if parts.username or parts.password:
            raise WebError("Links with a user name or password are not fetched.")
        host = parts.hostname or ""
        if not host:
            raise WebError("The link has no host.")
        port = parts.port or (443 if parts.scheme == "https" else 80)
        if port not in (80, 443):
            raise WebError(f"Only the standard web ports are allowed (not {port}).")
        try:
            addresses = [host] if _is_ip(host) else self.resolve(host)
        except OSError as exc:
            raise WebError(f"Couldn't find the site {host}.") from exc
        if not addresses or not all(is_public_address(a) for a in addresses):
            raise WebError(f"{host} points to a private or local address; it is not fetched.")

    def allowed_by_robots(self, url: str) -> bool:
        if not self.respect_robots:
            return True
        parts = urlsplit(url)
        origin = f"{parts.scheme}://{parts.netloc}"
        if origin not in self._robots:
            parser: urllib.robotparser.RobotFileParser | None = urllib.robotparser.RobotFileParser()
            try:
                resp = self._get(origin + "/robots.txt", limit=200_000)
                if resp[0] >= 400:
                    parser.parse([])            # no robots.txt: everything allowed
                else:
                    parser.parse(resp[2].decode("utf-8", "replace").splitlines())
            except WebError:
                parser.parse([])                # robots.txt unreachable: treat as allowed
            self._robots[origin] = parser
        robots = self._robots[origin]
        return robots is None or robots.can_fetch(USER_AGENT, url)

    # ------------------------------------------------------------------ download
    def _get(self, url: str, *, limit: int) -> tuple[int, str, bytes, str]:
        """GET with manual, re-checked redirects and a size cap. Returns (status, type, body, final_url)."""
        for _ in range(self.max_redirects + 1):
            self.check_url(url)
            try:
                with self.client.stream("GET", url) as resp:
                    if resp.status_code in (301, 302, 303, 307, 308) and resp.headers.get("location"):
                        url = urljoin(url, resp.headers["location"])
                        continue
                    ctype = resp.headers.get("content-type", "").split(";")[0].strip().lower()
                    body = bytearray()
                    for chunk in resp.iter_bytes():
                        body += chunk
                        if len(body) > limit:
                            break
                    return resp.status_code, ctype, bytes(body[:limit]), url
            except httpx.HTTPError as exc:
                raise WebError(f"Couldn't download {urlsplit(url).hostname}: {type(exc).__name__}.") from exc
        raise WebError("Too many redirects.")

    def fetch(self, url: str) -> Page:
        try:
            if not self.allowed_by_robots(url):
                return Page(url, "", "", ok=False, error="the site's robots.txt asks bots not to read this page")
            status, ctype, body, final = self._get(url, limit=self.max_bytes)
        except WebError as exc:
            return Page(url, "", "", ok=False, error=str(exc))
        if status >= 400:
            return Page(final, "", "", ok=False, error=f"HTTP {status}")
        if ctype not in ("text/html", "application/xhtml+xml", "text/plain", ""):
            return Page(final, "", "", ok=False, error=f"not a web page ({ctype})")
        html = body.decode(_charset_guess(body), "replace")
        if ctype == "text/plain":
            return Page(final, "", html.strip())
        title, text, published, updated = extract_main_text(html, final)
        if not text:
            return Page(final, title, "", ok=False, error="no readable text (the page may need JavaScript)")
        return Page(final, title, text, published=published, updated=updated)

    def fetch_many(self, urls: list[str], workers: int = 4) -> list[Page]:
        with ThreadPoolExecutor(max_workers=max(1, min(workers, len(urls) or 1))) as pool:
            return list(pool.map(self.fetch, urls))


# --------------------------------------------------------------------------- helpers


def _is_ip(host: str) -> bool:
    try:
        ipaddress.ip_address(host)
        return True
    except ValueError:
        return False


def _charset_guess(body: bytes) -> str:
    head = body[:2048].lower()
    for enc in ("utf-8", "iso-8859-1", "windows-1252"):
        if f"charset={enc}".encode() in head or f'charset="{enc}"'.encode() in head:
            return enc
    return "utf-8"


def extract_main_text(html: str, url: str = "") -> tuple[str, str, str, str]:
    """Main article text without menus, ads and footers (trafilatura).
    Returns (title, text, published, updated). The dates matter: a press release's date often
    sits in the page header, outside the main text, and without it the model guessed today's
    date. A wiki's "published" is when the article was created (Wikipedia gave 2005 for a page
    edited this week), so the last-updated date is kept too."""
    import trafilatura

    text = trafilatura.extract(html, url=url or None, include_comments=False, include_tables=True,
                               include_links=False, favor_precision=True, deduplicate=True) or ""
    title, published = "", ""
    try:
        meta = trafilatura.extract_metadata(html, default_url=url or None)
        if meta:
            title = meta.title or ""
            published = str(meta.date or "")[:10]
    except Exception:  # metadata is optional
        pass
    updated = ""
    try:  # header/structured data only (no guessing from the body text)
        import htmldate

        updated = str(htmldate.find_date(html, original_date=False, extensive_search=False) or "")[:10]
    except Exception:  # optional, like the metadata
        pass
    if published.endswith("-01-01") and not _states_new_year(html, published[:4]):
        published = ""  # only a year was found, e.g. "© Time and Date AS 1995-2026"
    if not published or updated <= published:
        updated = ""
    return title.strip(), text.strip(), published, updated


def _states_new_year(html: str, year: str) -> bool:
    """Whether the page really says 1 January <year> (date-finding tools return 1 January
    when they only find a year, such as a copyright line)."""
    pattern = (rf"{year}-01-01|\b1(?:st)?\s+jan(?:uary)?\.?,?\s+{year}|"
               rf"\bjan(?:uary)?\.?\s+1(?:st)?,?\s+{year}")
    return re.search(pattern, html, re.I) is not None
