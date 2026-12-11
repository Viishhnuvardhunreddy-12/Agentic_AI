"""Stage 6 check: is the local SearXNG up, which web engines are on, and does a search work?

    python -m benchmarks.search_check                  # waits for SearXNG, searches "Nipah virus"
    python -m benchmarks.search_check "ubuntu 26.04"   # another query
    python -m benchmarks.search_check --wait 60        # wait longer after a (re)start

Talks only to SearXNG on this laptop (127.0.0.1); SearXNG asks the search engines.
Prints the web engines SearXNG has switched on (so you can see a settings change took
effect), the number of results, the engines that didn't answer and why (CAPTCHA, timeout,
...), and the first few results.
"""

from __future__ import annotations

import argparse
import sys
import time

import httpx

from app.config import get_settings
from app.tools.web_tools import SearxClient, WebError

WEB_ENGINES = ("bing", "brave", "duckduckgo", "google", "google cse", "qwant", "yahoo")


def wait_until_up(base: str, seconds: float) -> bool:
    """SearXNG needs a few seconds after "docker compose up -d" before it answers."""
    deadline = time.monotonic() + seconds
    with httpx.Client(timeout=3.0, trust_env=False) as client:
        while True:
            try:
                if client.get(f"{base}/healthz").status_code == 200:
                    return True
            except httpx.HTTPError:
                pass
            if time.monotonic() >= deadline:
                return False
            time.sleep(1.0)


def enabled_web_engines(base: str) -> list[str]:
    data = httpx.get(f"{base}/config", timeout=5.0, trust_env=False).json()
    return sorted(e["name"] for e in data.get("engines", [])
                  if e.get("enabled") and e.get("name") in WEB_ENGINES)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("query", nargs="?", default="Nipah virus")
    ap.add_argument("--wait", type=float, default=30.0, help="seconds to wait for SearXNG to start")
    args = ap.parse_args(argv)
    base = get_settings().searxng_url.rstrip("/")

    print(f"SearXNG at {base}: waiting up to {args.wait:.0f} s for it to answer...")
    if not wait_until_up(base, args.wait):
        print("It doesn't answer. Check it with:\n"
              "  cd ~/Agentic_AI/deploy/searxng && sudo docker compose ps\n"
              "  sudo docker compose logs --tail 30")
        return 1
    print("  up.")

    try:
        engines = enabled_web_engines(base)
        print(f"Web engines switched on ({len(engines)}): {', '.join(engines) or 'none'}")
        if len(engines) <= 2:
            print("  Only the defaults: the new settings.yml isn't loaded. Run:\n"
                  "  cd ~/Agentic_AI/deploy/searxng && sudo docker compose up -d --force-recreate")
    except (httpx.HTTPError, ValueError) as exc:
        print(f"Couldn't read the engine list: {exc}")

    client = SearxClient(base)
    started = time.monotonic()
    try:
        results = client.search(args.query)
    except WebError as exc:
        print(f"Search failed: {exc}")
        return 1
    took = time.monotonic() - started
    print(f"Search {args.query!r}: {len(results)} results in {took:.1f} s")
    if client.unresponsive:
        print(f"  didn't answer: {', '.join(client.unresponsive)}")
    for r in results[:5]:
        print(f"  - {r.title[:70]} | {r.url[:80]}")
    if not results:
        print("No results. If every engine above timed out, try again in a few minutes "
              "(engines pause after blocking us).")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
