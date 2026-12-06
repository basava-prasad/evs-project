"""Download the photos and the video used by the web front end from Wikimedia Commons, with their licence credits.

    python scripts/fetch_web_media.py            # writes frontend/media/*.jpg|*.webm + frontend/media/credits.json

Only freely licensed files are used (CC0 / CC BY / CC BY-SA). Each file's author, licence and source page are read
from the Commons API and written to credits.json; the site shows them in its footer, as those licences require.
Images are fetched as 1600 px wide scaled versions and the video as a 720p WebM transcode, so the site stays light.
"""
from __future__ import annotations

import json
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUT = PROJECT_ROOT / "frontend" / "media"
API = "https://commons.wikimedia.org/w/api.php"
UA = "EcoRouteAI-academic-demo/1.0 (media build script)"
ALLOWED_LICENCES = re.compile(r"^(CC0|Public domain|CC BY(-SA)? \d\.\d)$")

# (local name, Commons file title, role on the page)
IMAGES = [
    ("skyline", "File:Bangalore skyline 2011 (6720868413).jpg", "hero poster"),
    ("urban-road", "File:An urban road and traffic in Bangalore Karnataka India April 2014.jpg", "problem"),
    ("traffic-view", "File:TRAFFIC VIEW IN BANGALORE.jpg", "problem"),
    ("brigade-night", "File:Brigade Road, Bangalore at night (2024) 01.jpg", "gallery"),
    ("metro-flyover", "File:Namma Metro flyover, Jayanagar (2024) 08.jpg", "gallery"),
    ("street-trees", "File:Bangalore street trees and traffic 1.jpg", "eco"),
    ("orr", "File:Outer Ring Road from Bangalore Central (7988561197).jpg", "gallery"),
    ("ub-city", "File:UB City (6720862937).jpg", "gallery"),
]
VIDEO = ("traffic-circle", "File:Banashankari traffic circle, Banashankari, Bangalore (2024) 01.ogg", "hero video")


def _get(url: str, tries: int = 6) -> bytes:
    """GET with polite pacing and back-off on HTTP 429 (Wikimedia rate limit)."""
    for attempt in range(tries):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": UA}), timeout=120) as r:
                data = r.read()
            time.sleep(1.5)
            return data
        except urllib.error.HTTPError as e:
            if e.code != 429 or attempt == tries - 1:
                raise
            wait = float(e.headers.get("Retry-After") or 0) or 10 * (attempt + 1)
            print(f"    rate-limited; waiting {wait:.0f} s")
            time.sleep(min(wait, 120))
    raise RuntimeError("unreachable")


def _download(url: str, path: Path) -> int:
    """Download unless the file is already there (re-runs only fetch what is missing)."""
    if path.is_file() and path.stat().st_size > 0:
        return path.stat().st_size
    data = _get(url)
    path.write_bytes(data)
    return len(data)


def _api(**params) -> dict:
    return json.loads(_get(API + "?" + urllib.parse.urlencode({"format": "json", **params})))


def _strip(html: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"<[^>]+>", "", html or "")).strip()


def _meta(info: dict) -> dict:
    m = info.get("extmetadata", {})
    val = lambda k: _strip(m.get(k, {}).get("value", ""))  # noqa: E731
    return {"author": val("Artist") or "unknown", "licence": val("LicenseShortName"), "licence_url": val("LicenseUrl"),
            "source": info.get("descriptionurl")}


def fetch_image(name: str, title: str, role: str) -> dict:
    page = next(iter(_api(action="query", titles=title, prop="imageinfo", iiprop="url|extmetadata|mime",
                          iiurlwidth=1600)["query"]["pages"].values()))
    info = page["imageinfo"][0]
    credit = _meta(info)
    if not ALLOWED_LICENCES.match(credit["licence"]):
        raise ValueError(f"{title}: licence {credit['licence']!r} is not in the allowed set")
    path = OUT / f"{name}.jpg"
    n = _download(info.get("thumburl") or info["url"], path)
    return {"file": path.name, "title": title.removeprefix("File:"), "role": role, "bytes": n, **credit}


def fetch_video(name: str, title: str, role: str) -> dict:
    page = next(iter(_api(action="query", titles=title, prop="videoinfo", viprop="url|extmetadata|derivatives")["query"]["pages"].values()))
    info = page["videoinfo"][0]
    credit = _meta(info)
    if not ALLOWED_LICENCES.match(credit["licence"]):
        raise ValueError(f"{title}: licence {credit['licence']!r} is not in the allowed set")
    webm = [d for d in info.get("derivatives", []) if d.get("type", "").startswith("video/webm")]
    pick = sorted(webm, key=lambda d: (abs(int(d.get("height", 0)) - 720), "vp9" not in d.get("transcodekey", "")))
    if not pick:
        raise ValueError(f"{title}: no WebM transcode available")
    path = OUT / f"{name}.webm"
    n = _download(pick[0]["src"], path)
    return {"file": path.name, "title": title.removeprefix("File:"), "role": role, "bytes": n,
            "height": pick[0].get("height"), **credit}


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    credits = []
    for name, title, role in IMAGES:
        credits.append(fetch_image(name, title, role))
        print(f"  {credits[-1]['file']:<22} {credits[-1]['bytes'] / 1024:7.0f} KiB  {credits[-1]['licence']:<14} {credits[-1]['author'][:40]}")
    credits.append(fetch_video(*VIDEO))
    print(f"  {credits[-1]['file']:<22} {credits[-1]['bytes'] / 1024:7.0f} KiB  {credits[-1]['licence']:<14} {credits[-1]['author'][:40]}")
    (OUT / "credits.json").write_text(json.dumps(credits, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"credits -> {OUT / 'credits.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
