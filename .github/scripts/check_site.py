"""Check local HTML links and assets, including each responsive image candidate."""

import sys
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import unquote, urljoin, urlsplit

SITE = "https://ahkarimi.github.io/"


class Links(HTMLParser):
    def __init__(self):
        super().__init__()
        self.urls = set()

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        for key in ("href", "src", "poster"):
            if attrs.get(key):
                self.urls.add(attrs[key])
        if attrs.get("srcset") and not attrs["srcset"].startswith("data:"):
            for candidate in attrs["srcset"].split(","):
                if candidate.strip():
                    self.urls.add(candidate.split()[0])


def check(root):
    pages = list(root.rglob("*.html"))
    missing = set()
    for page in pages:
        links = Links()
        links.feed(page.read_text(encoding="utf-8"))
        source = page.relative_to(root).as_posix()
        for href in links.urls:
            url = urlsplit(urljoin(urljoin(SITE, source), href))
            if url.hostname != urlsplit(SITE).hostname:
                continue
            target = root / unquote(url.path).lstrip("/")
            if target.is_dir():
                target /= "index.html"
            if not target.is_file():
                missing.add((source, url.path))
    for source, path in sorted(missing):
        print(f"{source} links to missing file {path}")
    print(f"Checked {len(pages)} HTML files, found {len(missing)} broken links.")
    return bool(pages) and not missing


if __name__ == "__main__":
    sys.exit(0 if check(Path(sys.argv[1])) else 1)
