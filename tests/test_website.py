"""Check the published paths, bilingual navigation and both sitemap formats."""

import json
import tempfile
import unittest
import xml.etree.ElementTree as ET
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import urldefrag, urljoin

from website.build import BASE, build


class Page(HTMLParser):
    def __init__(self, path):
        super().__init__()
        self.links = []
        self.alternates = {}
        self.ids = set()
        self.headings = 0
        self.feed(path.read_text(encoding="utf-8"))

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        if tag == "html":
            self.lang = attrs["lang"]
        if tag == "h1":
            self.headings += 1
        if "id" in attrs:
            self.ids.add(attrs["id"])
        # The homepage viewer resolves camera fragments through thumb.dataset.id.
        if tag == "a" and attrs.get("class") == "thumb":
            self.ids.add(attrs["data-id"])
        if tag == "link" and attrs.get("rel") == "canonical":
            self.canonical = attrs["href"]
        if tag == "link" and attrs.get("rel") == "alternate":
            self.alternates[attrs["hreflang"]] = attrs["href"]
        for key in ("href", "src"):
            if key in attrs:
                self.links.append(attrs[key])


class WebsiteTest(unittest.TestCase):
    def test_site(self):
        with tempfile.TemporaryDirectory() as td:
            out = Path(td)
            verification = out / "google-example.html"
            verification.write_text("preserve")
            build(out)
            self.assertEqual(verification.read_text(), "preserve")
            pages = {
                urljoin(
                    BASE, path.relative_to(out).as_posix()[: -len("index.html")]
                ): Page(path)
                for path in out.rglob("index.html")
            }
            self.assertEqual(len(pages), 8)
            xml = ET.parse(out / "sitemap.xml")
            urls = [e.text for e in xml.findall("{*}url/{*}loc")]
            self.assertEqual(urls, (out / "sitemap.txt").read_text().splitlines())
            self.assertCountEqual(urls, pages.keys())
            for url, page in pages.items():
                with self.subTest(url=url):
                    self.assertEqual(page.canonical, url)
                    self.assertEqual(page.headings, 1)
                    self.assertEqual(page.alternates[page.lang], url)
                    self.assertEqual(
                        page.alternates["x-default"], page.alternates["en"]
                    )
                    for lang in ("en", "zh-Hans"):
                        other = pages[page.alternates[lang]]
                        self.assertEqual(other.lang, lang)
                        self.assertEqual(other.alternates, page.alternates)
                    for href in page.links:
                        dst, fragment = urldefrag(urljoin(url, href))
                        if dst.startswith(BASE):
                            if dst.endswith("/"):
                                self.assertIn(dst, pages)
                                if fragment:
                                    self.assertIn(fragment, pages[dst].ids)
                            else:
                                self.assertTrue((out / dst[len(BASE) :]).is_file(), dst)
                        else:
                            self.assertTrue(href.startswith("https://"), href)
            for lang in ("", "zh/"):
                home = BASE + lang
                reachable = {urljoin(home, href) for href in pages[home].links}
                self.assertTrue(
                    {url for url in pages if url.startswith(home + "guides/")}
                    <= reachable
                )
                html = (out / lang / "guides/densification/index.html").read_text()
                self.assertIn("15,000 · 30,000 · 50,000", html)
                json.loads(
                    html.split('type="application/ld+json">')[1].split("</script>")[0]
                )
