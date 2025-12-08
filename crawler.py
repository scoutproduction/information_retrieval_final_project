import os
from urllib.parse import urlparse

import scrapy


class WikiSpider(scrapy.Spider):
    name = "wiki_spider"

    # Scrapy settings specific to this spider
    custom_settings = {
        "ROBOTSTXT_OBEY": True,
        "DOWNLOAD_DELAY": 0.5,
        "USER_AGENT": (
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
            "AppleWebKit/537.36 (KHTML, like Gecko) "
            "Chrome/120.0.0.0 Safari/537.36"
        ),
        # keep logs reasonable
        "LOG_LEVEL": "INFO",
    }

    def __init__(self, start_url=None, max_pages=20, max_depth=2, *args, **kwargs):
        """
        Spider arguments:
          - start_url: seed Wikipedia page
          - max_pages: maximum number of pages to fetch
          - max_depth: maximum link depth from the seed
        """
        super().__init__(*args, **kwargs)

        # Default seed for the assignment
        self.start_url = (
            start_url or "https://en.wikipedia.org/wiki/Information_retrieval"
        )
        self.max_pages = int(max_pages)
        self.max_depth = int(max_depth)

        self.page_count = 0
        self.visited = set()

        # Where to save HTML and the doc map
        self.output_dir = os.path.join("data", "html")
        self.doc_map_path = os.path.join("data", "doc_map.csv")

        os.makedirs(self.output_dir, exist_ok=True)
        os.makedirs(os.path.dirname(self.doc_map_path), exist_ok=True)

        # Initialize doc_map.csv with a header if it doesn't exist
        if not os.path.exists(self.doc_map_path):
            with open(self.doc_map_path, "w", encoding="utf-8") as f:
                f.write("doc_id,url\n")

    # ---------- URL helpers ----------

    def is_wikipedia_article(self, url: str) -> bool:
        """
        Keep only real Wikipedia article URLs like /wiki/Some_Title.
        Filter out special pages like /wiki/Special:Something or /wiki/Help:...
        """
        parsed = urlparse(url)
        if "wikipedia.org" not in parsed.netloc:
            return False

        path = parsed.path or ""
        if not path.startswith("/wiki/"):
            return False

        # Title part after /wiki/
        title = path[len("/wiki/") :]

        # Skip Special:, File:, Help:, etc.
        if ":" in title:
            return False

        return True

    # ---------- Scrapy hooks ----------

    def start_requests(self):
        # Start from the seed URL at depth 0
        yield scrapy.Request(
            self.start_url,
            callback=self.parse_page,
            meta={"depth": 0},
        )

    def parse_page(self, response):
        depth = response.meta.get("depth", 0)
        url = response.url

        # Early stopping conditions
        if url in self.visited:
            return

        if depth > self.max_depth:
            return

        if not self.is_wikipedia_article(url):
            return

        if self.page_count >= self.max_pages:
            return

        # Mark and save this page
        self.visited.add(url)
        self.page_count += 1

        doc_id = f"doc_{self.page_count}"
        filename = os.path.join(self.output_dir, f"{doc_id}.html")

        self.logger.info(f"SAVING [depth={depth}] {url} -> {filename}")

        with open(filename, "wb") as f:
            f.write(response.body)

        # Append to doc_map.csv
        with open(self.doc_map_path, "a", encoding="utf-8") as f:
            f.write(f"{doc_id},{url}\n")

        # If we've hit the depth limit, don't follow outgoing links
        if depth >= self.max_depth:
            return

        # Follow outgoing links
        for href in response.css("a::attr(href)").getall():
            if href.startswith("#") or href.startswith("javascript:"):
                continue

            next_url = response.urljoin(href)

            if next_url in self.visited:
                continue

            if not self.is_wikipedia_article(next_url):
                continue

            # Increase depth by 1
            yield scrapy.Request(
                next_url,
                callback=self.parse_page,
                meta={"depth": depth + 1},
            )
