import os
import re
import time
from urllib.parse import urlparse
from playwright.sync_api import sync_playwright


class WebScreenshotCapturer:
    """
    Verilen web sayfalarının tam sayfa ekran görüntülerini
    birbirinin üzerine %15 binen (overlapping) dilimler (tiles) halinde yakalar
    ve data/ss/ klasörüne kaydeder.
    """

    def __init__(
        self,
        output_dir: str = "data/ss",
        viewport_width: int = 1280,
        viewport_height: int = 1024,
        overlap_ratio: float = 0.15,
        max_tiles_per_site: int = 8,
    ):
        self.output_dir = output_dir
        self.viewport_width = viewport_width
        self.viewport_height = viewport_height
        self.overlap_ratio = overlap_ratio
        self.max_tiles_per_site = max_tiles_per_site
        os.makedirs(self.output_dir, exist_ok=True)

    @staticmethod
    def _sanitize_domain(url: str) -> str:
        parsed = urlparse(url)
        domain = parsed.netloc or parsed.path
        domain = re.sub(r"[^a-zA-Z0-9_-]", "_", domain)
        return domain.strip("_") or "website"

    @staticmethod
    def _dismiss_popups(page) -> None:
        """Yaygın çerez (cookie) ve pop-up pencerelerini kapatmaya çalışır."""
        common_selectors = [
            "button:has-text('Accept')",
            "button:has-text('Accept All')",
            "button:has-text('Allow all')",
            "button:has-text('I agree')",
            "button:has-text('Got it')",
            "button:has-text('Kabul Et')",
            "button:has-text('Tümünü Kabul Et')",
            "[aria-label='Close']",
        ]
        for selector in common_selectors:
            try:
                btn = page.locator(selector).first
                if btn.is_visible(timeout=500):
                    btn.click(timeout=500)
                    time.sleep(0.3)
            except Exception:
                continue

    def capture_urls(self, urls: list[str], session_id: str) -> list[dict]:
        """
        Verilen URL listesini tarar ve kaydedilen görsel dilimlerin metadata listesini döner.
        """
        session_dir = os.path.join(self.output_dir, session_id)
        os.makedirs(session_dir, exist_ok=True)

        captured_tiles = []
        step_size = int(self.viewport_height * (1 - self.overlap_ratio))

        with sync_playwright() as p:
            browser = p.chromium.launch(headless=True)
            context = browser.new_context(
                viewport={"width": self.viewport_width,
                          "height": self.viewport_height},
                device_scale_factor=1.5,  # Keskin metin ve tablo okunabilirliği için
                user_agent=(
                    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                    "AppleWebKit/537.36 (KHTML, like Gecko) "
                    "Chrome/124.0.0.0 Safari/537.36"
                ),
            )

            for site_idx, raw_url in enumerate(urls, start=1):
                url = raw_url.strip()
                if not url:
                    continue
                if not url.startswith(("http://", "https://")):
                    url = f"https://{url}"

                domain_slug = self._sanitize_domain(url)
                page = context.new_page()

                try:
                    page.goto(url, wait_until="networkidle", timeout=30000)
                    # Dinamik JS animasyonlarının oturması için bekleme
                    time.sleep(1.5)
                    self._dismiss_popups(page)

                    total_height = page.evaluate(
                        "document.documentElement.scrollHeight")
                    current_y = 0
                    tile_idx = 1

                    while current_y < total_height and tile_idx <= self.max_tiles_per_site:
                        page.evaluate(f"window.scrollTo(0, {current_y})")
                        time.sleep(0.4)

                        filename = f"site{site_idx}_{domain_slug}_tile_{tile_idx:02d}.png"
                        filepath = os.path.join(session_dir, filename)

                        page.screenshot(path=filepath, full_page=False)

                        captured_tiles.append(
                            {
                                "url": url,
                                "domain": domain_slug,
                                "tile_index": tile_idx,
                                "scroll_y": current_y,
                                "image_path": filepath,
                            }
                        )

                        current_y += step_size
                        tile_idx += 1

                except Exception as e:
                    print(f"[ERROR] {url} yakalanırken hata oluştu: {e}")
                finally:
                    page.close()

            browser.close()

        return captured_tiles
