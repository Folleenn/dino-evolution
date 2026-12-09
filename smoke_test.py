"""Headless smoke test: start the local server, open index_ai.html and verify DQN state."""
from __future__ import annotations

import importlib.util
import json
import threading
from http.server import ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PORT = 8766

spec = importlib.util.spec_from_file_location("dino_main", ROOT / "main.py")
server_mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(server_mod)
server = ThreadingHTTPServer(("127.0.0.1", PORT), server_mod.Handler)
threading.Thread(target=server.serve_forever, daemon=True).start()

from playwright.sync_api import sync_playwright  # noqa: E402

try:
    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        page = browser.new_page(viewport={"width": 1400, "height": 700})
        errors: list[str] = []
        page.on("pageerror", lambda exc: errors.append(str(exc)))
        page.on("console", lambda msg: errors.append(msg.text) if msg.type == "error" else None)
        page.goto(f"http://127.0.0.1:{PORT}/t-rex-runner-develop/src/index_ai.html")
        page.wait_for_function("window.__evoDebug && window.__evoDebug.snapshot().alive > 0", timeout=20000)
        before = page.evaluate("window.__evoDebug.snapshot()")
        page.wait_for_timeout(10000)
        after = page.evaluate("window.__evoDebug.snapshot()")
        print("before:", json.dumps(before))
        print("after: ", json.dumps(after))
        print("errors:", errors[:5])
        assert not errors, "browser errors detected"
        assert after["epsilon"] <= 1 and after["replay"] >= 0
        assert after["firstDx"] is None or 0 <= after["firstDx"] <= 1
        assert after["field"] >= 1000, "playfield was not widened"
        assert after["runway"] >= 400, "rightmost dinosaur has too little runway"
        # The ground must span the whole widened field at every scroll offset
        # (two original 600 px tiles only covered 1200 px, so the road used to
        # end around the middle of the screen).
        for _ in range(8):
            page.wait_for_timeout(250)
            ground = page.evaluate("window.__evoDebug.snapshot()")
            assert ground["groundTiles"] >= 3, "ground is still made of two tiles"
            assert ground["groundLeft"] <= 0, "ground starts inside the field"
            assert ground["groundRight"] >= ground["field"], (
                f"ground ends at {ground['groundRight']} on a {ground['field']} px field")
        browser.close()
        print("SMOKE OK")
finally:
    server.shutdown()
