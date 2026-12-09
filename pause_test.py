"""Headless pause test: Space must freeze every dinosaur, never revive the
built-in Runner dino, and resume cleanly afterwards.

Run with the venv that has Playwright:
    C:\\Users\\HP\\.venvs\\playwright\\Scripts\\python.exe pause_test.py
"""
from __future__ import annotations

import importlib.util
import json
import threading
from http.server import ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PORT = 8767

spec = importlib.util.spec_from_file_location("dino_main", ROOT / "main.py")
server_mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(server_mod)
server = ThreadingHTTPServer(("127.0.0.1", PORT), server_mod.Handler)
threading.Thread(target=server.serve_forever, daemon=True).start()

from playwright.sync_api import sync_playwright  # noqa: E402


def snap(page):
    return page.evaluate("window.__evoDebug.snapshot()")


try:
    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        page = browser.new_page(viewport={"width": 1400, "height": 700})
        errors: list[str] = []
        page.on("pageerror", lambda exc: errors.append(str(exc)))
        page.on("console", lambda msg: errors.append(msg.text) if msg.type == "error" else None)
        page.goto(f"http://127.0.0.1:{PORT}/t-rex-runner-develop/src/index_ai.html")
        page.wait_for_function("window.__evoDebug && window.__evoDebug.snapshot().alive > 0", timeout=20000)
        page.wait_for_timeout(2500)

        running = snap(page)
        print("running:", json.dumps({k: running[k] for k in ("score", "firstX", "alive", "playing", "paused", "nativeX", "nativeHome", "crashed")}))

        # --- pause ----------------------------------------------------------
        page.keyboard.press("Space")
        page.wait_for_timeout(150)
        paused = snap(page)
        page.wait_for_timeout(2000)
        paused_later = snap(page)
        print("paused: ", json.dumps({k: paused_later[k] for k in ("score", "firstX", "alive", "playing", "paused", "nativeX", "crashed", "hud")}))

        assert paused_later["paused"] is True, "Space did not pause the AI"
        assert paused_later["playing"] is False, "world kept running while paused"
        assert paused_later["score"] == paused["score"], "score advanced while paused"
        assert paused_later["firstX"] == paused["firstX"], "dinosaurs moved while paused"
        assert paused_later["nativeX"] == -1000, "built-in dino reappeared on the field"
        assert paused_later["crashed"] is False, "built-in dino crashed while paused"
        assert "Пауза" in paused_later["hud"], "HUD does not show the pause state"

        # --- a focus event must not restart anything ------------------------
        page.evaluate("window.dispatchEvent(new Event('focus'))")
        page.wait_for_timeout(1200)
        focused = snap(page)
        print("focus:  ", json.dumps({k: focused[k] for k in ("score", "firstX", "playing", "paused", "nativeX", "crashed")}))
        assert focused["playing"] is False, "focus event resumed the world while paused"
        assert focused["nativeX"] == -1000, "focus event revived the built-in dino"
        assert focused["score"] == paused_later["score"], "score advanced after focus event"
        assert focused["crashed"] is False, "built-in dino crashed after focus event"

        # --- resume ---------------------------------------------------------
        page.keyboard.press("Space")
        page.wait_for_timeout(2500)
        resumed = snap(page)
        print("resumed:", json.dumps({k: resumed[k] for k in ("score", "firstX", "alive", "playing", "paused", "nativeX", "crashed")}))

        assert resumed["paused"] is False, "Space did not resume"
        assert resumed["playing"] is True, "world did not resume"
        assert resumed["score"] >= paused_later["score"], "score went backwards after resume"
        assert resumed["nativeX"] == -1000, "built-in dino became visible after resume"
        assert resumed["crashed"] is False, "built-in dino crashed after resume"
        assert resumed["alive"] > 0, "no dinosaurs alive after resume"

        # --- blur/focus while running --------------------------------------
        # Whatever offline.js does on focus/blur, it must never bring its own
        # dinosaur back or crash the run.
        page.evaluate("window.dispatchEvent(new Event('blur'))")
        page.wait_for_timeout(400)
        blurred = snap(page)
        print("blur:   ", json.dumps({k: blurred[k] for k in ("score", "firstX", "playing", "paused", "nativeX", "crashed")}))
        assert blurred["nativeX"] == -1000, "blur revived the built-in dino"
        assert blurred["crashed"] is False, "built-in dino crashed on blur"

        page.evaluate("window.dispatchEvent(new Event('focus'))")
        page.wait_for_timeout(1500)
        refocused = snap(page)
        print("refocus:", json.dumps({k: refocused[k] for k in ("score", "firstX", "alive", "playing", "paused", "nativeX", "crashed")}))
        assert refocused["nativeX"] == -1000, "focus revived the built-in dino"
        assert refocused["crashed"] is False, "built-in dino crashed after focus"
        assert refocused["alive"] > 0, "no dinosaurs alive after focus"

        print("errors:", errors[:5])
        assert not errors, "browser errors detected"
        browser.close()
        print("PAUSE OK")
finally:
    server.shutdown()
