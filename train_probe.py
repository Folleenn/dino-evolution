"""Run the AI page headlessly for a while and print the learning curve.

Also accumulates crash records so we can prove that middle pterodactyls
(yPos around 75) are now ducked instead of being hit standing up.
"""
from __future__ import annotations

import importlib.util
import threading
import time
from collections import Counter
from http.server import ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PORT = 8767
SECONDS = 90

spec = importlib.util.spec_from_file_location("dino_main", ROOT / "main.py")
server_mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(server_mod)
server = ThreadingHTTPServer(("127.0.0.1", PORT), server_mod.Handler)
threading.Thread(target=server.serve_forever, daemon=True).start()

from playwright.sync_api import sync_playwright  # noqa: E402

crashes: "Counter[tuple]" = Counter()
seen: set[int] = set()

try:
    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        page = browser.new_page(viewport={"width": 1400, "height": 700})
        errors: list[str] = []
        page.on("pageerror", lambda exc: errors.append(str(exc)))
        page.goto(f"http://127.0.0.1:{PORT}/t-rex-runner-develop/src/index_ai.html")
        page.wait_for_function("window.__evoDebug && window.__evoDebug.snapshot().alive > 0", timeout=20000)
        start = time.time()
        last = None
        while time.time() - start < SECONDS:
            page.wait_for_timeout(5000)
            s = page.evaluate("window.__evoDebug.snapshot()")
            for d in s.get("deaths") or []:
                did = d.get("id")
                if did is not None:
                    if did in seen:
                        continue
                    seen.add(did)
                key = (d.get("t"), d.get("y"), d.get("jump"), d.get("duck"))
                crashes[key] += 1
                if len(seen) <= 8:
                    print("  DETAIL", {k: v for k, v in d.items() if k not in ("trace", "dec")})
            w = s.get("lastWinner") or {}
            last = s
            print(f"t={int(time.time()-start):>3}s gen={s['generation']:>3} eps={s['epsilon']:.3f} "
                  f"assist={s.get('assist')} score={s.get('score')}/{s.get('limit')} "
                  f"hi={s.get('bestScore')} alive={s['alive']:>2} "
                  f"cacti={s['cacti']:>3}/{s.get('cactiLeader')} span={s.get('trainSpan')} "
                  f"field={s.get('field')} runway={s.get('runway')} "
                  f"stalls={s.get('stalls')}/{s.get('maxDt')} "
                  f"cd={s.get('cdJumps')}/{s.get('cdDucks')} "
                  f"acts={s.get('jumps')}/{s.get('ducks')} pen={s.get('penalties')} "
                  f"winner={w.get('firstLife','-')}/{w.get('firstCacti','-')}")
        print("errors:", errors[:3])

        # Focused check: middle pterodactyl (y=75) crashes while standing.
        mid = {k: n for k, n in crashes.items() if k[0] == "PTERODACTYL" and k[1] == 75}
        bad_mid = sum(n for k, n in mid.items() if k[3] is False)
        print(f"unique crashes total={sum(crashes.values())}")
        for k, n in sorted(crashes.items(), key=lambda kv: -kv[1]):
            print(f"  {k} x{n}")
        print(f"middle-ptero: total={sum(mid.values())} standing(duck=False)={bad_mid}")
        if bad_mid:
            print("  WARNING: middle pterodactyls still hit while standing!")
        if last:
            print(f"final: gen={last['generation']} hi={last.get('bestScore')} "
                  f"eps={last['epsilon']:.3f} replay={last['replay']}")
        browser.close()
finally:
    server.shutdown()
