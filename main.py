"""Local launcher/checkpoint server for the Chrome Dino Evolution project."""
from http.server import ThreadingHTTPServer, SimpleHTTPRequestHandler
from pathlib import Path
import json, threading, webbrowser, time, os

ROOT = Path(__file__).resolve().parent
SAVE_DIR = ROOT / 'checkpoints'
SAVE_DIR.mkdir(exist_ok=True)
STATE_FILE = SAVE_DIR / 'latest.json'
BACKUP_FILE = SAVE_DIR / 'latest.backup.json'

class Handler(SimpleHTTPRequestHandler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=str(ROOT), **kwargs)
    def do_GET(self):
        if self.path == '/api/load':
            data = json.loads(STATE_FILE.read_text('utf-8')) if STATE_FILE.exists() else None
            raw = json.dumps(data).encode()
            self.send_response(200); self.send_header('Content-Type','application/json')
            self.send_header('Content-Length',str(len(raw))); self.end_headers(); self.wfile.write(raw); return
        return super().do_GET()
    def do_POST(self):
        if self.path != '/api/save':
            self.send_error(404); return
        length = int(self.headers.get('Content-Length','0'))
        if length > 80_000_000:
            self.send_error(413); return
        payload = self.rfile.read(length)
        try:
            obj = json.loads(payload)
            temp = SAVE_DIR / 'latest.tmp'
            temp.write_text(json.dumps(obj, separators=(',',':')), encoding='utf-8')
            if STATE_FILE.exists():
                BACKUP_FILE.write_bytes(STATE_FILE.read_bytes())
            os.replace(temp, STATE_FILE)
            # Separate, human-readable training artifacts are kept alongside
            # the complete resumable state.
            (SAVE_DIR / 'replay_buffer.json').write_text(json.dumps(obj.get('replay', []), separators=(',',':')), encoding='utf-8')
            stats = {k: obj.get(k) for k in ('generation','epsilon','bestEver','savedAt','recentWinners')}
            stats['agents'] = [{k: a.get(k, 0) for k in ('id','life','totalReward','cactiPassed','jumpPenalties','goodCrouchFrames')} for a in obj.get('agents', [])]
            (SAVE_DIR / 'stats.json').write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding='utf-8')
            winners = obj.get('recentWinners') or []
            if winners:
                win = winners[-1]
                gen = int(win.get('generation', 0))
                archive = SAVE_DIR / f'generation_{gen:04d}.json'
                if gen > 0 and not archive.exists():
                    archive.write_text(json.dumps(win, separators=(',',':')), encoding='utf-8')
                best_file = SAVE_DIR / 'best.json'
                if float(win.get('firstLife', 0)) >= float(obj.get('bestEver', 0)):
                    best_file.write_text(json.dumps(win, separators=(',',':')), encoding='utf-8')
            raw = b'{"ok":true}'
            self.send_response(200)
        except Exception as exc:
            raw = json.dumps({'ok':False,'error':str(exc)}).encode(); self.send_response(500)
        self.send_header('Content-Type','application/json'); self.send_header('Content-Length',str(len(raw)))
        self.end_headers(); self.wfile.write(raw)
    def log_message(self, fmt, *args):
        if '/api/' not in str(args):
            super().log_message(fmt, *args)

if __name__ == '__main__':
    server = ThreadingHTTPServer(('127.0.0.1', 8765), Handler)
    url = 'http://127.0.0.1:8765/t-rex-runner-develop/src/index_ai.html'
    print('\nDino Evolution: ' + url)
    print('S — save | SPACE — pause/resume | ESC — save and stop browser session')
    threading.Timer(0.8, lambda: webbrowser.open(url)).start()
    try: server.serve_forever()
    except KeyboardInterrupt: print('\nServer stopped.')
    finally: server.server_close()
