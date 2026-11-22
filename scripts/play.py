"""Play against a bot in the browser.

    uv run python scripts/play.py                                   # vs the arm 1 baseline
    uv run python scripts/play.py --bot heuristic_v5 --port 8765

Serves viewer/play.html on localhost and opens it. Pick the bot and your seat on
the page; the bot plays its moves as soon as it is its turn. Both players use the
bot's deck. Any agent `scripts/arena.py` takes works as a bot, and `search:<checkpoint>`
is the lookahead bot (rl/search.py's SearchAgent on that checkpoint; the default). With the
source-built engine (CABT_LIB) games are seeded, and the page shows the seed.

Every game is saved as it is played, to human_games/ in the main checkout (--save-dir, or
--no-save): see hand_scope.human.HumanGame.record for the format. Moves can be flagged as
bad on the page, with a note; the flags go into the saved file.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import threading
import traceback
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PAGE = ROOT / "viewer" / "play.html"
def default_save_dir() -> Path:
    """human_games/ in the main checkout: a git worktree's own folder may be deleted with it."""
    try:
        common = subprocess.run(["git", "rev-parse", "--path-format=absolute", "--git-common-dir"], cwd=ROOT,
                                capture_output=True, text=True, check=True).stdout.strip()
        return Path(common).parent / "human_games"
    except (OSError, subprocess.CalledProcessError):
        return ROOT / "human_games"


DEFAULT_BOT = "search:results/arm1-ptr-s0/final.pt"  # the strongest: see results/lookahead


def bots() -> list[str]:
    """Registered agents plus every finished checkpoint under results/."""
    from hand_scope.baselines import registry

    ckpts = sorted(f"ppo:{p.relative_to(ROOT)}" for p in (ROOT / "results").glob("*/final.pt"))
    search = [c.replace("ppo:", "search:", 1) for c in ckpts if "/arm1-ptr-" in c or "/arm3-" in c]
    return search + ckpts + list(registry())


class Server:
    def __init__(self, bot: str, save_dir: Path | None):
        self.lock = threading.Lock()
        self.default_bot = bot
        self.save_dir = save_dir
        self.game = None

    def _save(self) -> None:
        """Save the game after every move of the human's (and so also once it ends): a game
        cut short by stopping the server is kept up to its last move."""
        g = self.game
        if self.save_dir is None or g is None or (g.human_moves == 0 and not g.flags):
            return
        try:
            g.save(self.save_dir)
        except Exception:  # never lose the game in progress over a failed save
            traceback.print_exc()

    def new(self, bot: str, seat: int | None, seed: int | None) -> dict:
        from hand_scope.human import HumanGame

        with self.lock:
            if self.game is not None:
                self.game.close()
            self.game = HumanGame(bot, human_seat=seat, seed=seed)
            return self.game.state()

    def state(self) -> dict | None:
        with self.lock:
            return None if self.game is None else self.game.state()

    def undo(self) -> dict:
        with self.lock:
            if self.game is None:
                raise ValueError("no game running")
            self.game.undo()
            self._save()
            return self.game.state()

    def flag(self, decision: int, note: str, remove: bool) -> dict:
        with self.lock:
            if self.game is None:
                raise ValueError("no game running")
            if remove:
                self.game.unflag(decision)
            else:
                self.game.flag(decision, note)
            self._save()
            return self.game.state()

    def choose(self, picks: list[int]) -> dict:
        with self.lock:
            if self.game is None:
                raise ValueError("no game running")
            self.game.choose(picks)
            self._save()
            return self.game.state()


def handler(server: Server):
    class H(BaseHTTPRequestHandler):
        def log_message(self, *args):  # quiet
            pass

        def _send(self, code: int, body: bytes, kind: str = "application/json") -> None:
            self.send_response(code)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _json(self, obj, code: int = 200) -> None:
            self._send(code, json.dumps(obj).encode())

        def do_GET(self):
            if self.path in ("/", "/index.html"):
                self._send(200, PAGE.read_bytes(), "text/html; charset=utf-8")
            elif self.path == "/api/state":
                self._json({"game": server.state(), "bots": bots(), "default_bot": server.default_bot})
            else:
                self._send(404, b"not found", "text/plain")

        def do_POST(self):
            try:
                body = json.loads(self.rfile.read(int(self.headers.get("Content-Length") or 0)) or b"{}")
                if self.path == "/api/new":
                    seat = body.get("seat")
                    seed = body.get("seed")
                    self._json(server.new(body.get("bot") or server.default_bot,
                                          None if seat in (None, "") else int(seat),
                                          None if seed in (None, "") else int(seed)))
                elif self.path == "/api/flag":
                    self._json(server.flag(int(body["decision"]), str(body.get("note") or ""), bool(body.get("remove"))))
                elif self.path == "/api/undo":
                    self._json(server.undo())
                elif self.path == "/api/choose":
                    self._json(server.choose([int(p) for p in body.get("picks", [])]))
                else:
                    self._send(404, b"not found", "text/plain")
            except ValueError as e:
                self._json({"error": str(e)}, 400)
            except Exception as e:  # engine errors etc.: show them on the page
                traceback.print_exc()
                self._json({"error": f"{type(e).__name__}: {e}"}, 500)

    return H


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--bot", default=DEFAULT_BOT, help="default bot: any arena agent name, ppo:<checkpoint> or search:<checkpoint>")
    p.add_argument("--port", type=int, default=8765)
    p.add_argument("--no-browser", action="store_true")
    p.add_argument("--save-dir", type=Path, default=default_save_dir(),
                   help="where each game is saved (default: human_games/ in the main checkout, %(default)s)")
    p.add_argument("--no-save", action="store_true", help="don't save games")
    args = p.parse_args()

    from hand_scope.engine import lib, supports_seed

    if not hasattr(lib(), "HsStreamSet"):
        print("note: this engine build has no native exports, so search: bots share coin flips only across a\n"
              "      world's rollouts, not every draw (not results/lookahead round 3). Rebuild with\n"
              "      scripts/build_engine.sh for the round 3 bot.")
    if not supports_seed():
        print("note: shipped engine, games are unseeded (set CABT_LIB to the source build to seed them)")
    server = Server(args.bot, None if args.no_save else args.save_dir)
    if not args.no_save:
        print(f"saving games to {args.save_dir}")
    httpd = ThreadingHTTPServer(("127.0.0.1", args.port), handler(server))
    url = f"http://127.0.0.1:{args.port}/"
    print(f"playing at {url}  (Ctrl-C to stop)")
    if not args.no_browser:
        webbrowser.open(url)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
