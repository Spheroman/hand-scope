"""Direct ctypes binding to the cabt engine, bypassing kaggle_environments.

The stock `kaggle_environments.envs.cabt` wrapper keeps one battle in a global
`Battle` class and routes every step through the kaggle env loop. Here each
`Game` owns its own battle pointer, so many games can run in one process and
the per-step cost is one `Select` call plus one JSON decode.

Only the shared library is reused from the installed kaggle-environments
package; set CABT_LIB to point at a different build.
"""

from __future__ import annotations

import ctypes
import json
import os
import platform
import shutil
from dataclasses import dataclass, field
from pathlib import Path


class _StartData(ctypes.Structure):
    _fields_ = [
        ("battlePtr", ctypes.c_void_p),
        ("errorPlayer", ctypes.c_int),
        ("errorType", ctypes.c_int),
    ]


class _SerialData(ctypes.Structure):
    _fields_ = [
        ("json", ctypes.c_char_p),
        ("data", ctypes.POINTER(ctypes.c_ubyte)),
        ("count", ctypes.c_int),
        ("selectPlayer", ctypes.c_int),
    ]


def _default_lib_path() -> Path:
    import importlib.util

    # find_spec on the top-level package does not execute its __init__.
    spec = importlib.util.find_spec("kaggle_environments")
    if spec is None or spec.origin is None:
        raise ImportError("kaggle-environments is not installed; set CABT_LIB")
    d = Path(spec.origin).parent / "envs" / "cabt" / "cg"
    system = platform.system()
    if system == "Windows":
        return d / "cg.dll"
    if system == "Darwin":
        return d / "libcg.dylib"
    if platform.machine() in ("arm64", "aarch64"):
        return d / "libcg-arm64.so"
    return d / "libcg.so"


_libs: dict[Path, ctypes.CDLL] = {}


def lib(src: str | os.PathLike | None = None) -> ctypes.CDLL:
    """Load and initialize an engine library once per process.

    Defaults to $CABT_LIB, else the library shipped with kaggle-environments.
    Different paths load as independent engines.
    """
    src = Path(src or os.environ.get("CABT_LIB") or _default_lib_path()).resolve()
    if src not in _libs:
        # Load a private copy. kaggle_environments' own sim.py dlopens the same
        # file and calls GameInitialize(); a second init on one image corrupts
        # engine state ("buffer full" abort). A copy is a distinct image.
        cache = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")) / "hand_scope"
        cache.mkdir(parents=True, exist_ok=True)
        path = cache / f"{src.stem}-{src.stat().st_size}-{int(src.stat().st_mtime)}{src.suffix}"
        if not path.exists():
            shutil.copy2(src, path)
        l = ctypes.cdll.LoadLibrary(str(path))
        l.GameInitialize()
        l.BattleStart.restype = _StartData
        l.BattleStart.argtypes = [ctypes.POINTER(ctypes.c_int)]
        l.BattleStartReverse.restype = _StartData
        l.BattleStartReverse.argtypes = [ctypes.POINTER(ctypes.c_int)]
        if hasattr(l, "BattleStartSeeded"):  # source builds only (scripts/engine_seed.cpp)
            l.BattleStartSeeded.restype = _StartData
            l.BattleStartSeeded.argtypes = [ctypes.POINTER(ctypes.c_int), ctypes.c_int, ctypes.c_uint64]
        l.BattleFinish.argtypes = [ctypes.c_void_p]
        l.GetBattleData.restype = _SerialData
        l.GetBattleData.argtypes = [ctypes.c_void_p]
        l.Select.restype = ctypes.c_int
        l.Select.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_int), ctypes.c_int]
        l.VisualizeData.restype = ctypes.c_char_p
        l.VisualizeData.argtypes = [ctypes.c_void_p]
        # Determinized search (agent side): see `Search`.
        IntP = ctypes.POINTER(ctypes.c_int)
        l.AgentStart.restype = ctypes.c_void_p
        l.SearchBegin.restype = ctypes.c_char_p
        l.SearchBegin.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_int, IntP, IntP, IntP, IntP, IntP, IntP, ctypes.c_int]
        l.SearchStep.restype = ctypes.c_char_p
        l.SearchStep.argtypes = [ctypes.c_void_p, ctypes.c_longlong, IntP, ctypes.c_int]
        l.SearchEnd.argtypes = [ctypes.c_void_p]
        l.SearchRelease.argtypes = [ctypes.c_void_p, ctypes.c_longlong]
        _libs[src] = l
    return _libs[src]


class EngineError(RuntimeError):
    pass


def supports_seed(engine: ctypes.CDLL | None = None) -> bool:
    """True for source builds, whose battles can be replayed from a seed."""
    return hasattr(engine or lib(), "BattleStartSeeded")


@dataclass
class Game:
    """A single game (not a best-of-three match) between two 60-card decks.

    `obs` is the observation for the player who must act next
    (`obs["current"]["yourIndex"]`); it hides that player's opponent's hand.

    With `seed`, every shuffle and coin flip is fixed, so the same seed and the
    same choices replay the same game. Needs a source build (`supports_seed`).
    """

    deck0: list[int]
    deck1: list[int]
    reverse: bool = False
    engine: ctypes.CDLL | None = field(default=None, repr=False)
    seed: int | None = None
    obs: dict = field(init=False)
    search_input: bytes = field(init=False, repr=False)
    _ptr: int | None = field(init=False, default=None, repr=False)

    def __post_init__(self) -> None:
        if len(self.deck0) != 60 or len(self.deck1) != 60:
            raise ValueError("decks must contain 60 cards")
        if self.engine is None:
            self.engine = lib()
        cards = self.deck0 + self.deck1
        arg = (ctypes.c_int * 120)(*cards)
        if self.seed is not None:
            if not supports_seed(self.engine):
                raise EngineError("seeded games need the source-built engine: see scripts/build_engine.sh, then set CABT_LIB")
            start = self.engine.BattleStartSeeded(arg, int(self.reverse), self.seed % 2**64)
        else:
            start = (self.engine.BattleStartReverse if self.reverse else self.engine.BattleStart)(arg)
        if not start.battlePtr:
            raise EngineError(f"deck error: player {start.errorPlayer}, type {start.errorType}")
        self._ptr = start.battlePtr
        self._refresh()

    def _refresh(self) -> None:
        sd = self.engine.GetBattleData(self._ptr)
        self.obs = json.loads(sd.json)
        self.search_input = ctypes.string_at(sd.data, sd.count)

    @property
    def to_move(self) -> int:
        return self.obs["current"]["yourIndex"]

    @property
    def result(self) -> int:
        """-1 while running, 0/1 for the winning seat, 2 for a draw."""
        return self.obs["current"]["result"]

    @property
    def done(self) -> bool:
        return self.result >= 0

    def select(self, choice: list[int]) -> dict:
        arg = (ctypes.c_int * len(choice))(*choice)
        err = self.engine.Select(self._ptr, arg, len(choice))
        if err != 0:
            raise EngineError(f"Select({choice}) failed with code {err}")
        self._refresh()
        return self.obs

    def current_frame(self) -> dict:
        """The full-information frame of the decision now pending (the last frame of
        `replay()`), without parsing the whole history."""
        s = self.engine.VisualizeData(self._ptr).decode()
        frame, _ = json.JSONDecoder().raw_decode(s, s.rfind('{"select"'))
        return frame

    def replay(self) -> list[dict]:
        """Full-information frames for the visualizer / ground-truth labels."""
        return json.loads(self.engine.VisualizeData(self._ptr))

    def close(self) -> None:
        if self._ptr is not None:
            self.engine.BattleFinish(self._ptr)
            self._ptr = None

    def __enter__(self) -> Game:
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def __del__(self) -> None:
        self.close()


def _ints(xs) -> ctypes.Array:
    xs = list(xs)
    return (ctypes.c_int * max(len(xs), 1))(*xs)


class Search:
    """The engine's determinized search, as an agent would use it.

    `begin` takes a game's serialized state (`Game.search_input`, the acting
    player's view) plus a guess for every card that player can't see: its own
    deck order and prizes, and the opponent's deck order, prizes, hand and
    face-down Active (during setup). The engine fills the hidden zones with
    those cards, and the search knows nothing else: what it simulates is the
    guessed world. `step` plays a selection from any stored state and returns
    a new state, so one `begin` can branch into many lines. Each state is
    (search_id, observation), the observation in the usual format for the
    player to act. Coin flips are random (the agent context seeds its RNG
    from std::random_device), unless `manual_coin` makes them selections.
    `clear` frees every stored state; call it between decisions.
    """

    def __init__(self, engine: ctypes.CDLL | None = None):
        self.engine = engine or lib()
        self._ptr = self.engine.AgentStart()

    def _result(self, raw: bytes) -> tuple[int, dict]:
        out = json.loads(raw)
        if out["error"]:
            raise EngineError(f"search error {out['error']}")
        st = out["state"]
        return st["searchId"], st["observation"]

    def begin(self, search_input: bytes, my_deck, my_prize, opp_deck, opp_prize, opp_hand,
              opp_active=(), manual_coin: bool = False) -> tuple[int, dict]:
        e = self.engine
        return self._result(e.SearchBegin(self._ptr, search_input, len(search_input), _ints(my_deck), _ints(my_prize),
                                          _ints(opp_deck), _ints(opp_prize), _ints(opp_hand), _ints(opp_active),
                                          int(manual_coin)))

    def step(self, search_id: int, choice: list[int]) -> tuple[int, dict]:
        return self._result(self.engine.SearchStep(self._ptr, search_id, _ints(choice), len(choice)))

    def release(self, search_id: int) -> None:
        self.engine.SearchRelease(self._ptr, search_id)

    def clear(self) -> None:
        self.engine.SearchEnd(self._ptr)

    def close(self) -> None:
        if self._ptr is not None:
            self.engine.SearchEnd(self._ptr)
            self.engine.BattleFinish(self._ptr)
            self._ptr = None

    def __enter__(self) -> Search:
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def __del__(self) -> None:
        self.close()
