"""Direct ctypes binding to the cabt engine, bypassing kaggle_environments.

The stock `kaggle_environments.envs.cabt` wrapper keeps one battle in a global
`Battle` class and routes every step through the kaggle env loop. Here each
`Game` owns its own battle pointer, so many games can run in one process and
the per-step cost is one `Select` call plus one JSON decode.

Only the shared library is reused from the installed kaggle-environments
package; set CABT_LIB to point at a different build.

Source builds (scripts/build_engine.sh) also carry native observation exports
(scripts/engine_native.h, `supports_native`): `Game(..., native=True)` then skips
the JSON entirely. It reads the scalars it needs (`info`), and the network's
input arrays come straight from the engine (`Game.encode`, `Game.events`);
`obs` is still there, built only when something reads it.
"""

from __future__ import annotations

import ctypes
import json
import os

# Windows: register MSYS2 runtime DLL directory.
_msys2_dll_handle = None

if os.name == "nt":
    _msys2_runtime = r"C:\msys64\ucrt64\bin"
    if os.path.isdir(_msys2_runtime):
        _msys2_dll_handle = os.add_dll_directory(_msys2_runtime)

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


class Info(ctypes.Structure):
    """The scalars of one observation (engine_native.h `hs::Info`). `select_type` and
    `select_context` are the JSON's values; `log_start`/`log_end` the log entries this
    observation delivered (-1 for log_start when unknown)."""

    _fields_ = [(n, ctypes.c_int) for n in (
        "your_index", "turn", "result", "select_type", "select_context", "min_count", "max_count", "n_options",
        "log_start", "log_end")] + [
        ("deck_count", ctypes.c_int * 2), ("hand_count", ctypes.c_int * 2), ("prize_count", ctypes.c_int * 2),
        ("select_deck", ctypes.c_int), ("active_face_down", ctypes.c_int * 2)]


ZONES = {"hand": 0, "prize": 1, "deck": 2, "discard": 3}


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
        if hasattr(l, "HsVersion"):  # source builds only (scripts/engine_native.h)
            _native_signatures(l)
        _libs[src] = l
    return _libs[src]


def _native_signatures(l: ctypes.CDLL) -> None:
    P, I, LL = ctypes.c_void_p, ctypes.c_int, ctypes.c_longlong
    IntP = ctypes.POINTER(ctypes.c_int)
    InfoP = ctypes.POINTER(Info)
    l.HsVersion.restype = I
    l.HsLayout.argtypes = [IntP, I]
    l.HsEncoderNew.restype = P
    l.HsEncoderNew.argtypes = [IntP, I, IntP, I]
    l.HsEncoderFree.argtypes = [P]
    l.HsObserve.argtypes = [P, I, InfoP]
    l.HsInfo.argtypes = [P, LL, InfoP]
    l.HsEncode.argtypes = [P, P, LL, IntP, I, P]
    l.HsEvents.argtypes = [P, P, LL, I, I, P, P, P, I]
    l.HsZone.argtypes = [P, LL, I, I, IntP, I]
    l.HsPublic.argtypes = [P, LL, I, IntP, I]
    l.HsObsJson.restype = ctypes.c_char_p
    l.HsObsJson.argtypes = [P, I]
    l.HsSearchObsJson.restype = ctypes.c_char_p
    l.HsSearchObsJson.argtypes = [P, LL, I]
    l.HsSearchInput.restype = ctypes.POINTER(ctypes.c_char)
    l.HsSearchInput.argtypes = [P, IntP]
    l.HsSearchBeginNative.restype = LL
    l.HsSearchBeginNative.argtypes = [P, ctypes.c_char_p, I, IntP, IntP, IntP, IntP, IntP, IntP, I, InfoP]
    l.HsSearchStepNative.restype = LL
    l.HsSearchStepNative.argtypes = [P, LL, IntP, I, InfoP]
    if hasattr(l, "HsStreamSet"):
        l.HsStreamSet.restype = None
        l.HsStreamSet.argtypes = [ctypes.c_uint64]
        l.HsStreamTake.restype = ctypes.c_uint64
        l.HsStreamTake.argtypes = []
        l.HsSearchDeviceRand.restype = None
        l.HsSearchDeviceRand.argtypes = [P, I]


class EngineError(RuntimeError):
    pass


def supports_native(engine: ctypes.CDLL | None = None) -> bool:
    """True for source builds with the native observation exports (scripts/engine_native.h)."""
    return hasattr(engine or lib(), "HsVersion")


_zone_buf = (ctypes.c_int * 256)()


def _zone(engine, ptr, sid: int, player: int, zone: str) -> list[int]:
    n = engine.HsZone(ptr, sid, player, ZONES[zone], _zone_buf, len(_zone_buf))
    if n < 0:
        raise EngineError(f"HsZone failed ({n})")
    return _zone_buf[:n]


def _public(engine, ptr, sid: int, player: int) -> list[int]:
    n = engine.HsPublic(ptr, sid, player, _zone_buf, len(_zone_buf))
    if n < 0:
        raise EngineError(f"HsPublic failed ({n})")
    return _zone_buf[:n]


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

    With `native` (a source build with `supports_native`), no JSON is built or
    parsed per step: `info` holds the scalars, `encode`/`events`/`zone`/`public`
    read the engine state directly, and `obs`/`search_input` are built only when
    read (same content as the JSON path). `replay()` then needs `record=True`
    (which builds the visualizer frame every step, as the JSON path does);
    `native=None` picks native when the library supports it.
    """

    deck0: list[int]
    deck1: list[int]
    reverse: bool = False
    engine: ctypes.CDLL | None = field(default=None, repr=False)
    seed: int | None = None
    native: bool | None = False
    record: bool = False
    info: Info = field(init=False, repr=False)
    _obs: dict | None = field(init=False, default=None, repr=False)
    _search_input: bytes | None = field(init=False, default=None, repr=False)
    _ptr: int | None = field(init=False, default=None, repr=False)

    def __post_init__(self) -> None:
        if len(self.deck0) != 60 or len(self.deck1) != 60:
            raise ValueError("decks must contain 60 cards")
        if self.engine is None:
            self.engine = lib()
        if self.native is None:
            self.native = supports_native(self.engine)
        if self.native and not supports_native(self.engine):
            raise EngineError("native observations need the source-built engine: see scripts/build_engine.sh")
        self.info = Info()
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
        if self.native:
            self._obs = self._search_input = None
            self.engine.HsObserve(self._ptr, int(self.record), ctypes.byref(self.info))
            return
        sd = self.engine.GetBattleData(self._ptr)
        self._obs = json.loads(sd.json)
        self._search_input = ctypes.string_at(sd.data, sd.count)
        cur, sel = self._obs["current"], self._obs["select"]
        self.info.your_index, self.info.turn, self.info.result = cur["yourIndex"], cur["turn"], cur["result"]
        self.info.select_type, self.info.min_count, self.info.max_count = sel["type"], sel["minCount"], sel["maxCount"]
        self.info.n_options = len(sel["option"])

    @property
    def obs(self) -> dict:
        """The observation for the player to act (the engine's JSON, parsed)."""
        if self._obs is None:
            self._obs = json.loads(self.engine.HsObsJson(self._ptr, self.info.log_start))
        return self._obs

    @property
    def search_input(self) -> bytes:
        """The serialized state for `Search.begin` (the acting player's view)."""
        if self._search_input is None:
            n = ctypes.c_int()
            p = self.engine.HsSearchInput(self._ptr, ctypes.byref(n))
            self._search_input = ctypes.string_at(p, n.value)
        return self._search_input

    @property
    def to_move(self) -> int:
        return self.info.your_index

    @property
    def result(self) -> int:
        """-1 while running, 0/1 for the winning seat, 2 for a draw."""
        return self.info.result

    def _need_native(self) -> None:
        if not self.native:
            raise EngineError("needs a Game(native=True)")

    def encode(self, picks=(), deck=None, history=None):
        """`features.encode(self.obs, picks, deck, history)`, straight from the engine state."""
        from hand_scope.rl import features as F

        self._need_native()
        return F.native_encoder(self.engine, deck).encode(self._ptr, -1, picks, history)

    def events(self, deck=None):
        """This observation's log entries: (raw [k, EVENT_RAW] int32, num, cat) as `features.native_events`."""
        from hand_scope.rl import features as F

        self._need_native()
        return F.native_encoder(self.engine, deck).events(self._ptr, -1, self.info.log_start, self.info.log_end)

    def zone(self, player: int, zone: str) -> list[int]:
        """Card ids in a zone ("hand", "prize", "deck", "discard"), hidden cards included:
        for training labels and oracles only."""
        self._need_native()
        return _zone(self.engine, self._ptr, -1, player, zone)

    def public(self, player: int) -> list[int]:
        """`player`'s public cards as `belief.public_unseen` counts them (discard, in play, Stadium)."""
        self._need_native()
        return _public(self.engine, self._ptr, -1, player)

    @property
    def done(self) -> bool:
        return self.result >= 0

    def select(self, choice: list[int]) -> dict | None:
        """Play a selection. Returns the next observation (None on a native Game, which
        builds it only when `obs` is read)."""
        arg = (ctypes.c_int * len(choice))(*choice)
        err = self.engine.Select(self._ptr, arg, len(choice))
        if err != 0:
            raise EngineError(f"Select({choice}) failed with code {err}")
        self._refresh()
        return None if self.native else self._obs

    def current_frame(self) -> dict:
        """The full-information frame of the decision now pending (the last frame of
        `replay()`), without parsing the whole history."""
        if self.native and not self.record:
            raise EngineError("current_frame on a native Game needs record=True (or use zone())")
        s = self.engine.VisualizeData(self._ptr).decode()
        frame, _ = json.JSONDecoder().raw_decode(s, s.rfind('{"select"'))
        return frame

    def replay(self) -> list[dict]:
        """Full-information frames for the visualizer / ground-truth labels."""
        if self.native and not self.record:
            raise EngineError("replay on a native Game needs record=True")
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

    The native variants (`supports_native`) skip the JSON: `begin_id`/`step_id`
    return only the new id, `info(id)` the scalars of a state, and `encode`,
    `events`, `zone`, `public` read a stored state directly.
    """

    def __init__(self, engine: ctypes.CDLL | None = None):
        self.engine = engine or lib()
        self._ptr = self.engine.AgentStart()
        self.native = supports_native(self.engine)
        self.last = Info()  # the scalars of the state the last begin_id / step_id made
        self._streamed = False
        self._log_start: dict[int, int] = {}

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

    def begin_id(self, search_input: bytes, my_deck, my_prize, opp_deck, opp_prize, opp_hand,
                 opp_active=(), manual_coin: bool = False) -> int:
        """`begin` without the observation JSON: the new search id (scalars in `self.last`)."""
        sid = self.engine.HsSearchBeginNative(
            self._ptr, search_input, len(search_input), _ints(my_deck), _ints(my_prize), _ints(opp_deck),
            _ints(opp_prize), _ints(opp_hand), _ints(opp_active), int(manual_coin), ctypes.byref(self.last))
        if sid < 0:
            raise EngineError("search begin failed (see `begin` for the engine's error code)")
        self._log_start[sid] = self.last.log_start
        return sid

    def step_id(self, search_id: int, choice: list[int]) -> int:
        """`step` without the observation JSON: the new search id (scalars in `self.last`)."""
        sid = self.engine.HsSearchStepNative(self._ptr, search_id, _ints(choice), len(choice), ctypes.byref(self.last))
        if sid < 0:
            raise EngineError(f"search error {-sid}")
        self._log_start[sid] = self.last.log_start
        return sid

    def step_stream(self, search_id: int, choice: list[int], stream: int) -> tuple[int, int]:
        """`step_id` with the step's random draws (shuffles, coins, random picks) taken from
        `stream`, a 64-bit stream state: returns the new id and the state the draws left."""
        e = self.engine
        if not self._streamed:  # the context's draws go through the stream from now on
            e.HsSearchDeviceRand(self._ptr, 1)
            self._streamed = True
        e.HsStreamSet(stream)
        try:
            sid = self.step_id(search_id, choice)
        finally:
            stream = e.HsStreamTake()
        return sid, stream

    def info(self, search_id: int) -> Info:
        out = Info()
        if self.engine.HsInfo(self._ptr, search_id, ctypes.byref(out)):
            raise EngineError(f"no search state {search_id}")
        out.log_start = self._log_start.get(search_id, -1)
        return out

    def encode(self, search_id: int, picks=(), deck=None, history=None):
        """`features.encode` of the state's observation, straight from the engine."""
        from hand_scope.rl import features as F

        return F.native_encoder(self.engine, deck).encode(self._ptr, search_id, picks, history)

    def events(self, search_id: int, deck=None):
        """The log entries the state's observation delivered (states made by begin_id / step_id)."""
        from hand_scope.rl import features as F

        start = self._log_start.get(search_id)
        if start is None:
            raise EngineError("events need a state made by begin_id / step_id")
        return F.native_encoder(self.engine, deck).events(self._ptr, search_id, start, 1 << 30)

    def obs(self, search_id: int) -> dict:
        """The JSON observation of a state made by begin_id / step_id (as `step` returns it)."""
        raw = self.engine.HsSearchObsJson(self._ptr, search_id, self._log_start.get(search_id, 1 << 30))
        if raw is None:
            raise EngineError(f"no search state {search_id}")
        return json.loads(raw)

    def zone(self, search_id: int, player: int, zone: str) -> list[int]:
        return _zone(self.engine, self._ptr, search_id, player, zone)

    def public(self, search_id: int, player: int) -> list[int]:
        return _public(self.engine, self._ptr, search_id, player)

    def release(self, search_id: int) -> None:
        self.engine.SearchRelease(self._ptr, search_id)
        self._log_start.pop(search_id, None)

    def clear(self) -> None:
        self.engine.SearchEnd(self._ptr)
        self._log_start.clear()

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
