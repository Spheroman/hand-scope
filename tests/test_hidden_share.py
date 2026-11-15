import sys
from pathlib import Path

import pytest

from hand_scope.engine import supports_seed

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "analysis"))


@pytest.mark.skipif(not supports_seed(), reason="needs the source-built engine (set CABT_LIB)")
@pytest.mark.parametrize("name", ["absol", "dragapult"])
def test_counter_claims_hold_against_the_replay(name):
    import hidden_share

    _, acc = hidden_share.play((name, list(range(6))))
    assert acc["games"] == 6 and acc["timeouts"] == 0
    # nothing the card counter names is missing from the true hand or Prizes
    assert acc["unsound"] == 0 and acc["turn_mismatch"] == 0
    n = acc["decision:all:hand_n"]
    assert n > 0 and 0.0 <= acc["decision:all:hand_hidden"] / n <= 1.0
    assert acc["decision:all:hand_known"] <= acc["decision:all:hand_cards"]
    # every known card entered the hand face up
    assert acc["decision:all:hand_known"] == 0 or sum(v for k, v in acc.items() if k.endswith("cards known")) > 0
    # a revealed card is still there when the next turn opens
    if name == "absol" and acc["stale:hand reveal:1:n"]:
        assert acc["stale:hand reveal:1:in"] == acc["stale:hand reveal:1:n"]
