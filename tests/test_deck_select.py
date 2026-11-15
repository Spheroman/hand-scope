import os
import subprocess
import sys

import pytest


def _run(code: str, deck: str) -> subprocess.CompletedProcess:
    env = dict(os.environ, HAND_SCOPE_DECK=deck)
    return subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True)


def test_the_deck_sets_the_vocabulary_belief_targets_and_baselines():
    out = _run("from hand_scope.rl import belief as B, features as F; from hand_scope.decks import ABSOL_DECK;"
               "from hand_scope.rl.train import default_eval_opponents as d;"
               "assert F.CARD_IDS == tuple(sorted(set(ABSOL_DECK))) and B.N_BELIEF == 2 * len(F.CARD_IDS);"
               "print(len(F.CARD_IDS), d())", "absol")
    assert out.returncode == 0, out.stderr
    assert out.stdout.split()[0] == "26" and "heuristic_absol" in out.stdout


def test_unknown_deck_is_rejected():
    assert _run("import hand_scope.decks", "nope").returncode != 0


@pytest.mark.skipif(not os.path.exists("results/arm1-ptr-s0/final.pt"), reason="no Dragapult checkpoint")
def test_a_checkpoint_from_another_deck_is_refused():
    out = _run("from hand_scope.rl import model as M; M.load('results/arm1-ptr-s0/final.pt')", "absol")
    assert out.returncode != 0 and "HAND_SCOPE_DECK" in out.stderr
