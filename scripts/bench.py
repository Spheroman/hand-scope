"""Throughput of the direct binding vs. the kaggle_environments loop."""

import argparse
import time

from kaggle_environments import make

from hand_scope.agents import random_agent
from hand_scope.decks import SAMPLE_DECK
from hand_scope.play import play_game

p = argparse.ArgumentParser()
p.add_argument("--games", type=int, default=500)
args = p.parse_args()

agents = (random_agent(SAMPLE_DECK, seed=0), random_agent(SAMPLE_DECK, seed=1))
t = time.perf_counter()
for _ in range(args.games):
    play_game(agents, (SAMPLE_DECK, SAMPLE_DECK))
direct = args.games / (time.perf_counter() - t)

n = max(1, args.games // 10)
t = time.perf_counter()
for _ in range(n):
    make("cabt", configuration={"bo": 1}).run(["random", "random"])
kaggle = n / (time.perf_counter() - t)

print(f"direct binding:   {direct:7.1f} games/s")
print(f"kaggle env loop:  {kaggle:7.1f} games/s  ({direct / kaggle:.0f}x slower)")
