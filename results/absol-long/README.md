# Absol mirror: longer training (2000 → 20,000 iterations)

Follow-up to `results/absol-phase1/`. At 2000 iterations no PPO arm used the opponent's hand, even arm 5,
which is given the true hand. These runs take arms 1, 3 and 5 to 20k on five seeds (seed 0 continues the 2000-iteration runs; seeds 1–4
start from scratch), and arm 4 to 10k on seed 1. Training is finished. **The summary is "Five seeds at 20k" below;**
the other sections record what was measured on the way.
All games are seeded and seat-alternated, greedy play, with 2000 games per pairing unless noted (± about 2.2
points).

## Seed 0: arms at matched iterations (`matrix_it*.txt`, `checks_it8000.txt`, `checks_it10000.txt`)

| pairing (row arm's win rate) | 2000 | 4000 | 6000 | 8000 | 10,000 |
|---|---|---|---|---|---|
| arm 5 (true hand) vs arm 1 (no belief) | 50.5% (1000) | **59.1%** | 47.7% | **57.0%** | **58.8%** |
| arm 5 vs arm 3 (belief net) | 43.5% (1000) | 51.8% | 56.4% | **59.2%** | **61.0%** |
| arm 3 vs arm 1 | 50.7% (1000) | 52.1% | 50.9% | 51.9% | 47.8% |

- **Arm 5 overtakes arm 3 steadily.** Against arm 1 it swings from checkpoint to checkpoint, averaging about 55% from 4000 on.
- **Arm 3 stays level with arm 1.**
- **Single checkpoints of a single seed swing by ±10 points**, so read trends across checkpoints, not one snapshot.
- **The heuristic can't separate them.** Against `heuristic_absol`, all three score 78–84% from 4000 on.

### Is arm 5 still improving? (`arm5_6000_checks.txt`)

| pairing | win rate |
|---|---|
| arm 5 at 4000 vs at 2000 | 65.6% |
| arm 5 at 6000 vs at 4000 | 63.8% |
| arm 3 at 6000 vs at 4000 | 60.2% |

Every run is still improving at 6000, so none has converged.

### Arm 5's reliance on the true hand (`probe_oracle.py`, against itself)

| input replaced by | moves changed at 2000 / 4000 / 6000 / 8000 | win rate at 2000 / 4000 / 6000 / 8000 |
|---|---|---|
| the facts' average (no information) | 1.3 / 4.0 / 6.2 / **7.3%** | 49.6 / 49.7 / 43.7 / **44.3%** |
| another position's facts | 1.6 / 4.8 / 7.6 / **9.4%** | 49.5 / 47.1 / 43.5 / **40.6%** |
| card counter with memory | 0.8 / 2.0 / 3.3 / 4.6% | 49.5 / 50.0 / 49.0 / 47.8% |

Reliance grows steadily with training. Misinformation costs 9.4 points at 8000, and the public-information
counter now leaves a 2.2-point gap.

## Arm 3 at 6000 (`arm3_probes_6000.txt`)

| arm 3's belief replaced by | vs the unchanged arm 3 | vs arm 1 at 6000 |
|---|---|---|
| unchanged | 50.0% | 51.3% |
| average prediction | 49.2% | 50.7% |
| card counter | 50.0% | — |
| **the true facts** | 50.8% | **49.6%** |
| another position's prediction | 48.9% | — |

Arm 3's policy relies on its belief by at most about 1 point, and even the true hand doesn't help it against
arm 1.

## Does arm 1 learn the hand implicitly? (`belief_probe_6000.json`)

Probing classifiers from each model's hidden state to the 52 hand and prize facts. 70,634 positions from
arm 1 vs arm 3 games at 6000; the test set is 30% of the games. BCE, lower is better:

| source | BCE |
|---|---|
| base rate | 0.416 |
| arm 1 at 2000 (MLP probe) | 0.387 |
| arm 1 at 6000 (MLP probe) | **0.387** |
| card counter, no memory | 0.374 |
| arm 3's hidden state | 0.379 |
| card counter with memory | 0.331 |
| **arm 3's own belief prediction** | **0.326** |
| arm 5's hidden state (has the true hand) | 0.244 |

- **Arm 1 carries a little hand information.** It's worse than a memoryless counter, and doesn't grow with training.
- **Arm 3's belief net is the best predictor**, yet its policy barely uses it.

## Seed 0 at 10,000 (`checks_it10000.txt`)

The final checkpoint.
- **The oracle advantage holds:** arm 5 beats arm 1 58.8% and arm 3 61.0%.
- **Reliance has levelled off:** an uninformative input costs it 6.5 points (7.4% of moves change), misinformation 10.4, and the counter 2.8.
- **Without the oracle it still beats arm 1:**
  - with the card counter, **55.2%** (53.1–57.4);
  - with arm 3's belief net, **54.6%** (52.5–56.8);
  - with no information, 49.4%;
  - the oracle itself scores 58.7%.

## Beyond 10k: arm 5 vs arm 1 at 14,000 and 16,000 (`checks_it14000.txt`, `checks_s1_it14000.txt`, `checks_it16000_arm15.txt`)

Arms 1, 3 and 5 of both seeds are training on toward 20k. The arm 3 runs aren't at 14k yet.

| | seed 0, 10k | seed 0, 14k | seed 0, 16k | seed 1, 10k | seed 1, 14k | seed 1, 16k |
|---|---|---|---|---|---|---|
| arm 5 vs arm 1 | 58.8% | **56.1%** (58.2%*) | **54.5%** (56.0%*) | 57.5% (59.3%*) | **59.5%** (58.2%*) | **57.0%** (54.5%*) |
| arm 5 fed the counter, vs arm 1 | 55.2% | 53.4% | 51.2% | 54.8% | 54.6% | 53.1% |
| arm 5 fed no information, vs arm 1 | 49.4% | 48.9% | 45.1% | 48.6% | 50.0% | 47.8% |
| reliance: uninformative input (moves changed) | −6.5 (7.4%) | −7.1 (7.1%) | −7.8 (8.0%) | −6.7 (7.3%) | −7.2 (7.5%) | −5.5 (7.7%) |
| reliance: another position's facts | −10.4 (9.7%) | −8.1 (9.1%) | −9.5 (8.8%) | −10.4 (9.1%) | −8.7 (9.1%) | −8.3 (9.0%) |
| reliance: counter | −2.8 (5.2%) | −3.3 (4.9%) | −3.0 (4.7%) | −3.4 (4.7%) | −3.4 (4.6%) | −3.4 (4.9%) |

\* the probe's own game set.

- **Seed 0 with arm 3 at 14k (`checks_it14000_all.txt`):** arm 5 beats arm 1 56.1% but arm 3 only 52.8%. For the first time, arm 3 beats arm 1 (**54.9%**, 52.7–57.0). Arm 5 fed arm 3's belief net beats arm 1 54.4%.
- **Seed 1 at 14k replicates it, more strongly (`checks_s1_it14000_all.txt`):** arm 3 beats arm 1 **62.4%** (60.3–64.5) and even beats arm 5, **53.9%**. Arm 5 beats arm 1 59.4%, and 56.1% when fed arm 3's belief net. Mean vs the other arms: arm 3 58.1%, arm 5 52.8%, arm 1 39.1%.
- **So after 10k, the learned-belief arm starts to pull ahead in both seeds**, having been level or behind through 10k.

### Arm 3 now relies on its belief (`arm3_probes_14000.txt`)

Arm 3's belief input replaced, at 14k (`probe.py`). Win rates; moves changed in brackets.

| arm 3's belief replaced by | vs unchanged arm 3, seed 0 | vs unchanged arm 3, seed 1 | vs arm 1, seed 0 | vs arm 1, seed 1 |
|---|---|---|---|---|
| unchanged | 50.0% | 50.0% | 56.5% | 64.2% |
| average prediction (no information) | 46.6% (5.3%) | **38.2%** (6.5%) | **50.3%** | **44.1%** |
| another position's prediction | 43.8% (7.2%) | **36.4%** (8.4%) | | |
| card counter | 48.5% (2.0%) | 49.6% (2.0%) | | |
| the true facts | 51.2% (3.7%) | 50.1% (4.3%) | 57.6% | 63.6% |

- **At 6000 arm 3 ignored its belief** (every replacement cost ≤1.1 points). **At 14k it depends on it:** an uninformative input costs 3.4 points (seed 0) and 11.8 points (seed 1), misinformation 6.2 and 13.6.
- **Arm 3's lead over arm 1 is all belief.** Without its belief it is level with arm 1 (seed 0, 50.3%) or behind it (seed 1, 44.1%).
- **The true hand adds nothing over its own belief** (+1.2 / +0.1; against arm 1 +1.1 / −0.6). The policy gets as much from its prediction as from the truth.
- **The card counter is a near-perfect substitute** (−1.5 / −0.4). That fits: the counter and the belief net carry mostly the same, public, information.
- **Seed 1 relies on it more than arm 5 relies on the oracle** at 14k (−11.8 against −7.2 for an uninformative input).
- **Seed 0 at 16k (`checks_it16000_arm3.txt`): the edge shrinks.** Arm 3 vs arm 1 is 52.9% (51.1% on the probe's game set), down from 54.9 / 56.5% at 14k. Arm 5 beats arm 3 55.1%. Arm 3's reliance is unchanged: blanking the belief costs 3.0 points, misinformation 5.8. So seed 0's 14k lead was at least partly a good checkpoint; seed 1 at 16k is the check.
- **Seed 1 at 16k (`checks_s1_it16000_arm3.txt`): the lead grows.** Arm 3 beats arm 1 **66.6%** (67.2% on the probe's game set) and arm 5 **60.7%**. Mean vs the other arms: arm 3 63.7%, arm 5 48.2%, arm 1 38.1%.
  - With its belief blanked, it falls to **41.3%** against arm 1: a 26-point swing.
  - Against itself, blanking costs 7.8 points and misinformation 9.5.
  - The true hand still adds nothing (−0.5 / −1.2), and the counter substitutes perfectly (+0.1).
- **Seed 0 at 20k (`checks_it20000_arm3.txt`): arm 1 leads everything.** Arm 1 beats arm 3 **59.9%** and arm 5 58.7%; arm 5 beats arm 3 53.8%. Mean vs the other arms: arm 1 59.3%, arm 5 47.6%, arm 3 43.1%. Arm 3 still leans on its belief a little (blanking it costs 2.2 points, misinformation 3.6), and the true hand adds nothing (−1.0).
- **Seed 1 at 20k (`checks_s1_it20000_arm3.txt`): arm 3 dominates.** Arm 3 beats arm 1 **70.9%** and arm 5 **72.5%**; arm 1 beats arm 5 54.1%. Mean vs the other arms: arm 3 71.7%, arm 1 41.6%, arm 5 36.7%.
  - With its belief blanked it still beats arm 1 56.1% (from 71.3% on the probe's game set), so about 15 points of its edge is the belief and the rest is a stronger policy.
  - Against itself, blanking costs 4.4 points and misinformation 5.6; the true hand adds nothing (−1.3) and the counter substitutes (+0.6).
- **Seed 1's arm 3 is strong against every seed, not just its own (`cross_seed_arm3s1_20k.txt`).** Against the other seeds' 20k checkpoints: arm 1 71.9% (seed 0) and 75.8% (seed 2); arm 5 69.8% (seed 0) and 69.2% (seed 2); seed 0's arm 3 72.0%. The same-seed numbers repeat (arm 1 70.9%, arm 5 72.5%). So its edge isn't an exploit of opponents it trained against.
- **At 20k the two seeds' arm 3 runs are far apart:** seed 0's is last of the three arms (43.1% mean), seed 1's is first (71.7%). The oracle arm 5 is behind arm 1 in both. Seed 2 (training) is the tiebreak for arm 3.
- **The two seeds now differ:** seed 1's arm 3 is far ahead of both arms on the strength of its belief; seed 0's is a little ahead of arm 1 and behind arm 5. In both, the policy relies on the belief (3–8 points), which it didn't at 6000.
- **Seed 1 at 20k (`checks_s1_it20000_arm15.txt`): the oracle edge is gone.** Arm 1 now beats arm 5 **54.1%** (52.0–56.3; 52.6% on the probe's game set). Fed the counter, arm 5 wins 45.2%, and with no information 40.6%. Arm 5 still relies on the hand as much as before: an uninformative input costs 5.5 points, misinformation 7.8 (7.8% / 9.2% of moves change). Arm 5 still beats the heuristic more often than arm 1 does (87.3% vs 84.0%), so it hasn't simply got weaker; which side moved:
  - **arm 1 jumped from 16k to 20k:** its 20k checkpoint beats its 16k one **62.9%**, and beats arm 5 at 16k 58.1% (`checks_s1_16k_vs_20k.txt`);
  - **arm 5 improved less:** 20k beats 16k 55.4%.

  So arm 1 caught up with a large late improvement; arm 5 didn't get worse. One seed; seed 0 at 20k is the check.
- **Seed 0 at 20k replicates it, more strongly (`checks_it20000_arm15.txt`):** arm 1 beats arm 5 **58.7%** (56.5–60.8; 61.3% on the probe's game set).
  - Arm 1 jumped again: 20k beats 16k 61.0%. Arm 5 improved less: 20k beats 16k 55.8%.
  - Arm 5 still relies on the hand: an uninformative input costs 7.9 points, misinformation 9.6.
  - Fed the counter it does as well as with the oracle against arm 1 (39.4% vs 38.7%); with no information, 34.9%.
- **So in both seeds the oracle's head-to-head lead, present from about 4k to 16k, is gone by 20k.** The no-belief arm 1 keeps improving late (it beats its own 16k checkpoint 61–63%), and catches and passes the oracle arm. Against the heuristic, arm 5 still scores higher (86.8–87.3% vs 84.0%).
- **The oracle edge is steady or slowly shrinking:** arm 5 is 6–9 points ahead of arm 1 at 14k, and 4.5–7 at 16k (54.5–57%).
- **At 16k arm 5 without information is slightly below arm 1** (45–48%), so its network is now a little more specialised to having the hand.
- **Arm 5's reliance on the hand has levelled off** at about 7% of moves.
- **Arm 1 hasn't caught up.** It gets no implicit hand knowledge from 40% more training.

## Arm 5's policy without the oracle (`arm5_with_arm3_belief.txt`, iteration 8000)

| arm 5's hand input | vs arm 1 | vs the unchanged arm 5 |
|---|---|---|
| true facts (needs the oracle) | 55.2% | 50.0% |
| **card counter** (public information only) | **53.9%** (51.8–56.1) | 47.8% |
| **arm 3's belief net** | **52.3%** (50.1–54.5) | 47.2% |
| average (no information) | 47.4% | 44.3% |

- **A policy trained with the true hand, deployed with a public estimate, beats the baseline** by 2–4 points: "train with privileged information, play with a belief".
- **Without information it loses**, so its edge is the information, not general strength.
- **Arm 3's belief and the counter are equally useful to it**, although arm 3 predicts slightly better.

## Where the hand changes arm 5's move (`hand_matters_examples.json`, `scripts/analysis/hand_matters.py`)

At 3,220 of arm 5's decisions (48 games against arm 1, both at 8000), its move was computed with the true
hand and with no information. They differ at 9.6% (8.2% over 400 games). At those positions, arm 3's belief
recovers the true-hand move 66% of the time and the counter 67%.

Most of those positions turn on revealed cards, which both estimates know. One example:

- **The position:** the opponent holds Boss's Orders ×2, Jumbo Ice Cream and Pecharunt ex, all revealed earlier.
- **With the hand known:** arm 5 plays Xerosic's Machinations, then Claw of Darkness.
- **With no information:** it ends its turn.

The rest need truly hidden cards: on turn 1, only the oracle plays Team Rocket's Watchtower. Occasionally the
counter's exact memory beats arm 3's learned guess: a revealed Lisia's Appeal that arm 3's net had forgotten.


### At 10k, five seeds (`hand_matters_s{0..4}_it10000.txt`)

Same probe with each seed's arm 5, arm 1 and arm 3 at 10k, 400 games per seed (`A5=... A1=... A3=...`):

| seed | arm 5 decisions | hand changes the move | arm 3's belief recovers it | counter recovers it |
|---|---|---|---|---|
| 0 | 27,447 | 11.3% | 75.8% | 71.9% |
| 1 | 26,733 | 10.4% | 73.0% | 74.0% |
| 2 | 24,313 | 10.4% | 76.6% | 77.0% |
| 3 | 26,205 | 11.2% | 77.6% | 75.1% |
| 4 | 25,871 | 8.3% | 71.8% | 72.4% |
| **mean** | | **10.3%** | **75.0%** | **74.1%** |

- **About one decision in ten depends on the hand**, and both public estimates recover the true-hand move about
  three times in four there. The misses are about 2.5% of all decisions.
- Seed 2 may be partly affected by the `--seed 0` resume default (see the seed caveat).
- **The 8000 numbers above do not reproduce with the current code.** Rerunning the same checkpoints (identical
  files) on the same 48 games gives the same 3,220 decisions, but the hand changes the move at 10.2% (not 9.6%)
  and the estimates recover it 72.9% / 71.7% (not 66% / 67%). Over 400 games: 9.3% and 72.8% / 73.1%
  (`hand_matters_s0_it8000_rerun.txt`). The cause is not found (the script is unchanged; possibly the engine build).
  Use the 10k table.
## Seed 1 at 2000 (`matrix_s1_it2000.txt`)

| pairing | win rate |
|---|---|
| arm 1 vs arm 3 | 52.6% |
| arm 1 vs arm 4 | 54.9% |
| arm 1 vs arm 5 | 52.3% |
| arm 3 vs arm 4 | 50.8% |
| arm 3 vs arm 5 | 50.7% |
| arm 4 vs arm 5 | 46.0% |

- **No belief arm beats arm 1 at 2000,** as in seed 0.
- **Against `heuristic_absol`, the belief arms again score higher than arm 1:** 70–74% vs 67.5%. That replicates seed 0's pattern.
- **Seed 1's later checkpoints decide whether arm 5's long-training edge replicates.** They do (next section).

## Seed 1, 4000 → 10,000 (`checks_s1_it*.txt`, `checks_s1_it8000_arm3.txt`)

| pairing (row arm's win rate) | 4000 | 6000 | 8000 | 10,000 |
|---|---|---|---|---|
| arm 5 vs arm 1 | 53.5% | 55.6% | 53.5% | **57.5%** |
| arm 5 vs arm 3 | 52.0% | 58.0% | **60.0%** | **57.1%** |
| arm 3 vs arm 1 | 49.4% | 44.0% | 42.6% | 51.1% |
| arm 4 (counter) vs arm 1 | | | | 47.1% |
| arm 5 vs arm 4 | | | | **64.1%** |

Arm 5's reliance on the true hand (`probe_oracle.py` against itself; points lost, moves changed):

| input replaced by | 6000 | 8000 | 10,000 | seed 0 at 10,000 |
|---|---|---|---|---|
| the facts' average | −3.9 (5.2%) | −5.6 (7.1%) | **−6.7 (7.3%)** | −6.5 (7.4%) |
| another position's facts | −5.0 (6.3%) | −7.5 (8.3%) | **−10.4 (9.1%)** | −10.4 (9.7%) |
| card counter | −1.6 (3.1%) | −3.2 (4.4%) | **−3.4 (4.7%)** | −2.8 (5.2%) |

Arm 5 at 10,000 against arm 1 at 10,000, by arm 5's hand input (seed 1; arm 3's belief net taken at 8000):

| arm 5's input | seed 1 | seed 0 |
|---|---|---|
| true facts (oracle) | 59.3% (57.1–61.4) | 58.7% |
| arm 3's belief net | **56.1%** (54.0–58.3); 54.9% with arm 3 at 10k | 54.6% |
| card counter | **54.8%** (52.6–57.0) | 55.2% |
| average (no information) | 48.6% | 49.4% |

- **Seed 1 replicates seed 0 at 10k almost number for number.** Arm 5 beats arm 1 by 7–9 points with the oracle, and by 5–6 points deployed with a public estimate (counter or arm 3's net).
- **Without hand information it is level with arm 1**, so the edge is the information, not general strength.
- **Seed 1's arm 3 fell behind arm 1** (44% at 6000, 43% at 8000) but is level again at 10k (51.1%), as in seed 0.
- **Arm 4 (the counter as input, `checks_s1_it10000_all.txt`) doesn't beat arm 1 either** (47.1%), and arm 5 beats it 64%. All four arms score 80–84% against the heuristic.
- **Across all four seed 1 arms at 10k, only arm 5 is ahead:** mean win rate against the other arms 59.6%, against 44–48% for the rest.
- **The seed 1 curve is smoother than seed 0's** (no 6000 dip). The 4000–8000 numbers are 53–56%, so the 10k gap is the largest.

## Seed 2 (training, `checks_s2_it*.txt`)

| | 8000 | 10,000 | 16,000 |
|---|---|---|---|
| arm 5 vs arm 1 | 51.4% (49.2–53.5) | **61.4%** (59.2–63.5) | 51.9% (49.7–54.1) |
| arm 3 vs arm 1 | 54.6% | **59.9%** | |
| arm 5 vs arm 3 | 60.2% | 56.8% | |
| arm 5 fed the counter / arm 3's belief / nothing, vs arm 1 | | 59.5 / 58.9 / 54.1% | 49.1 / — / 46.7% |
| arm 5's reliance: uninformative input (moves changed) | −7.1 (6.1%) | −4.8 (6.1%) | −3.3 (5.8%) |
| another position's facts | −8.5 (8.0%) | −9.4 (8.7%) | −6.3 (7.9%) |
| counter | −1.1 (3.6%) | −1.4 (4.0%) | −1.2 (3.9%) |
| arm 3's reliance on its belief (blanked / shuffled) | −1.0 / −3.1 | −0.5 / −1.4 | |

- **At 8k seed 2's arm 5 relies on the hand as much as seeds 0 and 1 did**, but its head-to-head lead over arm 1 is small (51.4%, within noise; seeds 0 / 1 had 57.0 / 53.5%).
- **Seed 2 at 20k (`checks_s2_it20000_arm15.txt`): no reversal.** Arm 5 beats arm 1 **53.2%** (51.0–55.4; 55.5% on the probe's game set), and fed the counter 54.0%; with no information 45.9%. Both arms improved 16k -> 20k by similar amounts (arm 1's 20k beats its 16k 60.8%, arm 5's 57.8%). Arm 5 still relies on the hand (uninformative input −6.4, misinformation −6.9).
- **So at 20k the oracle arm is behind arm 1 in seeds 0 and 1 (41.3%, 45.9%) and ahead in seed 2 (53.2%).** Averaged over the three seeds it is about level (46.8%); the mid-training lead (all three seeds, 10k) does not reliably survive to 20k.
- **Seed 2 at 20k (`checks_s2_it20000_arm3.txt`):** arm 3 beats arm 1 55.8% and loses to arm 5 44.9%; arm 5 beats arm 1 53.2%. Blanking arm 3's belief costs 1.9 points vs itself but takes it from 56.8% to 49.3% vs arm 1: its whole edge over arm 1 is the belief. The true hand adds +1.1 / +2.2. Seed 1's arm 3 beats seed 2's 76.0%.

### All three seeds at 20k

| | seed 0 | seed 1 | seed 2 |
|---|---|---|---|
| arm 3 vs arm 1 | 40.1% | **70.9%** | 55.8% |
| arm 5 vs arm 1 | 41.3% | 45.9% | 53.2% |
| arm 3 vs arm 5 | 46.2% | **72.5%** | 44.9% |
| arm 3's edge over arm 1 that is its belief (with belief - blanked, vs arm 1) | 2.3 | 15.2 | 7.5 |
| mean vs the other two arms | arm 1 59.3%, arm 5 47.6%, arm 3 43.1% | arm 3 71.7%, arm 1 41.6%, arm 5 36.7% | arm 5 54.2%, arm 3 50.3%, arm 1 45.5% |

- **Arm 3 beats arm 1 in two of three seeds** (seed 1 by a lot, seed 2 modestly); arm 5 beats arm 1 in one. Averaged over seeds: arm 3 vs arm 1 55.6%, arm 5 vs arm 1 46.8%.
- **Where arm 3 is ahead, its belief is the reason** (blanked, it is level with or behind arm 1), and the true hand adds nothing over its own prediction.
- **Seed 1's arm 3 is an outlier**: it beats every other 20k policy, including seed 2's arm 3 (76.0%).

- **Seed 2 at 16k (`checks_s2_it16000_arm3.txt`): arm 3 still leads, by about as much as at 14k.** Arm 3 beats arm 1 57.0% (56.6% on the probe's game set); arm 5 vs arm 3 52.1%, arm 5 vs arm 1 51.9%. Blanking arm 3's belief costs 4.1 points vs itself and 5.3 vs arm 1; the true hand adds +2.1 / +1.8, the counter −0.4.
- **Seed 2 at 14k (`checks_s2_it14000_arm3.txt`): arm 3 now relies on its belief, as seeds 0 and 1 did at 14k.** Arm 3 beats arm 1 56.9% (58.2% on the probe's game set); blanking its belief costs 3.4 points (vs itself) and 3.7 (vs arm 1), misinformation 4.4. The true hand adds nothing (+0.8), the counter substitutes (+0.2). Arm 5 is level with arm 1 (49.8%) and arm 3 (53.3%).
- **Seed 2 at 16k (`checks_s2_it16000.txt`): the lead is already almost gone** (51.9%, from 61.4% at 10k). Arm 1 again improves late: its 20k checkpoint beats its 16k one 60.8%, and is level with arm 5 at 16k (50.5%).
- **Seed 2 at 10k (`checks_s2_it10000.txt`) replicates the 10k oracle edge of seeds 0 and 1** (58.8 / 57.5%): arm 5 beats arm 1 61.4%, and fed the counter or arm 3's belief instead of the oracle it still wins 59.5 / 58.9%. Arm 3 also beats arm 1 (59.9%), though its belief barely matters yet.
- **Seed 2's three arms at 8k (`checks_s2_it8000_arm3.txt`):** arm 3 beats arm 1 54.6% and loses to arm 5 39.8%. Mean vs the other arms: arm 5 55.8%, arm 3 47.2%, arm 1 47.0%. Arm 3's belief barely matters yet (blanking it costs 1.0 point, misinformation 3.1), as in seeds 0 and 1 before 10k.

## The value head is optimistic (`value_calibration.txt`, `move_values_arm3s1.txt`)

**Move values.** `scripts/analysis/move_values.py` gives each main-phase move's change in the value head's win estimate (seed 1 arm 3 at 20k, 400 self-play games).
- **Within a turn**, the moves that shift the estimate most move damage or the Active Pokémon:
  - Energy Switch (6.5 points on average);
  - Boss's Orders (5.3);
  - Adrena-Brain (4.8);
  - Lisia's Appeal (4.7).
- **Search cards and benching Pokémon** move it 1.5–3 points.
- **Every move that hands control to the opponent looks costly:** ending the turn averages −11.6 points.

**Each move measured from the mover's side only** (`MOVE_VALUES_SAME_PLAYER=1`, `move_values_same_player_arm3s1.txt`). Each "after" value is read at the mover's own next decision, so the optimism cancels. With that:
- The turn-handover offset disappears: ending the turn averages −2.0 points, Xerosic +2.1 (it was −16.3).
- Average changes are all near zero. A self-consistent value head already expects the move its policy plays, so the mean change mostly measures bias, not how good a move is.
- The informative number is the typical size of the change, which shows how much a move decides the game:
  - attacks: Pecharunt ex 18.9 points, Mega Absol ex 10.0, Mega Audino ex 8.7 (these include the opponent's next turn);
  - within a turn: Energy Switch 6.5, Boss's Orders 5.3, Adrena-Brain 4.8;
  - search cards, energy and benching Pokémon: 1.3–3 points.

**Why: the value head is optimistic.** `scripts/analysis/value_calibration.py` plays 300 self-play games per checkpoint and compares the value head's estimates with the outcomes.

| seed 1 at 20k | mean estimate | actual | both players' first estimates, added up |
|---|---|---|---|
| arm 3 | 56.4% | 48.6% | **129.9%** |
| arm 1 | 56.1% | 49.9% | **118.8%** |

- **Each player overrates its own chances**, most in the opening (arm 3, turns 1–4: estimate 65.9%, actual 49.7%) and in the 40–80% range (by 8–12 points).
- **It's calibrated near the ends** (estimates above 80% or below 10%).
- **The likely cause is training against the opponent pool.** The learner beats the pool about 62% of the time (`wr pool` in the training log), so its value head learns that the player it evaluates for is usually favoured. Two such players add up to about 124%, in line with the measured 119–130%.
- **For analysis**, compare value changes only between positions where the same player acts, or measure against playouts. Its absolute win estimates are biased upwards.

## Same public input, different training: arm 5 with the counter vs arm 4 (`checks_s1_it10000_arm5_vs_arm4.txt`)

Seed 1 at 10k, 6000 games per row. Arm 4 trained and plays with the card counter; arm 5 trained with the true hand.

| arm 5 is fed | arm 5 vs arm 4 |
|---|---|
| card counter (the same public input as arm 4) | **60.1%** [58.9, 61.4] |
| true hand | 63.4% [62.2, 64.6] |
| nothing (a constant) | 57.1% [55.9, 58.4] |

- **On equal public information, the policy trained with the true hand wins.** The counter alone doesn't explain arm 5's results.
- **Most of that lead isn't use of the counter:** arm 5 wins 57.1% with no information, and the counter adds 3.0 points. Arm 4 is a weak policy on this seed (47.1% vs arm 1).
- **One seed only.** Arm 4 wasn't trained on other Absol seeds, and seeds vary a lot.

## Seeds 3 and 4, and the five-seed results

### Five seeds at 20k: arm 3 and arm 5 vs arm 1

| at 20k, vs arm 1 | seed 0 | seed 1 | seed 2 | seed 3 | seed 4 | mean |
|---|---|---|---|---|---|---|
| **arm 3 (own belief)** | 40.1% | 70.9% | 55.8% | 66.7% | 48.9% | **56.5%** |
| arm 3, constant belief | 37.9% | 56.1% | 49.3% | 64.5% | 47.0% | 51.0% |
| what the belief is worth (points) | 2.3 | 15.2 | 7.5 | 2.2 | 1.9 | 5.8 |
| **arm 5 (oracle)** | 41.3% | 45.9% | 53.2% | 69.2% | 59.8% | **53.9%** |
| arm 5 fed the counter | 39.4% | 45.2% | 54.0% | 68.4% | 57.6% | 52.9% |
| arm 5 fed nothing | 34.9% | 40.6% | 45.9% | 67.8% | 55.5% | 48.9% |
| what the oracle is worth (points) | 6.4 | 5.3 | 7.3 | 1.4 | 4.3 | 4.9 |

"Worth" is the drop when the input is replaced by a constant. For arm 3 it comes from the probe's own game set, so it can differ slightly from the first two rows.

- **Arm 3 beats arm 1 in three of five seeds, and so does arm 5.** Neither result is consistent.
- **The spread between seeds is about 30 points for either arm.** That is larger than the input's worth within a seed: 1.9–15.2 points for arm 3, 1.4–7.3 for arm 5. Five seeds can't separate the arms at 20k.
- **Blanking the input lowers the win rate in every seed, for both arms,** though by only about 2 points or less in seed 3 (both arms) and seed 4 (arm 3), which is within one probe's error.
- **The clearest result is at 10k:** arm 5 beat arm 1 in all five seeds (mean 59.5%).

### All five seeds at 10k (`checks_s3_it10000.txt`, `checks_s4_it10000.txt`)

| at 10k | seed 0 | seed 1 | seed 2 | seed 3 | seed 4 | **mean** |
|---|---|---|---|---|---|---|
| arm 5 vs arm 1 | 58.8% | 57.5% | 61.4% | 58.6% | 61.4% | **59.5%** |
| arm 5 fed the counter, vs arm 1 | 55.2% | 54.8% | 59.5% | 56.8% | 58.3% | **56.9%** |
| arm 5 fed arm 3's belief, vs arm 1 | 54.6% | 56.1% | 58.9% | 57.5% | 58.4% | 57.1% |
| arm 5 fed nothing, vs arm 1 | 49.4% | 48.6% | 54.1% | 51.9% | 50.1% | 50.8% |
| arm 3 vs arm 1 | 47.8% | 51.1% | 59.9% | 57.2% | 59.0% | 55.0% |
| arm 3's reliance on its belief (blanked, vs itself) | — | — | −0.5 | −3.5 | −1.6 | |

- **The 10k oracle lead holds in all five seeds** (57.5–61.4%, mean 59.5%).
- **Most of it survives on public information:** fed the card counter instead of the oracle, arm 5 still beats arm 1 in every seed (mean 56.9%).
- **Fed nothing, it is level with arm 1** (mean 50.8%), so the lead is the information.
- **Arm 3 beats arm 1 at 10k in three of five seeds** (mean 55.0%), mostly before it relies on its belief.

### Seed 3 at 14k (`checks_s3_it14000_arm3.txt`)

- **The arms are closer than in seed 4.**
  - Arm 3 vs arm 1: 51.3%.
  - Arm 5 vs arm 1: 56.0%.
  - Arm 5 vs arm 3: 51.4%.
- **Arm 3 relies on its belief even here** (constant −3.1, shuffled −4.1 vs itself; the oracle adds +1.0).
- **Arm 3's lead over arm 1 grew from 51.3% at 14k to 62.2% at 16k.**

### Seed 4 arm 3 at 20k (`checks_s4_it20000_arm3.txt`)

- **Arm 3 is level with arm 1 at 20k** (48.9%; 50.8% in the matrix). It led 62.2% at 14k and 53.5% at 16k.
- **Its belief is worth about 2 points now** (constant 47.0%, shuffled 46.3%). The oracle doesn't help (48.5%).
- **Arm 5 beats both of them** (59.8% vs arm 1, 57.4% vs arm 3).
- **All three arms improved a lot from 16k to 20k.** Arm 3's 20k checkpoint beats its 16k one 69.0%.

### Seed 3 arm 5 at 20k (`checks_s3_it20000_arm5.txt`)

- **Arm 5 beats arm 1 69.2%,** but the oracle isn't why.
  - Fed nothing useful, it still wins 67.8% (−1.4).
  - Fed the counter: 68.4%.
  - Fed a shuffled hand: 64.2%.
- **At 16k its whole lead came from the oracle; at 20k it is general strength.**
- **Seed 3's arm 1 is the weak one at 20k.**
  - It loses to arm 3 (67.6%) and arm 5 (69.2%).
  - Arm 5 at 20k beats its own 16k checkpoint 70.5%, but its 16k checkpoint vs arm 1 at 20k is only 53.0%.
- **Arm 3 and arm 5 are level at 20k** (49.1% / 50.9%).

### Seed 3 arm 3 at 20k (`checks_s3_it20000_arm3.txt`)

- **Arm 3 beats arm 1 66.7% at 20k** (67.6% in the matrix). That's the second-largest arm 3 margin, after seed 1 (70.9%).
- **It relies on its belief only a little now.**
  - A constant belief: 64.5% (−2.2).
  - A shuffled belief: 64.7%.
  - The oracle: 68.5% (+1.8).
- **Most of its edge over arm 1 is general strength.**
- **Its 20k checkpoint beats its 16k one 68.4%.** Even the 16k checkpoint beats arm 1 at 20k (56.2%).

### Seed 3 arm 5 at 16k (`checks_s3_it16000_arm5.txt`)

- **Arm 5 beats arm 1 56.4% with the oracle.**
  - Fed the counter: 53.8%.
  - Fed nothing useful: 49.0%.
  - Fed a shuffled hand: 47.6%.
- **All of its lead comes from the oracle.**
- **Arm 3 is ahead of it at this point:** 62.2% vs arm 1 at 16k.

### Seed 3 at 16k (`checks_s3_it16000_arm3.txt`)

- **Arm 3 beats arm 1 62.2%.**
- **It relies on its belief, but less than seed 4 does.**
  - A constant belief: 58.8% (−3.4).
  - A shuffled belief: 58.7% (−3.5).
  - The counter: 61.1%.
- **The oracle doesn't help** (60.9%).

### Seed 4 at 16k (`checks_s4_it16000_arm3.txt`)

- **Arm 3 beats arm 1 53.5%, down from 62.2% at 14k.** The probes don't show why: neither arm's 14k checkpoint was played against its own 16k one.
- **Arm 3 still relies on its belief.**
  - A constant belief: 50.2% (−3.3).
  - A shuffled belief: 50.0% (−3.5).
- **The oracle adds +0.5.**

### Seed 4 at 14k (`checks_s4_it14000_arm3.txt`)

- **Arm 3 beats arm 1 62.2%, and arm 5 beats arm 1 63.5%.** Arm 5 beats arm 3 53.7%.
- **Arm 3 relies on its belief.** With a constant belief it falls to 56.5% vs arm 1 (−5.7), and against itself to 46.6%; a shuffled belief costs −4.4.
- **Giving arm 3 the oracle barely helps:** 63.4% vs arm 1 (+1.2), and 51.8% vs itself.

### Seed 4 arms 1 and 5 at 20k (`checks_s4_it20000_arm15.txt`, `matrix_s4_16k_vs_20k.json`)

- **Arm 5 keeps its lead to 20k:** 59.8% vs arm 1 (61.4% at 10k). Fed the counter it wins 57.6%; fed nothing, 55.5%, so part of the edge is general strength.
- **Both arms improved a lot from 16k to 20k:** arm 1's 20k checkpoint beats its 16k one 71.9%, and arm 5's 64.9%.

## Caveats

- **Seeds:** five seeds for arms 1, 3 and 5; arm 4 has seed 1 only, to 10k. Arm 1 seed 0 used 12 workers × 32 games instead of 16 × 24 (the same 384 games per iteration).
- **Game seeds on resumed runs:** `train_many.sh` passed `--seed 0` by default, and an explicit flag overrides the saved config on `--resume`. So seed 1 from 10k to 20k, and parts of seed 2, drew their games from seed 0's base. Their weights, opponent pools and RNG state were separate. Seeds 3 and 4 passed their own `--seed` on every resume.
- **Convergence:** the runs are not converged at 20k.
- **Probe opponents:** the oracle probe plays against the unchanged checkpoint, so it measures reliance, not absolute strength.
