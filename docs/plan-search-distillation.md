# Plan: is there hand information worth learning, and can a policy learn it from a search?

*Nov 15, 2026. Drafted after the Absol runs, revised after an advisor review.*

## Where we are

- **PPO self-play shows no measurable benefit from opponent-hand information**, in either mirror.
  - **Dragapult**: arms 1–4 have 3 seeds each, arm 5a 1 seed. Every arm is within seed noise of the arm 1 seeds; arm 4 is consistently about 2 points below.
  - **Absol**: arms 1, 2, 4 and 5 have 1 seed each, at 1000 games per pairing. Arm 3 is still training.
    - Against `heuristic_absol`: 66–75%.
    - Head to head, every pairing with arm 1 is within noise.
    - Arm 5 loses to arm 2 (44.6%) and arm 4 (46.4%).
  - **The oracle arm ignores its input in both mirrors.** A constant, shuffled or counter input changes about 1% of its greedy moves and no win rate.
- **Search improves on the policy, but the hand adds little to the search** (Dragapult only so far).
  - **Search vs the plain policy:** top 3 options plus a paired gate gives +9 points.
  - **True hand vs uniform guesses:** +0.2 points at one ply, +2.0 ± ~2 at two ply (4000 games each, z ≈ 1.8, not significant).
  - **Per decision, over 48 worlds:** the true hand's regret gap is 0.0026 ± 0.0003 value units. Search itself gains about 0.006 at K = 4.
  - **Replicate floor:** two independent 48-world true-hand searches disagree at 26% of positions; true vs uniform disagree at 30%. At K = 4 the true and uniform teachers are no more different than each is from its own repeat (9.4% vs 8.6–9.0%).
  - **Counter and belief guesses** gain about 0.0004 ± 0.0003 over uniform: not distinguishable from zero.
- **Most likely explanation:** in these mirrors there is little hand information to learn. It pays off, if at all, through lookahead, and the belief enters the network only through the global token, which the value head reads directly but the option logits reach only through attention. PPO credit noise is a secondary candidate.

## Phase 1 (Nov 16–19): is there anything to learn on Absol? Go/no-go on Nov 20

**Measure the information on Absol:**
- Port `search_eval.py` and `decision_quality.py` to `HAND_SCOPE_DECK`; both hardcode Dragapult today.
- **Regret gap:** true vs uniform, with a replicate floor (a second true-hand search with other seeds).
- **Win rate:** true vs uniform at one and two ply, over 10k paired games.
- **Pair the deals:** deal the true and uniform teachers the same own-deck worlds. `Guesser.worlds` currently lets them diverge after the first world.

**Cheap diagnostics, in parallel:**
1. **Value-head probe on Absol arm 5:** value error with a constant or shuffled oracle input. If the value head uses the input and the policy doesn't, that points to the architecture.
2. **Next-action prediction:** predict the opponent's next main-phase move from the state, with and without the true facts. Labels are free from self-play logs. No gain means the hand carries no usable signal at the action level.
3. **Option-token variant:** feed the belief into each option token (not only the global token) for one student or one short PPO run.
4. **Standalone belief net:** train one on logged Absol games, without waiting for arm 3.

**Go/no-go on Nov 20.** Stop and write up a bounded null if either:
- the Absol regret gap is not clearly above the replicate floor, or
- the true-vs-uniform win-rate gain is under about 2 points.

## Phase 2 (Nov 20 – Dec 8, only on "go"): offline distillation from a privileged teacher

**Teacher:**
- SearchAgent with the true hand, K ≥ 32 worlds, common random numbers.
- No gate at generation: save the full worlds × options score matrix and derive labels offline.
- One ply or two ply, whichever shows the larger gap over its own floor in Phase 1.
- One fixed teacher policy and value head (arm 1) for every student.
- Validate the teacher's "truth" with full-game playouts on the roughly 400 high-margin positions (as `branch.py` does).

**Labels:** soft targets, a softmax over mean scores weighted by margin, instead of the argmax.

**Students:**
- All start from arm 1's checkpoint with a zero-initialised belief input, and train on the same positions. That way the input is the only difference.
- S1 (none) and S5 (true facts) first.
- Controls:
  - S5 with hands shuffled across positions (extra parameters, no information);
  - S5 trained on the uniform teacher (should gain nothing);
  - a replicate true teacher (the noise floor).
- 3 fine-tune seeds each.
- S3 (counter) and S2 (belief net) only if S5 beats S1.

**Metrics:**
- **Primary:** held-out truth value (regret) of each student's pick, paired S5 − S1, bootstrapped by game. The ceiling is the measured information gap.
- **Secondary:** accuracy on high-margin positions, where the true-hand margin exceeds the replicate noise (about 4.6% of positions have a gap above 0.05).
- **Head to head:** 100k paired games per pairing (about ±0.3 points; plain-policy games are cheap).

## Timeline

| When | Step |
|---|---|
| Nov 16–19 | Phase 1 measurement and diagnostics |
| Nov 20 | Go/no-go |
| Nov 20–27 | Teacher dataset (cluster CPU, about 150–200 core-hours for 5k games) and the distillation trainer |
| Nov 28–Dec 4 | S1, S5, the shuffled and uniform-teacher controls, 3 seeds each |
| Dec 5–8 | Only if S5 > S1: S3, S2, the 100k-game head-to-head, at most one relabelling round |
| Dec 9–14 | Freeze experiments; write up |

**Cut:**
- the expert-iteration loop;
- PPO in the loop;
- running both decks;
- S2 and S3 until S5 beats S1;
- more arm 5b seeds.

## Either outcome is a result

- **"No go":** the bounded null is that in two mirrors, with up to an oracle search, the opponent's hand is worth under X points. Learned beliefs recover none of it, and an oracle-input policy ignores its input.
- **"Go":** distillation tests whether a policy can learn the hand-dependent part of a search's choices when given the right input.
