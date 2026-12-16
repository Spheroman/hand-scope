# hand-scope: findings since arm 1

*Source material for a presentation. Nov 15, 2026.
Team: Jack Wen, Yulin Xue, Chongwei Ma. CS 5180, Northeastern (Seattle). Final: Dec 14, 2026.*

## 0. One-slide summary

- **Question.** Does explicitly modelling the opponent's hidden hand and prizes help a self-play PPO agent
  in the Pokémon TCG?
- **Dragapult ex mirror (5 arms, up to 3 seeds): a null.** No belief arm beats the baseline. Even an agent
  handed the opponent's true hand ignores it.
- **Why:** Dragapult has so much card selection that the hand turns over every turn. The opponent's hand
  is worth about 0 points to a one-turn search and at most about 2 to a two-ply search.
- **Mega Absol Box mirror** (picked for little card selection and hand reveals):
  - **The hand is worth a lot.** A search that knows it wins **+5.4 ± 1.0 points** more. Knowing it lifts
    next-move prediction accuracy by **+24 points**.
  - **Public estimates recover only 15–30% of that.**
  - **Every PPO policy still ignores it**, including one given the true hand, and including one given the
    hand directly in every move option.
- **Interpretation.** The information exists and matters, but PPO self-play doesn't find the moves whose
  value depends on it.
- **Next.** Distil a search that sees the hand into policies with and without belief inputs (Phase 2).

---

## 1. Setting

- **Environment:** Kaggle's PTCG AI Battle Challenge Playground, `cabt` engine. All rules, randomness and
  legal-move generation are inside the engine. Each player sees only public information, its own hand,
  and the option list the engine offers at each decision.
- **What makes it hard:**
  - hidden information (opponent's hand, deck order, prizes);
  - stochastic shuffles and coin flips;
  - an action set that changes every decision;
  - sparse terminal reward;
  - games of roughly 100–300 decisions.
- **Top competition teams** (from their public writeups) trained actor-critic self-play, and most gave
  the agent some information about the opponent's hidden cards:
  - several fed a hand-written tracker of the opponent's revealed cards (close to arm 4);
  - one fed a Bayesian estimate of the opponent's hand, worth +4.9 points [+2.7, +7.1] over public counts
    only;
  - several gave the true opponent hand to the critic during training only (arm 5b).

  None measured the upper bound: what the true hand is worth to the policy. That's the gap this project
  tests.
- **Decks:**
  - Dragapult ex mirror (the main study);
  - Mega Absol Box mirror (Rob van de Vijver's list, 7th at the Nice Regional on 2026-10-17), the
    matchup picked for hand knowledge.

### Engine and tooling built for this

- **Source-built engine.** Our own `engine_seed.cpp` wraps the engine. Competition-use-only source is
  never committed. It provides:
  - seeded, reproducible games (`BattleStartSeeded`);
  - the engine's **determinized search API**: begin a search from a guessed assignment of hidden cards,
    then branch from any state.
- **Native C++ exports** (`engine_native.h`) write the network's input arrays straight from the engine
  state, with no JSON:
  - 9.4× faster per observation (196 → 21 µs);
  - self-play 1.65× faster;
  - bit-identical to the Python encoder, checked in lockstep tests.
- **Common random numbers** (`HsStreamSet`, `HsStreamTake`, `HsSearchDeviceRand`): every line of a search
  takes its shuffles, coins and random picks from its own copy of a per-world stream. Searches are exactly
  repeatable, and options are compared on the same luck.
- **Deck selection:** `HAND_SCOPE_DECK=dragapult|absol` sets the vocabulary, belief targets and baselines.
- **Hand-written baselines:**
  - `heuristic_v5` (Dragapult);
  - `heuristic_absol`, written by Claude Fable 5.2. It beats random 100%, a simple "eager" agent 99.5%,
    and its own first version 63.1%.

---

## 2. Architecture

### Observation encoding (public information only)

One decision becomes:

| part | content |
|---|---|
| **global token** | 200 numeric features: turn state, both players' public counters and statuses, the selection prompt, and 6 card-count vectors over the deck's vocabulary. Plus 6 categorical features: select type, context, effect card, context card, stadium card, stadium owner. |
| **board tokens** | 18 slots (active + 8 bench per side, the actor's first). Each has 20 numeric features (HP, damage, energies by type, status, …) plus card and tool embeddings. |
| **option tokens** | one per legal option the engine offers, plus a STOP row for multi-pick prompts once enough picks are made. Each has 8 numeric and 7 categorical features: option type, source and target card, source and target slot, area, attack. |
| **(optional) event tokens** | the seat's last 32 public log events: type, side, cards, zones, age |

- **Card vocabulary:** the deck's card types plus padding and unknown (27 for Dragapult, 28 for Absol).
- **Multi-pick prompts** are decided one pick at a time; picks already made are flagged in the global token.

### Network (`PolicyNet`, ~0.6M parameters)

- **Encoder:** transformer over `[global, board…, options…]`. Width 128, 3 layers, 4 heads, feed-forward
  256, pre-norm, no dropout.
- **Pointer model** (the default since PR #4):
  - positions carry no meaning: board tokens know only owner and active/bench;
  - position-only option features are dropped;
  - an option that acts on a Pokémon gets that Pokémon's token added in (`src_ptr` / `tgt_ptr` projections);
  - so the policy is indifferent to bench order, and "attach to this Munkidori" carries that Munkidori's state.
- **Policy:** each option token's output → MLP → one logit. The softmax runs over exactly the legal options.
  The last layer is initialised to zero, so the starting policy is uniform.
- **Value:** the global token's output `h` → MLP → value.

### The arms: the only difference is how belief enters

**Belief targets** (arms 2–5): 2 × card types binary facts. For each card type: is at least one copy in
the opponent's hand, and is at least one prized? That's 50 facts for Dragapult, 52 for Absol.

| arm | flag | belief module | what the policy gets | params |
|---|---|---|---|---|
| 1 | `--belief none` | — | the state | 594k |
| 2 | `--belief aux` | MLP head on `h`, auxiliary BCE loss (λ = 1.0) | the state (prediction discarded; only the loss shapes `h`) | 617k |
| 3 | `--belief net` | separate belief transformer (width 64, 2 layers) over the state plus the last 32 public events, trained only on BCE | the 50 probabilities, detached, projected into the global token | 734k |
| 4 | `--belief counter` | hand-written card counter with memory (`HandTracker`: cards seen going into the hand stay known until seen leaving) | counter probabilities in the global token | 600k |
| 5a | `--belief oracle` | the true facts from the engine | true facts in the global token (upper bound; harness only) | 600k |
| 5b | `--belief oracle_value` | the true facts, value head only | the state (asymmetric actor-critic) | — |
| (diag) | `--belief-to-options` | (any input mode) | belief also projected into every option token | +6k |

**Detaching the belief** in arm 3 keeps it an honest predictor: the policy loss can't bend it.

### Training (identical for every arm)

- **PPO:**
  - γ 0.995, GAE λ 0.95, learning rate 3e-4, 2 epochs, minibatch 4096, clip 0.2;
  - value coefficient 0.5, entropy 0.01, max grad norm 0.5, target KL 0.03.
- **Self-play:** against a checkpoint pool with PFSP weights (1 − win rate)², pool EMA 0.02, a snapshot
  every 10 iterations.
- **Rollouts:** overlapped with updates (slightly off-policy, corrected by PPO's ratio).
- **Reward:** ±1 at game end only.
- **Budget:** 384 games per iteration (16 workers × 24), 2000 iterations, about 75M decisions and 768k
  games per run.
- **Hardware:**
  - Mac (M5 Pro, MPS, bf16): about 5.3 h per run;
  - Explorer cluster (P100, A100, T4, fp32): Absol at about 9 s per iteration with native rollouts.

---

## 3. Arm 1, the pointer baseline

**Dragapult `arm1-ptr-s0`** is the baseline for everything that follows.

- **Against the heuristic:** 87.2% vs `heuristic_v5`, 100% vs random.
- **Against the pre-pointer seeds (head to head):** it beats the stronger old seed 53.4% and the weaker
  62.0%.
- **Plan targets** (≥ 95% vs random, ≥ 70% vs the heuristic) are met from iteration 800.
- **Deck-out phase:** around iterations 300–600, the policy loses up to 7% of games to an empty deck.
  It clears by iteration 700. Every arm goes through this.
- **Better play style:** it gives up fewer prizes than the old finals.

---

## 4. Dragapult belief study

### Final strength

Each run plays every arm 1 seed, 2000 games per pairing. ± is a 95% interval over seeds.

| arm | seed 0 | seed 1 | seed 2 | mean vs arm 1 | vs heuristic_v5 |
|---|---|---|---|---|---|
| 1 | 49.4% | 51.5% | 49.2% | **50.0%** ± 3.2 | 87.1% |
| 2 | 49.6% | 52.7% | 52.2% | **51.5%** ± 4.1 | 88.1% |
| 3 | 51.5% | 48.7% | 51.6% | **50.6%** ± 4.1 | 87.8% |
| 4 | 46.8% | 48.6% | 47.5% | **47.7%** ± 2.3 | 86.0% |
| 5a | 48.6% | | | 48.6% (1 seed) | 85.9% |

- **Arms 1 ≈ 2 ≈ 3.**
- **Arm 4 is about 2 points below** the baseline in every seed.
- **Arm 5a, with perfect information, isn't stronger:** 48.1 / 48.0 / 49.6% against the three arm 1 seeds.
- **Mid-training leads are seed effects.** Arm 3 seed 0 reached 72.3% at iteration 600, then faded. The
  baseline's own seeds span 42–59% at iteration 600.

### The belief modules do learn

Belief BCE on the same labels; lower is better.

| predictor | belief BCE |
|---|---|
| base rate | 0.44 |
| counter, no memory | 0.405–0.411 |
| counter, with memory | 0.390–0.398 |
| arm 2 (shared head) | 0.377–0.382 |
| **arm 3 (separate net)** | **0.371–0.377** |

The learned modules pass the counter between iterations 250 and 500.

### The policy ignores them

- **Arm 3 input replacement** (2000 games each): constant, counter, oracle and shuffled inputs all score
  49–50% against the unchanged agent.
- **Moves change** in 1.5–2.3% of decisions.
- **Those changed moves are worth +0.4 ± 1.3 points**, measured by replaying each one both ways.
- **Arm 3's value head does use the belief:** value MSE 0.640, against 0.689 with a constant input.
- **Arm 5a input replacement:** 48.9–49.5%; moves change in 1.2–2.4% of decisions.

### Chongwei's question: does the baseline learn the hand implicitly?

**Hidden-state probe.** Linear and MLP probes from each model's `h` to the 50 facts, on 116k positions,
with held-out games.

| source | BCE |
|---|---|
| base rate | 0.456 |
| card counter | 0.408 |
| counter with memory | 0.395 |
| arm 1's `h` | 0.432–0.435 |
| arm 2's `h` | 0.402 |
| arm 3's `h` | 0.423 |
| arm 4's `h` | 0.425 |
| arm 5a's `h` | 0.19–0.25 |
| the modules' own predictions | 0.378–0.387 |

The baseline carries some hand information, less than a simple counter. Arm 5a's state is full of it,
yet its policy doesn't act on it.

### Other Dragapult notes

- **Event history in the policy hurts.** Arm 1 with 32 event tokens loses 43% to arm 1 without them, so
  history goes only to the belief net.
- **Choosing λ:** pilots at 0.1, 0.3 and 1.0 cost no win rate. Only λ = 1.0 beat the counter, so arms 2
  and 3 use it.
- **Arm 5b** (oracle in the value head only):
  - seed 0 shows the same early rise and fade: 71.7% at iteration 600, about 50–54% at 1800 against arm 1;
  - all three seeds finished training; their final head-to-head is still to run.

### Hand-written oracle rules

`heuristic_v5` plus rules that read the true hand, 20,000 games each against plain `heuristic_v5`.

| rule | win rate |
|---|---|
| none (control) | 50.1% |
| damage counters | 50.2% |
| disruption | 49.8% |
| Crushing Hammer | 50.3% |
| all three | 50.2% |
| play around Boss's Orders with Fezandipiti ex / Meowth ex | 50.0 / 49.9% (fires 0.07–0.26 times per game) |
| conservative ex play: P2 / P4 (no oracle) | 50.0 / 49.8% |
| conservative ex play: B2 / B4 (oracle) | 50.1 / 50.1% |
| never play the exes | 47.9% (the abilities are worth about 2 points) |

**Boss's Orders statistics** (2000 games):
- 1.27 Boss's Orders per game.
- Meowth ex is gusted 0.29 times per game, and that ends 13% of games.
- About 14% of games end on a gusted knockout of a Fezandipiti ex or Meowth ex.
- The situations a hand-reading rule could exploit are rare.

---

## 5. Lookahead search

### Design (`SearchAgent`)

- **Trigger:** main-phase decisions with two or more options.
- **Worlds:** deal K worlds for everything hidden. Our own deck order and prizes are a uniform split of
  our unseen cards.
- **Guess modes for the opponent's hidden cards:**
  - **true:** the real hand and prizes; decks still shuffled;
  - **uniform**;
  - **counter:** known cards kept in the hand;
  - **belief:** weighted by arm 3's probabilities.
- **Rollouts:** for each option in each world, play the rest of our turn and the opponent's whole next turn
  with the model's greedy policy for both players.
- **Leaf:** score with the value head at the start of our next turn, or the game result if it ended.
- **Two-ply** (`reply=3`): branch over the opponent's top 3 replies and take the worst for us.
- **Lockstep batching:** all K × option rollouts advance together with batched forwards. That's 3.2×
  faster; with native encodings and streams, about 5 s per game per core on the Mac.

### The luck problem, and its fix

- **Plain best mean over the worlds loses**, because the argmax over 5–10 noisy means picks the luckiest
  option (Dragapult, 400 games):

  | guess | win rate |
  |---|---|
  | uniform | 42.8% |
  | true | 46.5% |
  | counter | 40.5% |
  | belief | 40.5% |

- **Fixes:**
  - **top 3:** search only the policy's three best options;
  - **gate:** keep the policy's move unless the best option beats it by more than 2 standard errors of the
    paired, same-world difference;
  - **common random numbers.**
- **Result: +9 points over the plain policy** (Dragapult, 1000 games):

  | setup | win rate |
  |---|---|
  | top 3 + gate | 59.4% |
  | all fixes, uniform | 58.9% |
  | all fixes, true | 59.1% |
  | common numbers only | 39.2% |

  The gate is what makes it work.

### Value of information to the search

| | Dragapult | Absol |
|---|---|---|
| true − uniform win rate, one-ply | +0.2 (1000 games) | **+5.4 ± 1.0** (10k paired) |
| true − uniform win rate, two-ply | +2.0 ± 2 (4000) | **+4.4 ± 1.0** (10k paired) |
| regret gap, true vs uniform, 48 worlds | 0.0026 ± 0.0003 | **0.0070 ± 0.0006** |
| replicate floor (second true-hand search) | ~26% disagreement, mostly noise | −0.0001 ± 0.0002 |
| regret gap at K = 4 (as played) | not distinguishable from noise | **0.0076 ± 0.0007** |
| share of the gap the counter recovers | ~0 (not significant) | **~30%** |

**Regret** is the value lost by a pick, against option values from 48 independent true-world rollouts, in
value-head units. Positions: 9.2k (Dragapult), 6.1k (Absol).

**Caveat on Dragapult:** an early reading, "the hand changes the best move at 30% of positions", was
mostly sampling noise. An advisor review caught it, which led to adding the replicate floor.

---

## 6. Engineering findings

- **Profile of search:**
  - **the network forward pass is 76%** of search time;
  - the engine is 1.8%;
  - JSON plus encoding is about 10%.
- **Profile of self-play:** network 59%, engine 10% (mostly serialization).
- **CUDA port of the engine: not worth it.**
  - At most 1.02× faster.
  - About 12–24 person-weeks of work: a 32k-line header-only rules engine with a card DSL, vectors,
    exceptions and a shared RNG.
  - Heavy warp divergence would make it slower per game than a CPU core anyway.
- **What did pay off:**
  - batching the network in search (2.7 ms → 0.73 ms per decision at batch 32);
  - native encodings;
  - common random numbers.
- **Cluster notes:**
  - GPU QoS: 4 GPUs on `gpu`, 2 on `courses-gpu`; `gpu` jobs are capped at 8 h and `gpu-short` at 2 h,
    so runs are chains of resuming jobs;
  - P100 memory (12 GB) fits one run at minibatch 4096;
  - old nodes (c3003, c3014 and others in c30xx) lack AVX2, which the engine build needs.

---

## 7. Why Dragapult doesn't care: card selection

**A strong player's account:** the more card selection a deck has, the less the hand says about next
turn's options. Dragapult's hand turns over every turn. Hand knowledge matters more in low-agency decks
with reveal effects.

**Measured with the same simple agent** (`mirror_candidates.py`, 400 mirror games per deck):

| deck | new cards in hand per turn | hand turnover | opponent hand known to the counter |
|---|---|---|---|
| Dragapult | 4.64 | 0.49 | 0.14 |
| **Mega Absol Box** | **2.54** | **0.32** | 0.20 |
| Marnie's Grimmsnarl ex | 5.21 | 0.51 | 0.20 |
| Crustle | 4.09 | 0.53 | 0.23 |

**With the heuristics** (2000 games each):

| | Absol | Dragapult |
|---|---|---|
| counter can't name the opponent's hand | 77.7% | 94.3% |
| decisions with at least 1 card known | 49.1% | 21.5% |
| decisions with the whole hand known | 7.0% | 0.5% |
| opponent's prizes known | never | never |

**Hand reveals in Absol:** Claw of Darkness reveals the hand about 3 times per game, teaching about 11
cards. Revealed cards go stale: 70% are still in hand at the counter's next turn, 36% two turns later.

**Why Mega Absol Box:**
- the only draw supporter is 3 Lillie's Determination;
- reveals go both ways;
- key hidden cards: Boss's Orders, Special Red Card, Jumbo Ice Cream, Energy Switch;
- Terminal Period knocks out at exactly 6 damage counters, which a Jumbo Ice Cream breaks.

**Engine quirk:** a Mega ex knockout gives 3 prizes, so two knockouts win the game.

---

## 8. Absol mirror results

### PPO arms (2000 iterations, seed 0; 1000 games per pairing)

| arm | vs heuristic_absol | mean vs the other arms |
|---|---|---|
| 1, none | 66.3% | 49.2% |
| 2, aux head | 75.4% | 51.1% |
| 3, belief net | 74.4% | 51.8% |
| 4, counter | 74.4% | 51.6% |
| 5a, oracle | 69.0% | 46.2% |

- **Arms 1–4 are within noise head to head** (47–50%).
- **The belief arms beat the heuristic about 8–9 points more often than arm 1.** The intervals don't
  overlap, but that's one seed.
- **Arm 5a loses to arms 2 (44.6%) and 3 (43.5%).**
- **Arm 5a ignores its oracle:** constant, counter or shuffled inputs change 0.8–1.6% of its moves and no
  win rate, against itself or the heuristic.

### Diagnostics

- **Arm 5a's value head** uses the facts a little: a constant input raises value MSE by +0.019 [0.016,
  0.022], about 2.7%. The effect is largest early in the game.
- **Next-action prediction from the observer's own view** (2000 games, arm 1 labels; heuristic labels
  agree):

  | target | public | + true hand/prizes | + counter | + shuffled (control) |
  |---|---|---|---|---|
  | next card played (27 classes), accuracy | 58.3% | **81.8%** | 62.4% | 57.1% |
  | action category (10), accuracy | 55.4% | **80.0%** | 59.4% | 53.6% |
  | next turn's plays, average precision | 0.39 | **0.85** | 0.52 | 0.37 |

  - 75% of the cards played in a turn were already in hand at its start.
  - **Lesson:** a first version let the predictor see the actor's option list, which names the playable
    part of the hand, and so showed no gain. Leaks matter.
- **Belief into every option token** (`--belief-to-options`, arm 5a with and without it, 1000 iterations):
  - a fake input changes 2–4% of moves, against 1–2% without the flag;
  - **neither version loses win rate** to a fake input;
  - so the network's design isn't the bottleneck.

### Phase 1 verdict: go

**The criteria:** the regret gap is about 12 SE above the noise floor, and the win-rate gain is ≥ 2 points.
Both are met.

---

## 9. The story so far

1. **In both mirrors, PPO self-play with any belief input, even the truth, doesn't play better.** The
   policy ignores the input. The value head reads it a little.
2. **In Dragapult, that's because there's little to learn:** a search with the real hand gains about
   nothing.
3. **In Absol, there is something to learn.** The hand is worth +5.4 points to a search and +24 points of
   accuracy in predicting the opponent. Public estimates recover only 15–30%.
4. **PPO still ignores it there**, even with the hand piped into every option. The bottleneck is learning
   (credit assignment through a noisy terminal reward), not representation or architecture.

## 10. Next: Phase 2, distilling a privileged search (Nov 20 – Dec 8)

- **Teacher:**
  - `SearchAgent` with the true hand, K ≥ 32 worlds, common random numbers;
  - saves the full worlds × options score matrices;
  - soft labels, weighted by margin;
  - one fixed teacher (arm 1);
  - its "truth" checked by full-game playouts at high-margin positions.
- **Students:** all start from arm 1's checkpoint with a zero-initialised belief input. Only the input
  differs:
  - S1, none;
  - S5, true facts;
  - controls: S5 with shuffled hands, S5 trained on a uniform-guess teacher, and a replicate teacher;
  - 3 seeds each;
  - the counter (S3) and belief-net (S2) students only if S5 beats S1.
- **Metrics:**
  - held-out regret of each student's picks, paired S5 − S1;
  - accuracy at high-margin positions;
  - 100k-game head-to-heads.
- **Outcomes:**
  - **if students with the hand learn the hand-dependent moves:** belief helps once the training signal
    can carry it;
  - **if not:** a bounded negative result, that even direct supervision from an oracle search isn't
    absorbed.
- **Write-up:** Dec 9–14.

## 11. Caveats to state

- **Seeds:** the 2000-iteration Absol results in section 8 are one seed per arm; the longer runs in section 13 have five for arms 1, 3 and 5. Dragapult arms 1–4 have 3 seeds; arm 5a has 1.
- **Value-head units:** decision-quality regrets are the model's own one-turn estimates. The paired win
  rates are the outcome-level check.
- **Weak heuristics:** they separate strong agents poorly (86–89% for every Dragapult final). Head to head
  is the measure.
- **Two-ply pessimism:** taking the worst of 3 noisy replies may undervalue two-ply search.
- **Card counter:** it uses card ids only; it can't tell copies apart.

## 12. Suggested slides

1. **Title and question:** opponent modelling in a hidden-information card game.
2. **The game and the engine:** what's hidden, what's random, the variable action set; the source build,
   seeding, search API and native bindings.
3. **Architecture diagram:**
   - tokens: global, board, options;
   - transformer;
   - per-option logits and the value head;
   - where each arm injects belief: an aux head on `h`, a separate net into the global token, the counter
     or oracle into the global token, the option-token variant.
4. **Arms table and training setup:** PPO, the PFSP pool, the budget.
5. **Dragapult null:** the final matrix, and the oracle arm not stronger.
6. **Beliefs learn, the policy ignores them:** the BCE table, input-replacement probes, the value head
   using the belief, hidden-state probes.
7. **Lookahead search:** the luck problem, then top 3 + gate (+9 points); value of information about 0 in
   Dragapult.
8. **Card selection explains it:** the deck table and the counter's view of the hand (94% vs 78% hidden).
9. **Absol: the hand matters:** +5.4 points to search, +24 points of next-move accuracy, the counter at
   15–30%.
10. **Absol: PPO still ignores it:** the matrix, the oracle probe, the option-token test.
11. **Diagnosis and Phase 2:** the distillation design and metrics.
12. **Engineering:** the profile, why not CUDA, the batching, native and common-random-number speedups.
13. **Caveats and timeline.**

**Figures worth making:**
- the arm 1 learning curve against the heuristic, with the deck-out dip;
- arm eval curves on Absol;
- a bar chart of true vs uniform search win rate in both mirrors;
- the hidden-share bars;
- the next-action accuracy bars, public vs hand vs counter vs shuffled.

## Where everything lives

| topic | path |
|---|---|
| results | `results/belief-study/`, `results/lookahead/`, `results/absol-mirror/`, `results/absol-phase1/`, `results/absol-diag/`, `results/absol-opttok/` |
| arm 1 runs | `results/arm1-ptr-s*/` |
| the plan | `docs/plan-search-distillation.md` |
| original plan | `plan.md` (main checkout) |
| code | `src/hand_scope/rl/` (`model.py`, `features.py`, `belief.py`, `ppo.py`, `train.py`, `play.py`, `search.py`), `scripts/analysis/`, `scripts/engine_native.h` |
| PRs | #5 (arm 1 pointer), #6–#14 (merged), #15 (Absol Phase 1) |

---

## 13. Since the project update (Nov 16–23)

### Longer training: the oracle starts to matter (`results/absol-long/`)

- **Absol seed 0 of arms 1, 3 and 5 continued from 2000 toward 10k.** Seed 1 of arms 1, 3, 4 and 5 is training from scratch, and so are Dragapult extensions of arms 1, 3, 4 and 5a.
- **Arm 5's reliance on the true hand grows with training.**

  | seed 0 | 2000 | 4000 | 6000 | 8000 | 10,000 | seed 1 at 10,000 |
  |---|---|---|---|---|---|---|
  | moves changed by an uninformative input | 1.3% | 4.0% | 6.2% | 7.3% | 7.4% | 7.3% |
  | win-rate cost of that input | ~0 | ~0 | −6.3 | −5.7 | −6.5 | −6.7 |
  | win-rate cost of misinformation | — | — | — | −9.4 | −10.4 | −10.4 |

- **Arm 5 vs arm 1:**
  - seed 0: 50.5% → 59.1% → 47.7% → 57.0% → **58.8%** (2000 → 10k);
  - seed 1: 47.7% → 53.5% → 55.6% → 53.5% → **57.5%**.
- **Arm 5 vs arm 3:** rises in both seeds, to 61.0% (seed 0, 10k) and 60.0% (seed 1, 8000).
- **Arm 3 vs arm 1:** level in both seeds at 10k (47.8%, 51.1%); seed 1 dipped to 43–44% at 6000–8000. Through 10k arm 3 never clearly beats arm 1; by 14k it does (see below).
- **Arm 4 (counter input, seed 1 at 10k) vs arm 1: 47.1%.** Only the oracle-trained arm 5 learns to use hand information (arm 5 vs arm 4: 64.1%).
- **Two seeds now agree at 10k almost number for number**, so the oracle edge is not a single-seed artifact.

### Five seeds at 10k (Absol, `results/absol-long/`)

- **Arm 5 vs arm 1 at 10k:** 58.8 / 57.5 / 61.4 / 58.6 / 61.4% (mean 59.5%).
- **Fed the card counter instead of the oracle:** mean 56.9%, ahead in every seed.
- **Fed nothing:** mean 50.8%, level.

Training with the hand, then playing with a public estimate of it, beats the no-belief baseline at mid-training in every seed.

### Five seeds at 20k: seeds matter more than the input (Absol, `results/absol-long/`)

| vs arm 1 at 20k | seed 0 | seed 1 | seed 2 | seed 3 | seed 4 | mean |
|---|---|---|---|---|---|---|
| arm 3 (own belief) | 40.1% | 70.9% | 55.8% | 66.7% | 48.9% | 56.5% |
| arm 5 (oracle) | 41.3% | 45.9% | 53.2% | 69.2% | 59.8% | 53.9% |
| arm 5 fed nothing | 34.9% | 40.6% | 45.9% | 67.8% | 55.5% | 48.9% |

- **Arms 3 and 5 each beat arm 1 in three of five seeds.** At 10k arm 5 led in all five (mean 59.5%).
- **The spread between seeds (about 30 points) is larger than the input's worth within a seed:** 1.4–7.3 points for arm 5 (mean 4.9) and 1.9–15.2 for arm 3 (mean 5.8).
- **In seeds 0 and 1 arm 1 caught up; arm 5 didn't get worse.**
  - Arm 1 at 20k beats its own 16k checkpoint 61–63%. Arm 5 at 20k beats its 16k checkpoint 55–56%.
  - Arm 5 still relies on the hand as much as before (blanking it costs 5.5–7.9 points).
- **In seed 3 arm 5's 20k lead is mostly general strength:** fed nothing, it still wins 67.8%.
- **Reading:** hand information sped learning up; whether it raises the final level is open. No arm has converged, so 20k doesn't settle the ceiling.

### Arm 3 at 20k: the result depends on the seed

- **Seed 1:** arm 3 beats arm 1 70.9% and arm 5 72.5%. About 15 points of its edge over arm 1 comes from its belief (blanked, it still wins 56.1%).
- **Seed 0:** arm 3 loses to arm 1 (40.1%) and to arm 5 (46.2%); its belief is worth about 2 points.
- **Seeds 0 and 1:** the true hand adds nothing over arm 3's own prediction, and the counter substitutes for it.
- **Seed 2 (20k): arm 3 beats arm 1 55.8%**, and with its belief blanked it is level (49.3%), so its edge is the belief.
- **Seed 3: arm 3 beats arm 1 66.7%**, mostly on general strength: its belief is worth 2.2 points.
- **Seed 4: arm 3 is level with arm 1** (48.9%), after leading 62.2% at 14k and 53.5% at 16k. Its belief is worth 1.9 points.
- **Overall, arm 3 beats arm 1 in three of five seeds (mean 56.5%).** In seed 2 its whole lead is the belief, in seed 1 most of it, and in seed 3 little of it. Seed 1's arm 3 beats every other seed 0–2 policy at 20k (69–76%); it hasn't played seeds 3 and 4.

### Past 10k, the learned belief starts to pay (Absol, `results/absol-long/`)

- **Arm 3 vs arm 1: 54.9% / 62.4% at 14k, 52.9% / 66.6% at 16k (seed 0 / seed 1).** Seed 1's arm 3 at 16k also beats arm 5 60.7%. Through 10k arm 3 had been level with arm 1 or behind it. On seed 1 it also beats the oracle arm 5 (53.9%).
- **Arm 3's policy now relies on its belief net.** At 6000 replacing the belief cost ≤1 point. At 14k an uninformative belief costs 3.4 points (seed 0) and 11.8 (seed 1).
- **Its lead over arm 1 comes from the belief.** With the belief blanked it is level with arm 1 (seed 0, 50.3% at 14k) or behind it (seed 1, 44.1% at 14k, 41.3% at 16k, a 26-point swing).
- **Feeding it the true hand adds nothing** (+0–1 points), and the card counter substitutes almost perfectly.
- **The training-time story:**
  - A learned belief is learned early: its prediction is the best by 6000.
  - The policy only learns to act on it much later, between 10k and 14k.
  - The oracle arm learned to act on its input earlier, by about 4000–8000.
  - That is why short runs showed a null.

### Dragapult with longer training (`results/drag-long/`)

- **Arm 5a (oracle) vs arm 1:** 50.6% at 4000, 52.6% at 8000, **51.0% at 10k**: no edge.
- **At 10k the hand is worth nothing to it:** an uninformative input changes 4.1% of its moves and costs +0.2 points. For Absol's arm 5 the same input costs 6.5–6.7 points. Only misinformation hurts (−3.6, against −10.4 in Absol).
- **Fed the counter, arm 5a is level with arm 1** (50.0% at 8000, 49.6% at 10k). The two decks keep their contrast: the hand is worth learning in Absol, and barely in Dragapult.

### A learned belief predicts well but isn't used (through 10k)

- **Prediction:** arm 3's belief net is the best hand predictor (BCE 0.326, against 0.331 for the counter with memory).
- **Use:** its policy relies on it by about 1 point, and even the true hand doesn't help arm 3 against arm 1.
- **Arm 1 carries no growing implicit hand information:** its probe BCE is 0.387 at both 2000 and 6000, worse than a memoryless counter.

### Privileged training, public play

- **Arm 5's policy fed a public estimate instead of the oracle still beats arm 1** (both at 10k):

  | arm 5's input | seed 0 | seed 1 |
  |---|---|---|
  | true facts (oracle) | 58.7% | 59.3% |
  | card counter | **55.2%** | **54.8%** |
  | arm 3's belief net | **54.6%** | **56.1%** |
  | no information | 49.4% | 48.6% |

  At 8000 (seed 0) the gains were smaller: counter 53.9%, arm 3's belief 52.3%.
- **With no information it is level with arm 1**: its edge is the information.
- **Where the hand changes arm 5's move** (8–10% of decisions), both public estimates recover the true-hand move about 66% of the time. The rest needs truly hidden cards.

### Human play and the policy's habits (`results/mistakes/`, PR #17)

- **Flags:** a human's flagged moves on the Dragapult bot were mostly sub-prompts the search never sees, played out of confident habits.
- **Playouts:** the flagged moves against the alternative, about 5–6k games per seed and opponent, show **no measurable cost** against itself or the heuristic. These refinements only pay against an opponent that exploits them.

### Rewarding prizes doesn't help (`results/prize-shaping/`)

- **What was tried:** arm 1 seed 1, retrained with potential-based prize shaping. Each prize taken pays off at once and each prize lost costs at once; the total over a game is zero.
- **Result: it loses to plain arm 1**, 51% → 54% → **60%** for plain from 4000 to 8000.
- **It doesn't come back from behind more often:** at 8000, 54% from two prizes behind against plain's 60%.
- **Plain training is the better fix for comebacks:** arm 1 seed 0's comeback rate rises from 35% to 61% over 2000 → 10k.

### Chongwei's five questions, current answers

1. **Not learned, or not valuable?**
   - **Dragapult:** not valuable.
   - **Absol:** valuable (+5.4 to a search). Learned by the oracle arm after 4000–8000 iterations, and by the learned-belief arm 3 only after 10k. By 14k, arm 3 relies on its belief and beats arm 1 in both seeds (54.9%, 62.4%).
2. **Win-rate impact:** about +5–9 points with perfect information (search +5.4; the oracle policy +7–9 at 10k); +5–6 from public information used by the oracle-trained policy at 10k, in both seeds.
3. **How common:** about 6% of positions beyond search noise; 8–10% of arm 5's decisions. Each single flagged decision is worth under about 2 points.
4. **Is one case enough?** No. Single checkpoints swing ±10 points (59% → 48% → 57%), so the claim needs seeds and several checkpoints.
5. **Fair comparison:** belief arms need longer, as Chongwei expected. Compare learning curves at matched iterations across seeds to a plateau. Five seeds agree at 10k (arm 5 ahead in all of them); at 20k they disagree. Still missing: convergence and a same-size meaningless-input control.

### Next (agreed with the team)

- **Use arm 5 as the ceiling and as a generator.** Harvest positions where it changes its move with and without the true hand, and keep those where playing both moves out to the end gives clearly different win rates (an exact "close position" standard).
- **Fine-tune students from arm 1 at 4000:** no belief, counter, arm 3's belief net, and the oracle, each with a zero-initialised belief layer (verified to reproduce arm 1 exactly). Train on those positions mixed with full games, at matched iterations.
- **Score the students** on held-out harvested positions and in full games.
