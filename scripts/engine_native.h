// Native observation exports: the network's input arrays, written straight from the
// engine's State, so the self-play loop never builds or parses observation JSON.
//
// Included by engine_seed.cpp after the engine's Export.cpp (one translation unit). This file
// is ours; it only calls the engine's own accessors. Every export mirrors what the engine's
// JSON observation (ToJsonApi: SelectJson, LogsJson, Current) shows the player to act, and
// HsEncode mirrors hand_scope.rl.features.encode on that observation bit for bit (tests/
// test_native.py checks both at every decision of many games and at search states).
//
// States are addressed by (ApiData*, search id): id < 0 is the live battle (ApiBattleStart's
// ApiData), id >= 0 a stored state of an agent context's determinized search (ApiAgentStart).
//
// Exports:
//   HsVersion, HsLayout                  feature layout, checked by the Python side
//   HsEncoderNew/Free                    card vocabulary + own deck list for one encoder
//   HsObserve(data, record, info)        a new battle observation: consumes the logs for the
//                                        player to act exactly as GetBattleData does (and, with
//                                        record, appends the visualizer frame as it does)
//   HsInfo(data, id, info)               the scalars of a state, consuming nothing
//   HsEncode(enc, data, id, picks, ...)  features.encode for the player to act
//   HsEvents(enc, data, id, start, ...)  the log entries since `start` as History rows + raw fields
//   HsZone / HsPublic                    card ids of a zone (full information) / a player's
//                                        public cards (as the player to act sees them)
//   HsObsJson / HsSearchObsJson          the JSON observation of a battle / search state on demand
//   HsSearchInput                        GetBattleData's serialized state, without the JSON
//   HsSearchBeginNative / HsSearchStepNative   SearchBegin / SearchStep without the JSON

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <unordered_map>
#include <vector>

namespace hs {

// Reach Search::searchList (private) through the explicit-instantiation access rule.
template <typename Tag, typename Tag::type M>
struct Rob {
    friend typename Tag::type get(Tag) { return M; }
};
struct SearchListTag {
    using type = std::vector<SearchState> Search::*;
    friend type get(SearchListTag);
};
template struct Rob<SearchListTag, &Search::searchList>;

inline State* state_of(ApiData* data, long long id) {
    if (data == nullptr) return nullptr;
    if (id < 0) return data->apiDataType == 1 ? &data->state : nullptr;
    if (data->apiDataType != 2) return nullptr;
    auto& list = data->search.*get(SearchListTag{});
    if (id >= (long long)list.size()) return nullptr;
    return list[id].state;
}

// ---- layout (must match hand_scope/rl/features.py) -------------------------------------------
constexpr int SIDE_SLOTS = 9, N_SLOTS = 18;
constexpr int N_SELECT_TYPES = 16, N_CONTEXTS = 64, N_OPTION_TYPES = 32, STOP = N_OPTION_TYPES - 1;
constexpr int N_AREAS = 16, N_ATTACK_BUCKETS = 512, N_ENERGY_TYPES = 12, N_STATUS = 5;
constexpr int AREA_DECK = 1, AREA_HAND = 2, AREA_DISCARD = 3, AREA_ACTIVE = 4, AREA_BENCH = 5, AREA_PRIZE = 6,
              AREA_LOOKING = 12;
constexpr int N_SCALAR = 10 + 2 * (6 + N_STATUS) + 6;
constexpr int N_COUNT_VECS = 6;
constexpr int GLOBAL_CAT = 6, BOARD_DIM = 5 + N_ENERGY_TYPES + 3, BOARD_CAT = 2, OPTION_DIM = 8, OPTION_CAT = 7;
constexpr int N_EVENT_TYPES = 32, EVENT_DIM = 3, EVENT_CAT = 7;  // without the age column
constexpr int EVENT_RAW = 10;  // type, playerIndex, card, card2, fromArea, toArea, attackId, value, head, putDamageCounter
constexpr int VERSION = 1;

struct Encoder {
    std::unordered_map<int, int> vocab;  // card id -> 2 + position in the sorted vocabulary
    std::vector<int> deck;               // own deck list (for the unseen-cards vector)
    int n_cards = 2;
    int global_dim() const { return N_SCALAR + N_COUNT_VECS * n_cards; }
    int index(int cid) const {
        auto it = vocab.find(cid);
        return it == vocab.end() ? 1 : it->second;  // 1 = unknown
    }
};

struct Info {
    int your_index, turn, result, select_type, select_context, min_count, max_count, n_options;
    int log_start, log_end;            // the logs this observation delivered (HsEvents range)
    int deck_count[2], hand_count[2], prize_count[2];
    int select_deck, active_face_down[2];
};

struct EncodeOut {
    float* glob_num;     // [global_dim]
    int64_t* glob_cat;   // [GLOBAL_CAT]
    float* board_num;    // [N_SLOTS * BOARD_DIM]
    int64_t* board_cat;  // [N_SLOTS * BOARD_CAT]
    uint8_t* board_mask; // [N_SLOTS]
    float* opt_num;      // [cap * OPTION_DIM]
    int64_t* opt_cat;    // [cap * OPTION_CAT]
    int32_t* choices;    // [cap]
    int cap;
};

inline int pymod(int a, int m) {
    int r = a % m;
    return r < 0 ? r + m : r;
}
inline float f32(double x) { return static_cast<float>(x); }

// A card as CardJson shows it: -1 for null (a face-down card where the zone can hide it).
inline int card_id(const State& s, CardRef ref, bool can_reverse) {
    const Card& c = s.getCard(ref);
    if (can_reverse && c.reverse) return -1;
    return c.getMaster().cardId;
}
// A Pokemon as PokemonJson shows it to a player (addName false): null when face down.
inline bool pokemon_visible(const State& s, CardRef ref) { return !s.getCard(ref).reverse; }

// The `looking` list of Current(): -2 = JSON null, else its length, with `out` its ids (-1 = null).
template <typename F>
inline int looking(const State& s, int pi, F&& each) {
    if (s.looking.size() == 0 || (s.lookingPlayer != pi && s.lookingPlayer != 2 && pi != 2)) {
        if (s.looking.size() != 0 && s.lookingPlayer >= 3 && s.lookingPlayer == pi + 3) {
            for (int i = 0; i < (int)s.looking.size(); i++) each(-1);
            return (int)s.looking.size();
        }
        return -2;
    }
    for (int i = 0; i < (int)s.looking.size(); i++) each(card_id(s, s.looking[i], false));
    return (int)s.looking.size();
}

inline void fill_info(const State& s, Info* info) {
    info->your_index = s.selectPlayer;
    info->turn = s.turn;
    info->result = s.apiResult();
    info->select_type = std::max(0, (int)s.selectType - 1);
    info->select_context = std::max(0, (int)s.selectContext - 1);
    info->min_count = s.selectMin;
    info->max_count = s.selectMax;
    info->n_options = (int)s.options.size();
    info->log_end = (int)s.logs.size();
    for (int p = 0; p < 2; p++) {
        const PlayerState& ps = s.players[p];
        info->deck_count[p] = (int)ps.deck.size();
        info->hand_count[p] = (int)ps.hand.size();
        info->prize_count[p] = (int)ps.prize.size();
        info->active_face_down[p] = ps.active.size() > 0 && !pokemon_visible(s, ps.active[0]);
    }
    info->select_deck = s.selectDeck;
}

// The energies, energy cards, tools and pre-evolutions PokemonJson lists for a Pokemon.
struct Mon {
    int id, hp, max_hp;
    bool appear;
    std::vector<EnergyType> energies;
    std::vector<CardRef> energy_cards;
    FixedList<CardRef, 4> tools;
    FixedList<CardRef, 8> pre;
};

inline void read_mon(const State& s, CardRef ref, Mon& m) {
    const Card& card = s.getCard(ref);
    m.id = card.getMaster().cardId;
    m.hp = std::max(0, s.getHp(card));
    m.max_hp = std::max(0, s.getMaxHp(card));
    m.appear = card.appear;
    s.getEnergies(card.playerIndex, ref, m.energies);
    s.getEnergyCards(ref, m.energy_cards);
    m.tools = s.getAttachedToolRef(card);
    m.pre = s.getPreEvolutions(card);
}

inline int slot(int side, int area, int index) {
    return side * SIDE_SLOTS + (area == AREA_ACTIVE ? 0 : 1 + std::min(index, SIDE_SLOTS - 2));
}

inline int encode(const Encoder& E, const State& s, const int* picks, int npicks, EncodeOut* out) {
    const int me_i = s.selectPlayer;
    const PlayerState& me = s.players[me_i];
    const PlayerState& opp = s.players[1 - me_i];
    const int nopt = (int)s.options.size();
    const int NC = E.n_cards;

    // ---- choices first (so a too-small buffer fails before writing) ----
    std::vector<int> choices;
    choices.reserve(nopt + 1);
    for (int i = 0; i < nopt; i++) {
        bool picked = false;
        for (int k = 0; k < npicks; k++) picked |= picks[k] == i;
        if (!picked) choices.push_back(i);
    }
    if (npicks >= s.selectMin) choices.push_back(-1);
    const int n = (int)choices.size();
    if (n > out->cap) return -n;

    // ---- global ----
    float* g = out->glob_num;
    std::fill(g, g + E.global_dim(), 0.0f);
    int nlook = 0;
    std::vector<int> look_ids;
    {
        int len = looking(s, me_i, [&](int id) { look_ids.push_back(id); });
        nlook = len < 0 ? 0 : len;
    }
    g[0] = f32(s.turn / 20.0);
    g[1] = f32(s.turnActionCount / 20.0);
    g[2] = s.firstPlayer == me_i;
    g[3] = s.firstPlayer == -1;
    g[4] = s.supporterPlayed;
    g[5] = s.stadiumPlayed;
    g[6] = s.energyPlayed;
    g[7] = s.retreated;
    g[8] = f32(1 / 3.0);
    g[9] = f32(nlook / 5.0);
    int k = 10;
    for (int side = 0; side < 2; side++) {
        int pi = side == 0 ? me_i : 1 - me_i;
        const PlayerState& p = s.players[pi];
        g[k + 0] = f32((int)p.deck.size() / 60.0);
        g[k + 1] = f32((int)p.hand.size() / 10.0);
        g[k + 2] = f32((int)p.prize.size() / 6.0);
        g[k + 3] = f32((int)p.bench.size() / 5.0);
        g[k + 4] = f32(s.benchCapacity(pi) / 8.0);
        g[k + 5] = f32((int)p.trash.size() / 30.0);
        g[k + 6] = p.isPoisoned();
        g[k + 7] = p.burned;
        g[k + 8] = p.badStatus == BadStatusType::Asleep;
        g[k + 9] = p.badStatus == BadStatusType::Paralyzed;
        g[k + 10] = p.badStatus == BadStatusType::Confused;
        k += 6 + N_STATUS;
    }
    g[k + 0] = f32(s.selectMin / 4.0);
    g[k + 1] = f32(s.selectMax / 4.0);
    g[k + 2] = f32(s.remainDamageCounter / 10.0);
    g[k + 3] = f32(s.remainEnergyCost / 4.0);
    g[k + 4] = f32(npicks / 4.0);
    g[k + 5] = f32(nopt / 40.0);

    float* vecs = g + N_SCALAR;
    auto count = [&](int vec, int cid, float sign) { vecs[vec * NC + E.index(cid)] += sign; };
    for (CardRef r : me.hand) count(0, card_id(s, r, false), 1);
    for (CardRef r : me.trash) count(1, card_id(s, r, false), 1);
    for (CardRef r : opp.trash) count(2, card_id(s, r, false), 1);
    for (int cid : E.deck) count(3, cid, 1);
    for (CardRef r : me.hand) count(3, card_id(s, r, false), -1);
    for (CardRef r : me.trash) count(3, card_id(s, r, false), -1);
    Mon mon;
    auto in_play_unseen = [&](CardRef ref) {
        if (!pokemon_visible(s, ref)) return;
        read_mon(s, ref, mon);
        count(3, mon.id, -1);
        for (CardRef r : mon.pre) count(3, card_id(s, r, false), -1);
        for (CardRef r : mon.energy_cards) count(3, card_id(s, r, false), -1);
        for (CardRef r : mon.tools) count(3, card_id(s, r, false), -1);
    };
    for (CardRef r : me.active) in_play_unseen(r);
    for (CardRef r : me.bench) in_play_unseen(r);
    for (CardRef r : s.stadium)
        if (s.getCard(r).playerIndex == me_i) count(3, card_id(s, r, false), -1);
    for (int id : look_ids)
        if (id != -1) count(4, id, 1);
    if (s.selectDeck)
        for (CardRef r : s.players[s.selectPlayer].deck) count(5, card_id(s, r, false), 1);
    for (int i = 0; i < N_COUNT_VECS * NC; i++) vecs[i] /= 4;

    int64_t* gc = out->glob_cat;
    gc[0] = std::min(std::max(0, (int)s.selectType - 1), N_SELECT_TYPES - 1);
    gc[1] = std::min(std::max(0, (int)s.selectContext - 1), N_CONTEXTS - 1);
    gc[2] = s.onEffect() ? E.index(card_id(s, s.getEffectCard().card, false)) : 0;
    gc[3] = s.contextCard.isNull() ? 0 : E.index(card_id(s, s.contextCard, false));
    if (s.stadium.size() > 0) {
        const Card& st = s.getCard(s.stadium[0]);
        gc[4] = E.index(st.getMaster().cardId);
        gc[5] = 1 + (st.playerIndex != me_i);
    } else {
        gc[4] = gc[5] = 0;
    }

    // ---- board ----
    float* bn = out->board_num;
    int64_t* bc = out->board_cat;
    std::fill(bn, bn + N_SLOTS * BOARD_DIM, 0.0f);
    std::fill(bc, bc + N_SLOTS * BOARD_CAT, 0);
    std::fill(out->board_mask, out->board_mask + N_SLOTS, 0);
    for (int side = 0; side < 2; side++) {
        const PlayerState& p = side == 0 ? me : opp;
        auto put = [&](int area, int i, CardRef ref) {
            int sl = slot(side, area, i);
            out->board_mask[sl] = 1;
            float* row = bn + sl * BOARD_DIM;
            if (!pokemon_visible(s, ref)) {
                bc[sl * BOARD_CAT] = 1;
                row[BOARD_DIM - 1] = 1;
                return;
            }
            read_mon(s, ref, mon);
            row[0] = f32(mon.hp / 300.0);
            row[1] = f32(mon.max_hp / 300.0);
            row[2] = f32((mon.max_hp - mon.hp) / 300.0);
            row[3] = mon.appear;
            row[4] = area == AREA_ACTIVE;
            for (EnergyType e : mon.energies) {
                int c = 5 + std::min(EnergyTypeIndex(e), N_ENERGY_TYPES - 1);
                row[c < 0 ? c + BOARD_DIM : c] += 0.5f;
            }
            row[5 + N_ENERGY_TYPES] = f32((int)mon.pre.size() / 2.0);
            row[6 + N_ENERGY_TYPES] = (float)(int)mon.tools.size();
            bc[sl * BOARD_CAT] = E.index(mon.id);
            bc[sl * BOARD_CAT + 1] = mon.tools.size() ? E.index(card_id(s, mon.tools[0], false)) : 0;
        };
        if (p.active.size() > 0) put(AREA_ACTIVE, 0, p.active[0]);
        for (int i = 0; i < std::min((int)p.bench.size(), SIDE_SLOTS - 1); i++) put(AREA_BENCH, i, p.bench[i]);
    }

    // ---- options ----
    auto side_of = [&](int pi) { return pi == me_i ? 0 : 1; };
    // (card vocab index, 1 + board slot or 0) for a card reference, as features.card_at.
    auto card_at = [&](int area, int index, int pi, int& slot_out) -> int {
        slot_out = 0;
        const PlayerState& p = s.players[pi];
        if (area == AREA_ACTIVE || area == AREA_BENCH) {
            slot_out = 1 + slot(side_of(pi), area, index);
            const auto n_zone = area == AREA_ACTIVE ? (int)p.active.size() : (int)p.bench.size();
            if (index >= n_zone) return 1;
            int ix = index < 0 ? index + n_zone : index;
            CardRef ref = area == AREA_ACTIVE ? p.active[ix] : p.bench[ix];
            return pokemon_visible(s, ref) ? E.index(s.getCard(ref).getMaster().cardId) : 1;
        }
        auto from = [&](const CardList& zone, bool can_reverse) -> int {
            int nz = (int)zone.size();
            if (index >= nz) return 1;
            int ix = index < 0 ? index + nz : index;
            int id = card_id(s, zone[ix], can_reverse);
            return id == -1 ? 1 : E.index(id);
        };
        switch (area) {
        case AREA_DECK:
            if (!s.selectDeck) return 1;
            return from(s.players[s.selectPlayer].deck, false);
        case AREA_HAND:
            if (pi != me_i) return 1;
            return from(p.hand, false);
        case AREA_DISCARD:
            return from(p.trash, false);
        case AREA_PRIZE:
            return from(p.prize, true);
        case AREA_LOOKING: {
            int nz = (int)look_ids.size();
            if (index >= nz) return 1;
            int id = look_ids[index < 0 ? index + nz : index];
            return id == -1 ? 1 : E.index(id);
        }
        default:
            return 1;
        }
    };

    for (int row = 0; row < n; row++) {
        const int ci = choices[row];
        out->choices[row] = ci;
        float* r = out->opt_num + row * OPTION_DIM;
        int64_t* c = out->opt_cat + row * OPTION_CAT;
        std::fill(r, r + OPTION_DIM, 0.0f);
        std::fill(c, c + OPTION_CAT, 0);
        if (ci < 0) {
            c[0] = STOP;
            continue;
        }
        const SelectOption& o = s.options[ci];
        const int t = (int)o.type;
        // The JSON keys of SelectOptionJson (non-web) per option type.
        bool has_area = false, has_index = false, has_pi = false, has_in_play = false, has_card = false;
        int area = 0, index = 0, pi = me_i, energy_index = 0, cnt = 0, number = 0, attack = 0, in_area = 0,
            in_index = 0, card = 0;
        switch (o.type) {
        case SelectOptionType::Number: number = o.param0; break;
        case SelectOptionType::Card:
        case SelectOptionType::ToolCard:
        case SelectOptionType::EnergyCard:
        case SelectOptionType::Energy:
            has_area = has_index = has_pi = true;
            area = o.param0, index = o.param1, pi = o.param2;
            if (o.type == SelectOptionType::EnergyCard || o.type == SelectOptionType::Energy) energy_index = o.param3;
            if (o.type == SelectOptionType::Energy) cnt = o.param4;
            break;
        case SelectOptionType::Play: has_index = true, index = o.param0; break;
        case SelectOptionType::Attach:
        case SelectOptionType::Evolve:
            has_area = has_index = has_in_play = true;
            area = o.param0, index = o.param1, in_area = o.param2, in_index = o.param3;
            break;
        case SelectOptionType::Ability:
        case SelectOptionType::Discard:
            has_area = has_index = true;
            area = o.param0, index = o.param1;
            break;
        case SelectOptionType::Attack: attack = o.param0; break;
        case SelectOptionType::Skill: has_card = true, card = o.param0; break;
        default: break;
        }
        (void)has_index;
        int src = 0, tgt = 0, src_slot = 0, tgt_slot = 0, unused = 0;
        if (t == 7) {
            src = card_at(AREA_HAND, index, me_i, unused);
            area = AREA_HAND;
        } else if (has_in_play) {
            src = card_at(area, index, me_i, unused);
            tgt = card_at(in_area, in_index, me_i, tgt_slot);
        } else if (t == 6) {
            src = card_at(area, index, pi, src_slot);
            // energies of _pokemon(players[pi], area, index)
            const PlayerState& p = s.players[pi];
            const auto& zone_active = area == AREA_ACTIVE;
            int nz = zone_active ? (int)p.active.size() : (int)p.bench.size();
            std::vector<EnergyType> energies;
            if (index < nz) {
                int ix = index < 0 ? index + nz : index;
                CardRef ref = zone_active ? p.active[ix] : p.bench[ix];
                if (pokemon_visible(s, ref)) {
                    read_mon(s, ref, mon);
                    energies = mon.energies;
                }
            }
            int ne = (int)energies.size();
            tgt = energy_index < ne ? E.index(EnergyTypeIndex(energies[energy_index < 0 ? energy_index + ne : energy_index])) : 1;
        } else if (has_area) {
            src = card_at(area, index, pi, src_slot);
        } else if (has_card) {
            src = E.index(card);
        } else if (t == 12 || t == 13) {
            src = card_at(AREA_ACTIVE, 0, me_i, src_slot);
        }
        c[0] = std::min(t, N_OPTION_TYPES - 2);
        c[1] = src;
        c[2] = tgt;
        c[3] = src_slot;
        c[4] = tgt_slot;
        c[5] = std::min(area, N_AREAS - 1);
        c[6] = pymod(attack, N_ATTACK_BUCKETS);
        r[0] = f32(index / 60.0);
        r[1] = f32(energy_index / 4.0);
        r[2] = f32(cnt / 4.0);
        r[3] = f32(number / 10.0);
        r[4] = has_pi && pi == me_i;
        r[5] = has_pi && pi != me_i;
        r[6] = f32(ci / 40.0);
        r[7] = 1.0f;
    }
    return n;
}

// One log entry as LogJson (non-web) shows it to `pi`: the raw fields (-1 = key absent for
// playerIndex / card / card2 / head; 0 otherwise), or false if LogsJson skips it.
inline bool log_fields(const Log& log, int pi, int* f) {
    if (log.logType > LogType::Result) return false;
    std::fill(f, f + EVENT_RAW, 0);
    f[1] = f[2] = f[3] = f[8] = -1;
    auto P = [&](int i) { return log.param[i]; };
    int type = (int)log.logType;
    switch (log.logType) {
    case LogType::Shuffle:
    case LogType::HasBasicPokemon:
    case LogType::TurnStart:
    case LogType::TurnEnd:
    case LogType::DrawReverse:
        f[1] = P(0);
        break;
    case LogType::Draw:
        f[1] = P(0);
        if (P(0) == pi || pi == 2) f[2] = P(1);
        else type = (int)LogType::DrawReverse;
        break;
    case LogType::MoveCard:
        f[1] = P(0);
        f[4] = P(3), f[5] = P(4);
        if (P(5) == 0 || (P(5) == 1 && P(0) == pi) || (P(5) == 3 && pi == 0) || (P(5) == 4 && pi == 1) || pi == 2)
            f[2] = P(1);
        else
            type = (int)LogType::MoveCardReverse;
        break;
    case LogType::MoveCardReverse:
        f[1] = P(0);
        f[4] = P(1), f[5] = P(2);
        break;
    case LogType::Switch:  // cardIdActive, cardIdBench
    case LogType::Attach:  // cardId, cardIdTarget
    case LogType::Evolve:
    case LogType::Devolve:
        f[1] = P(0);
        f[2] = P(1), f[3] = P(3);
        break;
    case LogType::Change:        // cardIdBefore / cardIdAfter only
    case LogType::MoveAttached:  // cardId, cardIdBefore, cardIdAfter
        f[1] = P(0);
        if (log.logType == LogType::MoveAttached) f[2] = P(1);
        break;
    case LogType::Play:
        f[1] = P(0), f[2] = P(1);
        break;
    case LogType::Attack:
        f[1] = P(0), f[2] = P(1), f[6] = P(3);
        break;
    case LogType::HpChange:
        f[1] = P(0), f[2] = P(1), f[7] = P(3), f[9] = (bool)P(4);
        break;
    case LogType::Poisoned:
    case LogType::Burned:
    case LogType::Asleep:
    case LogType::Paralyzed:
    case LogType::Confused:
        f[1] = P(0), f[2] = P(2);
        break;
    case LogType::Coin:
        f[1] = P(0), f[8] = (bool)P(1);
        break;
    case LogType::Result:
        break;
    default:
        break;
    }
    f[0] = type;
    return true;
}

}  // namespace hs

extern "C" {

GAME_API int HsVersion() { return hs::VERSION; }

// [SIDE_SLOTS, N_SLOTS, BOARD_DIM, BOARD_CAT, OPTION_DIM, OPTION_CAT, GLOBAL_CAT, N_SCALAR,
//  N_COUNT_VECS, EVENT_DIM, EVENT_CAT (without age), EVENT_RAW, sizeof(Info)/sizeof(int)]
GAME_API int HsLayout(int* out, int n) {
    const int v[] = {hs::SIDE_SLOTS, hs::N_SLOTS,  hs::BOARD_DIM,    hs::BOARD_CAT, hs::OPTION_DIM,
                     hs::OPTION_CAT, hs::GLOBAL_CAT, hs::N_SCALAR,   hs::N_COUNT_VECS, hs::EVENT_DIM,
                     hs::EVENT_CAT,  hs::EVENT_RAW, (int)(sizeof(hs::Info) / sizeof(int))};
    int m = (int)(sizeof(v) / sizeof(int));
    for (int i = 0; i < std::min(n, m); i++) out[i] = v[i];
    return m;
}

GAME_API hs::Encoder* HsEncoderNew(const int* vocab, int n_vocab, const int* deck, int n_deck) {
    auto* e = new hs::Encoder();
    for (int i = 0; i < n_vocab; i++) e->vocab[vocab[i]] = i + 2;
    e->n_cards = n_vocab + 2;
    e->deck.assign(deck, deck + n_deck);
    return e;
}

GAME_API void HsEncoderFree(hs::Encoder* e) { delete e; }

// A new observation of a live battle (call once per state, in place of GetBattleData): consumes
// the logs for the player to act, as GetBattleData does, and reports their range. With `record`,
// it goes through GetBattleData itself, so the visualizer frames (VisualizeData) stay complete.
GAME_API int HsObserve(ApiData* data, int record, hs::Info* info) {
    if (data == nullptr || data->apiDataType != 1) return 30;
    State& state = data->state;
    hs::fill_info(state, info);
    if (record) {
        info->log_start = state.logIndex[state.selectPlayer];
        GetBattleData(data);
    } else {
        info->log_start = state.nextLogStart();
    }
    return 0;
}

// The scalars of a state, consuming nothing (log_start = -1: unknown here).
GAME_API int HsInfo(ApiData* data, long long id, hs::Info* info) {
    State* s = hs::state_of(data, id);
    if (s == nullptr) return 1;
    hs::fill_info(*s, info);
    info->log_start = -1;
    return 0;
}

// features.encode for the player to act. Returns the number of option rows, -needed if `cap` is
// too small, or a large negative error (-1000000) for a bad state.
GAME_API int HsEncode(const hs::Encoder* enc, ApiData* data, long long id, const int* picks, int npicks,
                      hs::EncodeOut* out) {
    State* s = hs::state_of(data, id);
    if (s == nullptr || enc == nullptr) return -1000000;
    return hs::encode(*enc, *s, picks, npicks, out);
}

// The log entries [start, end) of a state as LogsJson shows them to the player to act: for each
// kept entry, EVENT_RAW raw fields into `raw`, and its History row (features._event_row) into
// `num` [EVENT_DIM] and `cat` [EVENT_CAT]. Returns the number of entries written (at most cap).
GAME_API int HsEvents(const hs::Encoder* enc, ApiData* data, long long id, int start, int end, int32_t* raw,
                      float* num, int16_t* cat, int cap) {
    State* s = hs::state_of(data, id);
    if (s == nullptr || enc == nullptr) return -1;
    const int me = s->selectPlayer;
    end = std::min(end, (int)s->logs.size());
    int k = 0;
    for (int i = std::max(start, 0); i < end && k < cap; i++) {
        int* f = raw + k * hs::EVENT_RAW;
        if (!hs::log_fields(s->logs[i], me, f)) continue;
        float* nr = num + k * hs::EVENT_DIM;
        int16_t* cr = cat + k * hs::EVENT_CAT;
        nr[0] = hs::f32(f[7] / 100.0);
        nr[1] = f[8] < 0 ? 0.0f : (f[8] ? 1.0f : -1.0f);
        nr[2] = f[9] ? 1.0f : 0.0f;
        cr[0] = (int16_t)std::min(f[0], hs::N_EVENT_TYPES - 1);
        cr[1] = (int16_t)(f[1] == -1 ? 0 : (f[1] == me ? 1 : 2));
        cr[2] = (int16_t)(f[2] == -1 ? 0 : enc->index(f[2]));
        cr[3] = (int16_t)(f[3] == -1 ? 0 : enc->index(f[3]));
        cr[4] = (int16_t)std::min(f[4], hs::N_AREAS - 1);
        cr[5] = (int16_t)std::min(f[5], hs::N_AREAS - 1);
        cr[6] = (int16_t)hs::pymod(f[6], hs::N_ATTACK_BUCKETS);
        k++;
    }
    return k;
}

// Card ids of a zone of `player`, full information (hidden cards included): zone 0 hand,
// 1 prize, 2 deck, 3 discard. For training labels and the true-world search guess only.
GAME_API int HsZone(ApiData* data, long long id, int player, int zone, int* out, int cap) {
    State* s = hs::state_of(data, id);
    if (s == nullptr || player < 0 || player > 1) return -1;
    const PlayerState& p = s->players[player];
    const CardList* z = zone == 0 ? &p.hand : zone == 1 ? &p.prize : zone == 2 ? &p.deck : zone == 3 ? &p.trash : nullptr;
    if (z == nullptr) return -1;
    int n = (int)z->size();
    for (int i = 0; i < std::min(n, cap); i++) out[i] = s->getCard((*z)[i]).getMaster().cardId;
    return n;
}

// The public cards of `player` that belief.public_unseen subtracts from its deck list, as the
// player to act sees them: discard, every face-up Pokemon in play with its pre-evolutions,
// energy cards and tools, and its Stadium. Returns the count (ids written up to cap).
GAME_API int HsPublic(ApiData* data, long long id, int player, int* out, int cap) {
    State* s = hs::state_of(data, id);
    if (s == nullptr || player < 0 || player > 1) return -1;
    const PlayerState& p = s->players[player];
    int n = 0;
    auto add = [&](int cid) {
        if (n < cap) out[n] = cid;
        n++;
    };
    for (CardRef r : p.trash) add(hs::card_id(*s, r, false));
    hs::Mon mon;
    auto mons = [&](CardRef ref) {
        if (!hs::pokemon_visible(*s, ref)) return;
        hs::read_mon(*s, ref, mon);
        add(mon.id);
        for (CardRef r : mon.pre) add(hs::card_id(*s, r, false));
        for (CardRef r : mon.energy_cards) add(hs::card_id(*s, r, false));
        for (CardRef r : mon.tools) add(hs::card_id(*s, r, false));
    };
    for (CardRef r : p.active) mons(r);
    for (CardRef r : p.bench) mons(r);
    for (CardRef r : s->stadium)
        if (s->getCard(r).playerIndex == player) add(hs::card_id(*s, r, false));
    return n;
}

// The JSON observation of a live battle (what GetBattleData returns), with the logs from
// `log_start`, built on demand and consuming nothing.
GAME_API const char8_t* HsObsJson(ApiData* data, int log_start) {
    if (data == nullptr || data->apiDataType != 1) return nullptr;
    data->jsonBuilder.clear();
    ToJsonApi(data->state, data->jsonBuilder, log_start);
    return data->jsonBuilder.buf.c_str();
}

// The JSON observation of a stored search state, with the logs from `log_start` (what SearchStep
// would have returned as "observation"), consuming nothing. For tests and debugging.
GAME_API const char8_t* HsSearchObsJson(ApiData* data, long long id, int log_start) {
    State* s = hs::state_of(data, id);
    if (s == nullptr || id < 0) return nullptr;
    data->jsonBuilder.clear();
    ToJsonApi(*s, data->jsonBuilder, log_start);
    return data->jsonBuilder.buf.c_str();
}

// GetBattleData's serialized state (SerialData.data / count), without the JSON.
GAME_API const char* HsSearchInput(ApiData* data, int* count) {
    if (data == nullptr || data->apiDataType != 1) return nullptr;
    BinaryWriter& b = data->writer;
    State state;
    state.clear();
    state = data->state;
    state.erasePlayerData(state.selectPlayer);
    b.clear();
    state.serialize(b);
    b.toBase64();
    *count = (int)b.base64.size();
    return b.base64.data();
}

// SearchBegin, returning the new search id (>= 0) or -error, and filling `info`. It goes through
// the engine's SearchBegin (one JSON build per begin, which also consumes the new state's logs:
// a begun state has none before, so log_start is 0).
GAME_API long long HsSearchBeginNative(ApiData* data, const char* serialized, int count, int* myDeck, int* myPrize,
                                       int* enemyDeck, int* enemyPrize, int* enemyHand, int* enemyActive,
                                       int manualCoin, hs::Info* info) {
    if (data == nullptr || data->apiDataType != 2) return -30;
    auto& list = data->search.*get(hs::SearchListTag{});
    size_t before = list.size();
    SearchBegin(data, serialized, count, myDeck, myPrize, enemyDeck, enemyPrize, enemyHand, enemyActive, manualCoin);
    if (list.size() == before) return -1;  // an error (the JSON carries its code; see Search.begin)
    long long id = (long long)list.size() - 1;
    if (info) {
        hs::fill_info(*list[id].state, info);
        info->log_start = 0;
    }
    return id;
}

// The seeded stream of engine_seed.cpp, for the draws that would come from std::random_device
// (in a search: every shuffle, coin flip and random pick). HsStreamSet points those draws at a
// stream state; HsStreamTake hands them back to the real device and returns the state they
// left, so a caller can give each line of a search its own reproducible stream.
GAME_API void HsStreamSet(uint64_t state) {
    hs::stream = state;
    hs::seeded = true;
}

// A search context draws from its own generator unless deviceRand is on; with it on, its draws
// go through std::random_device, which here is the stream above (or the real device, unseeded).
GAME_API void HsSearchDeviceRand(ApiData* data, int on) {
    if (data != nullptr) data->game.config.deviceRand = on != 0;
}

GAME_API uint64_t HsStreamTake() {
    hs::seeded = false;
    return hs::stream;
}

// SearchStep without the JSON: returns the new search id or -error; `info` may be null.
GAME_API long long HsSearchStepNative(ApiData* data, long long searchId, int* select, int selectCount,
                                      hs::Info* info) {
    if (data == nullptr || data->apiDataType != 2) return -30;
    SearchInfo si;
    try {
        si = ApiSearchStep(data, searchId, select, selectCount);
    } catch (...) {
        si = SearchInfo::error(99);
    }
    if (si.errorCode) return -si.errorCode;
    if (info) hs::fill_info(*si.state, info);
    int start = si.state->nextLogStart();
    if (info) info->log_start = start;
    return si.searchId;
}

}  // extern "C"
