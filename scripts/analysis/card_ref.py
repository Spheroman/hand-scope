"""English card reference for the Mega Absol Box deck, read from the engine's CardImpl.h at run time.

The engine source is competition-use only: this script only reads it, and its output (card texts)
is for local use, not to be committed.

    python3 scripts/analysis/card_ref.py "path/to/ptcgProgram/CardImpl.h" > absol_cards.md
"""
import re
import sys

IDS = {112: 4, 1006: 2, 687: 2, 858: 1, 117: 1, 141: 1, 689: 1, 184: 1, 1182: 4, 1219: 4, 1227: 3, 1205: 1, 1204: 1,
       1197: 1, 1134: 4, 1122: 4, 1413: 3, 1116: 3, 1147: 2, 1097: 2, 1126: 1, 1119: 1, 1256: 2, 7: 8, 5: 2, 6: 1}
T = {"Darkness": "D", "Psychic": "P", "Fighting": "F", "Colorless": "C", "Grass": "G", "Fire": "R", "Water": "W",
     "Lightning": "L", "Metal": "M", "Dragon": "N"}

src = open(sys.argv[1], encoding="utf-8").read()
starts = [(m.start(), int(m.group(1))) for m in re.finditer(r"CreateCard\((\d+),", src)]
blocks = {}
for i, (s, cid) in enumerate(starts):
    e = starts[i + 1][0] if i + 1 < len(starts) else len(src)
    blocks.setdefault(cid, src[s:e])


def cost(c):
    out = "".join("{%s}" % T.get(x.strip(), x.strip()) for x in c.split(",") if x.strip())
    return out or "free"


for cid, n in IDS.items():
    b = blocks.get(cid)
    if not b:
        print("## id %d: not found\n" % cid)
        continue
    name = re.search(r'\.nameEn\(u8"([^"]*)"', b)
    kind = re.search(r'CreateCard\(\d+, u8"[^"]*", (\w+)', b).group(1)
    print("## %s  (x%d)" % (name.group(1) if name else cid, n))
    pk = re.search(r"\.pokemon\(([^)]*)\)", b)
    if pk:
        a = [x.strip() for x in pk.group(1).split(",")]
        wk = re.search(r"\.weakness\((\w+)\)", b)
        rs = re.search(r"\.resistance\((\w+)\)", b)
        line = "- Pokemon: %s %s, type {%s}, HP %s, retreat %s" % (a[0], a[1], T.get(a[2], a[2]), a[3], a[4])
        if wk:
            line += ", weakness {%s}" % T.get(wk.group(1), wk.group(1))
        if rs:
            line += ", resistance {%s}" % T.get(rs.group(1), rs.group(1))
        print(line)
        if a[0] == "MegaEx":
            print("- Mega Evolution Pokemon ex: your opponent takes 3 Prizes when it is Knocked Out")
        elif "Ex" in a[0]:
            print("- Pokemon ex: your opponent takes 2 Prizes when it is Knocked Out")
        for m in re.finditer(r'\.attack\(\d+, u8"[^"]*", u8"[^"]*", "([^"]*)", \{([^}]*)\}\)\s*\.textEn\(u8"([^"]*)", u8"([^"]*)"\)', b):
            dmg, c, an, tx = m.groups()
            print("- Attack **%s** [%s] %s: %s" % (an, cost(c), dmg or "-", tx))
        attacks = {m.group(3) for m in re.finditer(r'\.attack\(\d+, u8"[^"]*", u8"[^"]*", "([^"]*)", \{([^}]*)\}\)\s*\.textEn\(u8"([^"]*)"', b)}
        for m in re.finditer(r'\.textEn\(u8"([^"]*)", u8"([^"]*)"\)', b):
            if m.group(1) not in attacks:
                print("- Ability **%s**: %s" % m.groups())
    else:
        print("- %s" % kind)
        for m in re.finditer(r'\.textEn\(u8"([^"]*)"\)', b):
            print("- %s" % m.group(1))
        for m in re.finditer(r'\.textEn\(u8"([^"]*)", u8"([^"]*)"\)', b):
            print("- %s: %s" % m.groups())
    print()
