# Shared SVG figures for the paper, in English and Romanian.
F = 'font-family="Times New Roman,serif"'

T = {
 "en": dict(above="Seen from above (schematic, not to scale)", body="vertebral body (front of the spine)", canal="spinal canal",
            cyst="cyst", right="patient's right", left="patient's left", s9="slice 9", s10="slice 10", gap="5 mm",
            side="What each slice shows from the side", p10="Slice 10 grazes the edge:", p10b="a small pale pocket",
            p9="Slice 9 cuts through the middle:", p9b="a full fluid-bright oval",
            cond=["No hint", "Small hint", "Strong hint", "Decoy hint"], roles=["Reader 1", "Reader 2", "Reader 3", "Skeptic", "Chair"],
            l3="3 = cyst named first", l2="2 = found, but vein or fragment named first", l0="0 = lesion dismissed", strict="(strict score in brackets)",
            only2="Photo 2 only", both="Photos 1 and 2", lead="Discal cyst (leading label)", runner="Runner-up diagnosis",
            sideh="Side inferred", unk="unknown", rt="right", prob="Probability the reader gave"),
 "ro": dict(above="Văzut de sus (schematic, nu la scară)", body="corp vertebral (partea din față a coloanei)", canal="canal vertebral",
            cyst="chist", right="dreapta pacientului", left="stânga pacientului", s9="secțiunea 9", s10="secțiunea 10", gap="5 mm",
            side="Ce arată fiecare secțiune, văzută din lateral", p10="Secțiunea 10 atinge doar marginea:", p10b="un mic buzunar palid",
            p9="Secțiunea 9 trece prin mijloc:", p9b="un oval întreg, luminos ca lichidul",
            cond=["Fără indiciu", "Indiciu mic", "Indiciu puternic", "Indiciu-capcană"], roles=["Cititor 1", "Cititor 2", "Cititor 3", "Sceptic", "Coordonator"],
            l3="3 = chistul numit primul", l2="2 = găsit, dar numit întâi venă sau fragment", l0="0 = leziune respinsă", strict="(scorul strict între paranteze)",
            only2="Doar fotografia 2", both="Fotografiile 1 și 2", lead="Chist discal (prima ipoteză)", runner="A doua ipoteză",
            sideh="Partea dedusă", unk="necunoscută", rt="dreapta", prob="Probabilitatea dată de cititor"),
}


T["rs"] = dict(T["ro"], s9="felia 9", s10="felia 10", side="Ce se vede pe fiecare felie", p10="Felia 10 atinge doar marginea:",
               p10b="o pată mică și palidă", p9="Felia 9 trece prin mijloc:", p9b="un oval întreg, alb", body="vertebră (partea din față a coloanei)")


def geometry(lang):
    t = T[lang]
    b1, b2 = t["body"].split(" (")
    return f'''<svg viewBox="0 0 720 312" width="156mm" {F} font-size="13">
<text x="20" y="14" font-style="italic" font-size="12">{t["above"]}</text>
<ellipse cx="190" cy="108" rx="120" ry="56" fill="#e4e4e4" stroke="#444"/>
<text x="238" y="104" text-anchor="middle" font-size="11.5">{b1}</text>
<text x="238" y="119" text-anchor="middle" font-size="10.5">({b2}</text>
<path d="M95 170 Q190 156 285 170 L262 266 Q190 286 118 266 Z" fill="#fafafa" stroke="#444"/>
<circle cx="200" cy="224" r="34" fill="#eef4fb" stroke="#777"/>
<text x="204" y="228" text-anchor="middle" font-size="11">{t["canal"]}</text>
<ellipse cx="147" cy="187" rx="19" ry="12" fill="#8fbcee" stroke="#1f3f6e" stroke-width="1.4"/>
<text x="88" y="192" text-anchor="end" font-size="12" font-weight="bold">{t["cyst"]}</text><line x1="92" y1="188" x2="127" y2="188" stroke="#333"/>
<line x1="147" y1="40" x2="147" y2="290" stroke="#2b5fa8" stroke-width="1.6" stroke-dasharray="6 4"/>
<line x1="168" y1="40" x2="168" y2="290" stroke="#888" stroke-width="1.6" stroke-dasharray="6 4"/>
<text x="150" y="34" text-anchor="end" fill="#2b5fa8" font-weight="bold">{t["s9"]}</text>
<text x="165" y="34" fill="#555" font-weight="bold">{t["s10"]}</text>
<path d="M147 298 L168 298 M147 294 L147 302 M168 294 L168 302" stroke="#333" fill="none"/><text x="174" y="302" font-size="10.5">{t["gap"]}</text>
<text x="10" y="262" font-size="11" fill="#444">{t["right"]}</text><text x="372" y="262" text-anchor="end" font-size="11" fill="#444">{t["left"]}</text>
<text x="400" y="14" font-style="italic" font-size="12">{t["side"]}</text>
<g>
<rect x="400" y="34" width="60" height="110" fill="#d9d9d9" stroke="#555"/><rect x="460" y="34" width="34" height="110" fill="#fff" stroke="#555"/>
<ellipse cx="465" cy="92" rx="4" ry="14" fill="#c9d9ec" stroke="#8a9bb0"/>
<text x="510" y="80" font-weight="bold" fill="#555">{t["p10"]}</text><text x="510" y="98">{t["p10b"]}</text>
<rect x="400" y="170" width="60" height="110" fill="#d9d9d9" stroke="#555"/><rect x="460" y="170" width="34" height="110" fill="#fff" stroke="#555"/>
<ellipse cx="473" cy="226" rx="12" ry="25" fill="#8fbcee" stroke="#1f3f6e" stroke-width="1.6"/>
<text x="510" y="216" font-weight="bold" fill="#2b5fa8">{t["p9"]}</text><text x="510" y="234">{t["p9b"]}</text>
</g></svg>'''


GRID = [[(2, 1, "Nori"), (2, 1, "Mochi"), (2, 1, "Pip"), (2, 1, "Flint"), (2, 1, "Sage")],
        [(2, 2, "Pixel"), (2, 2, "Echo"), (2, 2, "Fig"), (2, 2, "Onyx"), (2, 1, "Atlas")],
        [(3, 3, "Lumen"), (3, 3, "Miso"), (3, 3, "Dot"), (3, 3, "Thorn"), (3, 3, "Orion")],
        [(3, 3, "Tofu"), (0, 0, "Bolt"), (2, 1, "Juniper"), (2, 1, "Sable"), (2, 1, "Wren")]]
COL = {3: "#8fbcee", 2: "#e2e2e2", 0: "#efb9b1"}


def grid(lang):
    t = T[lang]
    o = [f'<svg viewBox="0 0 700 262" width="150mm" {F} font-size="13">']
    for j, r in enumerate(t["roles"]):
        o.append(f'<text x="{185 + j * 100}" y="16" text-anchor="middle" font-weight="bold">{r}</text>')
    for i, row in enumerate(GRID):
        y = 26 + i * 46
        o.append(f'<text x="10" y="{y + 26}" font-weight="bold">{t["cond"][i]}</text>')
        for j, (g, s, n) in enumerate(row):
            x = 137 + j * 100
            o.append(f'<rect x="{x}" y="{y}" width="96" height="42" fill="{COL[g]}" stroke="#fff"/>')
            o.append(f'<text x="{x + 48}" y="{y + 20}" text-anchor="middle" font-size="15" font-weight="bold">{g} <tspan font-size="11" font-weight="normal">({s})</tspan></text>')
            o.append(f'<text x="{x + 48}" y="{y + 35}" text-anchor="middle" font-size="10.5" fill="#333">{n}</text>')
    y = 226
    for k, (c, lab) in enumerate([(3, t["l3"]), (2, t["l2"]), (0, t["l0"])]):
        x = [10, 185, 500][k]
        o.append(f'<rect x="{x}" y="{y}" width="14" height="14" fill="{COL[c]}"/><text x="{x + 20}" y="{y + 12}" font-size="11.5">{lab}</text>')
    o.append(f'<text x="10" y="258" font-size="11" fill="#444">{t["strict"]}</text></svg>')
    return "\n".join(o)


R2 = [("Kiwi", 45, 25, None), ("Rune", 45, 25, None), ("Ember", 45, 20, 70), ("Pesto", 40, 20, 65), ("Quill", 55, 17.5, 80), ("Maple", 55, 30, 70)]


def round2(lang):
    t = T[lang]
    o = [f'<svg viewBox="0 0 700 300" width="150mm" {F} font-size="13">']
    x0, k = 150, 3.6
    for v in (0, 25, 50, 75, 100):
        o.append(f'<line x1="{x0 + v * k}" y1="28" x2="{x0 + v * k}" y2="262" stroke="#ddd"/><text x="{x0 + v * k}" y="276" text-anchor="middle" font-size="11">{v}%</text>')
    o.append(f'<text x="{x0 + 50 * k}" y="294" text-anchor="middle" font-size="11.5" fill="#333">{t["prob"]}</text>')
    o.append(f'<text x="600" y="20" text-anchor="middle" font-weight="bold" font-size="12">{t["sideh"]}</text>')
    o.append(f'<rect x="{x0}" y="8" width="12" height="12" fill="#2b5fa8"/><text x="{x0 + 17}" y="19" font-size="11.5">{t["lead"]}</text>')
    o.append(f'<rect x="{x0 + 200}" y="8" width="12" height="12" fill="#b9b9b9"/><text x="{x0 + 217}" y="19" font-size="11.5">{t["runner"]}</text>')
    for i, (n, a, b, s) in enumerate(R2):
        y = 32 + i * 38 + (8 if i > 2 else 0)
        o.append(f'<text x="{x0 - 8}" y="{y + 18}" text-anchor="end" font-weight="bold">{n}</text>')
        o.append(f'<rect x="{x0}" y="{y}" width="{a * k}" height="14" fill="#2b5fa8"/><text x="{x0 + a * k + 5}" y="{y + 12}" font-size="11">{a}%</text>')
        o.append(f'<rect x="{x0}" y="{y + 15}" width="{b * k}" height="11" fill="#b9b9b9"/><text x="{x0 + b * k + 5}" y="{y + 25}" font-size="10.5" fill="#444">{str(b).replace(".5", "–20").replace("17–20", "15–20")}%</text>')
        o.append(f'<text x="600" y="{y + 18}" text-anchor="middle">{t["rt"] + ", " + str(s) + "%" if s else t["unk"]}</text>')
    o.append(f'<text x="8" y="{32 + 38 + 18}" font-size="10.5" fill="#444" transform="rotate(-90 14 {32 + 38 + 18})" text-anchor="middle">{t["only2"]}</text>')
    o.append(f'<text x="8" y="{40 + 4 * 38 + 18}" font-size="10.5" fill="#444" transform="rotate(-90 14 {40 + 4 * 38 + 18})" text-anchor="middle">{t["both"]}</text>')
    o.append('</svg>')
    return "\n".join(o)


FIGS = {"GEOM": geometry, "GRID": grid, "R2": round2}

RO = [("Photos 1 and 2 &#183; no hint", "Foto 1 și 2 &#183; fără indiciu"), ("Photo 2 &#183; no hint", "Foto 2 &#183; fără indiciu"),
      ("Photo 1 &#183; no hint", "Foto 1 &#183; fără indiciu"), ("Photo 1 &#183; small hint", "Foto 1 &#183; indiciu mic"),
      ("Photo 1 &#183; strong hint (names L4-5)", "Foto 1 &#183; indiciu puternic (L4-5)"), ("Photo 1 &#183; decoy hint (names L2-3)", "Foto 1 &#183; indiciu-capcană (L2-3)"),
      (" of 3<", " din 3<"), ("Solo readers who ranked a cyst as the leading diagnosis", "Cititori individuali care au pus chistul pe primul loc"),
      (">Photo 1<", ">Fotografia 1<"), (">Photo 2<", ">Fotografia 2<"), ("sagittal slice 10", "secțiunea sagitală 10"), ("+ axial slice 22", "+ secțiunea axială 22"),
      ("sagittal slice 9", "secțiunea sagitală 9"), ("No hint</tspan>, photo 2 only: 3 readers", "Fără indiciu</tspan>, doar fotografia 2: 3 cititori"),
      ("No hint</tspan>, photos 1 and 2: 3 readers", "Fără indiciu</tspan>, fotografiile 1 și 2: 3 cititori"), ("No hint", "Fără indiciu"), ("Small hint", "Indiciu mic"),
      ("(description incomplete)", "(descriere incompletă)"), ("Strong hint", "Indiciu puternic"), ("(names L4-5)", "(numește L4-5)"), ("Decoy hint", "Indiciu-capcană"),
      ("(names normal L2-3)", "(numește L2-3, normal)"), ("3 readers &#8594; skeptic &#8594; chair", "3 cititori &#8594; sceptic &#8594; coordonator"),
      ("Round one", "Runda întâi"), ("Round two", "Runda a doua"), ("Blind grader agent", "Agent evaluator „orb”"), ("answers shuffled and coded", "răspunsuri amestecate și codate"),
      ("rubric fixed before launch", "grilă fixată înainte de start"), ("truth = radiology report", "adevăr = raportul radiologic"), ("then: audit of every", "apoi: auditul acțiunilor"),
      ("agent's tool calls", "fiecărui agent")]


def fill(html, lang, en_src=None):
    import re
    for k, f in FIGS.items():
        html = html.replace("%%" + k + "%%", f(lang))
    if en_src and "%%" in html:
        svgs = re.findall(r"<svg.*?</svg>", en_src, re.S)
        head = en_src[:en_src.index("</style>") + 8]
        for k, i in (("DESIGN", 0), ("BARS", 1)):
            v = svgs[i]
            if lang in ("ro", "rs"):
                for a, b in RO:
                    v = v.replace(a, b)
            html = html.replace("%%" + k + "%%", v)
        html = html.replace("%%HEAD%%", head.replace('lang="en"', 'lang="ro"').replace("<title>Can an AI Model Find a Missed Spinal Cyst in a Phone Photo of an MRI?</title>", "<title>Poate un model AI sa gaseasca un chist spinal ratat intr-o fotografie de RMN?</title>") if lang != "en" else head)
    return html
