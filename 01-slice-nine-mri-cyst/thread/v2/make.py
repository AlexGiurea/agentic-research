"""Builds the X thread cards (dark, drawn from scratch) and screenshots them with headless Edge."""
import math, os, pathlib, subprocess

HERE = pathlib.Path(__file__).parent.resolve()
EDGE = r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"
P1 = "../../showcase/reveal/own_photo1.png"   # slice 10, ringed
P2 = "../../showcase/reveal/own_photo2.png"   # slice 9, ringed

CSS = """
*{box-sizing:border-box}
body{margin:0;width:1600px;height:900px;overflow:hidden;position:relative;color:#eef0f4;font-family:'Space Grotesk',sans-serif;
 background:radial-gradient(1100px 700px at 78% 45%,#101a2c 0,#06080c 62%)}
body:before{content:"";position:absolute;inset:0;background:
 repeating-linear-gradient(90deg,transparent 0 79px,rgba(255,255,255,.028) 79px 80px),
 repeating-linear-gradient(0deg,transparent 0 79px,rgba(255,255,255,.028) 79px 80px)}
.m{font-family:'JetBrains Mono',monospace;letter-spacing:.14em;text-transform:uppercase;font-size:15px;color:#8a93a3}
.tag{position:absolute;left:72px;top:60px;display:flex;gap:14px;align-items:center}
.tag i{width:11px;height:11px;border-radius:50%;background:#ffb224;box-shadow:0 0 0 5px rgba(255,178,36,.18)}
.pg{position:absolute;right:72px;top:60px}
h1{position:absolute;left:72px;top:112px;margin:0;font-weight:500;font-size:68px;line-height:1.04;letter-spacing:-.025em;max-width:1300px}
h1 em{font-family:'Instrument Serif',serif;font-style:italic;font-weight:400;color:#ffb224;letter-spacing:0;font-size:1.1em}
.am{color:#ffb224}.cy{color:#5bd0ff}.rd{color:#ff6b6b}.mu{color:#8a93a3}
.frame{position:absolute;border-radius:22px;overflow:hidden;border:1px solid #232b3b;background:#000;box-shadow:0 40px 90px -30px #000}
.frame img{width:100%;height:100%;object-fit:cover;display:block;filter:contrast(1.08) saturate(.6)}
.frame .lb{position:absolute;left:14px;top:14px;background:rgba(6,8,12,.82);padding:7px 11px;border-radius:99px;font-size:13px;color:#eef0f4}
.big{font-size:150px;font-weight:500;line-height:.9;letter-spacing:-.04em}
.big small{font-size:.42em;color:#5b6475;letter-spacing:-.02em}
.sub{font-size:27px;line-height:1.3;color:#c3c9d4;max-width:520px;margin-top:14px}
.card{position:absolute;border:1px solid #232b3b;border-radius:22px;background:rgba(14,19,29,.78);padding:30px 34px}
.q{font-family:'Instrument Serif',serif;font-style:italic;font-size:40px;line-height:1.15;color:#eef0f4}
.dot{display:inline-block;width:22px;height:22px;border-radius:50%;background:#2a3346;margin-right:8px}
.dot.a{background:#ffb224;box-shadow:0 0 14px rgba(255,178,36,.6)}.dot.c{background:#5bd0ff}.dot.r{background:#ff6b6b;box-shadow:0 0 14px rgba(255,107,107,.5)}.dot.w{background:#dfe4ec}
.foot{position:absolute;left:72px;bottom:52px}
"""
HEAD = ("<!DOCTYPE html><html><head><meta charset='utf-8'>"
        "<link href='https://fonts.googleapis.com/css2?family=Instrument+Serif:ital@0;1&family=JetBrains+Mono:wght@400;500"
        "&family=Space+Grotesk:wght@400;500;600&display=swap' rel='stylesheet'><style>" + CSS + "</style></head><body>")
FOOT = "<div class='m foot'>Agentic research №01 · Slice Nine</div>"


def dots(classes, style=""):
    return "".join('<span class="dot %s" style="%s"></span>' % (c, style) for c in classes)


def page(n, title, body, extra_css=""):
    return (HEAD + f"<style>{extra_css}</style><div class='m tag'><i></i>Vibe research · study 01</div>"
            f"<div class='m pg'>{n:02d}</div><h1>{title}</h1>{body}{FOOT}</body></html>")


# ---------- 1. hook ----------
def hook():
    cx, cy = 1139, 470
    rays = ""
    for i in range(28):
        r, c = divmod(i, 7)
        x, y = 96 + c * 62, 104 + r * 62
        hot = i >= 22
        col = "#ffb224" if hot else "#5bd0ff"
        op = .85 if hot else .22
        mx, my = (x + cx) / 2, y - 60 + r * 40
        rays += f"<path d='M{x},{y} Q{mx},{my} {cx},{cy}' fill='none' stroke='{col}' stroke-width='{1.6 if hot else 1}' opacity='{op}'/>"
        rays += f"<circle cx='{x}' cy='{y}' r='{9 if hot else 7}' fill='{col}' opacity='{1 if hot else .75}'/>"
    slices = ""
    for i in range(19):
        x = 800 + i * 42
        on = i == 8
        slices += f"<line x1='{x}' x2='{x}' y1='0' y2='900' stroke='{'#ffb224' if on else '#ffffff'}' stroke-width='{2 if on else 1}' opacity='{.9 if on else .1}'/>"
    rings = "".join(f"<circle cx='{cx}' cy='{cy}' r='{r}' fill='none' stroke='#ffb224' stroke-width='1.2' opacity='{o}'/>"
                    for r, o in [(74, .95), (118, .5), (176, .28), (250, .16), (340, .09)])
    body = f"""
<div style="position:absolute;left:720px;top:-30px;width:880px;height:990px;-webkit-mask-image:linear-gradient(90deg,transparent 0,#000 26%,#000 100%),linear-gradient(0deg,transparent 0,#000 18%);-webkit-mask-composite:source-in">
 <img src="{P2}" style="width:100%;height:100%;object-fit:cover;filter:contrast(1.15) saturate(.3) brightness(.92)"></div>
<svg width="1600" height="900" style="position:absolute;inset:0">{slices}{rays}{rings}
 <circle cx="{cx}" cy="{cy}" r="74" fill="rgba(255,178,36,.07)"/>
 <path d="M{cx+74},{cy} H1390 V300" fill="none" stroke="#ffb224" stroke-width="1.4"/>
</svg>
<div class="card" style="left:1250px;top:196px;padding:16px 20px;border-color:#ffb224;background:rgba(6,8,12,.86)">
 <div class="m am" style="font-size:13px">Discal cyst · 17 × 9 mm</div>
 <div style="font-size:22px;margin-top:6px">missed on the first read</div></div>
<div class="m" style="position:absolute;left:1158px;top:842px;color:#ffb224">slice 09 / 19</div>
<div style="position:absolute;left:72px;bottom:120px">
 <div class="m" style="margin-bottom:22px">Blind study · 28 Claude Fable 5.2 agents · phone photos of an MRI</div>
 <div style="font-size:112px;font-weight:500;line-height:.96;letter-spacing:-.035em">28 AI agents.<br>One <span style="font-family:'Instrument Serif',serif;font-style:italic;font-weight:400;color:#ffb224;letter-spacing:-.01em">missed</span> cyst.</div>
</div>"""
    return (HEAD + "<div class='m tag'><i></i>Vibe research · study 01</div>" + body + FOOT + "</body></html>")


# ---------- 2. backstory ----------
def story():
    steps = [("01", "First read", "“Three herniated discs.”", "mu"),
             ("02", "Second doctor", "Scrolls one image over. Finds a cyst pressing on a nerve.", "am"),
             ("03", "My question", "Would an AI have caught it from a phone photo of the screen?", "cy")]
    cards = "".join(
        f"<div class='card' style='left:{72 + i * 400}px;top:420px;width:372px;height:330px'><div class='m {c}'>{n} · {t}</div>"
        f"<div style='font-size:32px;line-height:1.22;margin-top:22px'>{d}</div></div>" for i, (n, t, d, c) in enumerate(steps))
    body = f"""{cards}
<div class="frame" style="left:1290px;top:300px;width:250px;height:450px"><img src="{P2}"><div class="lb m">the cyst</div></div>
<div class="sub" style="position:absolute;left:72px;top:290px;max-width:1100px">A 23-year-old with weeks of back pain. Same scan, two readings. All I had were two phone photos of the viewer.</div>"""
    return page(2, "One scan, <em>two</em> answers.", body)


# ---------- 3. setup ----------
def setup():
    rows = [("No hint", "just the photo and a neutral question", 5, "w"),
            ("Small hint", "“three hernias may be incomplete”", 5, "w"),
            ("Strong hint", "told which level to look at", 5, "c"),
            ("Wrong hint", "pointed at a healthy disc, on purpose", 5, "r"),
            ("Next slice, no hint", "six fresh readers in round two", 6, "a"),
            ("Blind graders", "had the radiologist's report, not the team names", 2, "w")]
    h = ""
    for i, (t, d, n, c) in enumerate(rows):
        y = 300 + i * 84
        h += (f"<div style='position:absolute;left:72px;top:{y}px;width:1456px;height:70px;border-top:1px solid #1c2433;display:flex;align-items:center'>"
              f"<div style='width:330px;font-size:30px'>{t}</div><div style='width:250px'>{dots([c] * n)}</div>"
              f"<div style='font-size:24px;color:#8a93a3'>{d}</div></div>")
    body = h + "<div class='m' style='position:absolute;right:72px;bottom:52px;color:#c3c9d4'>each agent alone · fresh memory · own folder</div>"
    return page(3, "28 agents. <em>Nobody</em> knew the answer.", body)


# ---------- 4. result 1 ----------
def r1():
    body = f"""
<div class="frame" style="left:72px;top:290px;width:470px;height:500px"><img src="{P1}"><div class="lb m">photo 1 · slice 10</div></div>
<div style="position:absolute;left:610px;top:300px"><div class="big">19<small>/20</small></div><div class="sub" style="max-width:400px">answers boxed the exact spot where the cyst sits.</div></div>
<div style="position:absolute;left:1090px;top:300px"><div class="big rd">0<small>/3</small></div><div class="sub" style="max-width:400px">unhinted readers called it a cyst.</div></div>
<div class="card" style="left:610px;top:610px;width:918px"><div class="m">What they said instead</div>
 <div class="q" style="margin-top:12px">“Probably a normal vein. A cyst is possible.”</div></div>"""
    return page(4, "They <em>saw</em> it. They couldn't name it.", body)


# ---------- 5. result 2 ----------
def r2():
    body = f"""
<div class="frame" style="left:72px;top:290px;width:400px;height:450px"><img src="{P1}"><div class="lb m">slice 10</div></div>
<div class="frame" style="left:620px;top:290px;width:400px;height:450px;border-color:#ffb224"><img src="{P2}"><div class="lb m am">slice 9</div></div>
<svg width="1600" height="900" style="position:absolute;inset:0"><path d="M486,515 H606" stroke="#ffb224" stroke-width="2"/><path d="M606,515 l-12,-7 v14z" fill="#ffb224"/></svg>
<div class="m am" style="position:absolute;left:512px;top:480px">5 mm</div>
<div style="position:absolute;left:72px;top:756px;font-size:24px" class="mu">“probably a vein” · 0 of 3</div>
<div style="position:absolute;left:620px;top:756px;font-size:24px" class="am">“discal cyst” · 6 of 6</div>
<div style="position:absolute;left:1100px;top:290px"><div class="big am">6<small>/6</small></div>
 <div class="sub" style="max-width:420px">fresh agents, zero hints, all named a cyst and picked it as the cause of the pain.</div>
 <div class="m" style="margin-top:34px;line-height:1.9">same model<br>same question<br><span class="am">different slice</span></div></div>"""
    return page(5, "One slice over, <em>everyone</em> got it.", body)


# ---------- 6. bread loaf ----------
def loaf():
    n, gap, x0, top, bot, cy = 19, 44, 96, 330, 700, 515
    rx, ry = 36, 96
    cx = x0 + 8 * gap + 9
    s = f"<ellipse cx='{cx}' cy='{cy}' rx='{rx}' ry='{ry}' fill='rgba(255,178,36,.14)' stroke='#ffb224' stroke-dasharray='4 5'/>"
    for i in range(n):
        x = x0 + i * gap
        d = abs(x - cx)
        f = math.sqrt(1 - (d / rx) ** 2) if d < rx else 0
        col = "#ffb224" if i == 8 else ("#5bd0ff" if i == 9 else "#2c3649")
        s += f"<line x1='{x}' x2='{x}' y1='{top}' y2='{bot}' stroke='{col}' stroke-width='{3 if i in (8, 9) else 2}' stroke-linecap='round'/>"
        if f:
            s += f"<line x1='{x}' x2='{x}' y1='{cy - ry * f}' y2='{cy + ry * f}' stroke='#ffb224' stroke-width='7' stroke-linecap='round'/>"
    s += (f"<text x='{x0 + 8 * gap}' y='{bot + 34}' text-anchor='middle' font-family='JetBrains Mono' font-size='17' fill='#ffb224'>9</text>"
          f"<text x='{x0 + 9 * gap}' y='{bot + 34}' text-anchor='middle' font-family='JetBrains Mono' font-size='17' fill='#5bd0ff'>10</text>"
          f"<text x='{x0}' y='{bot + 34}' text-anchor='middle' font-family='JetBrains Mono' font-size='17' fill='#5b6475'>1</text>"
          f"<text x='{x0 + 18 * gap}' y='{bot + 34}' text-anchor='middle' font-family='JetBrains Mono' font-size='17' fill='#5b6475'>19</text>")
    body = f"""<svg width="1600" height="900" style="position:absolute;inset:0">{s}</svg>
<div class="m" style="position:absolute;left:96px;top:290px">19 slices · 5 mm apart · the cyst lives in one</div>
<div class="card" style="left:990px;top:300px;width:538px;border-color:#ffb224"><div class="m am">Slice 9 · through the middle</div>
 <div style="font-size:30px;margin-top:10px">The whole cyst is on screen.</div><div class="mu" style="font-size:23px;margin-top:6px">6 of 6 readers named it.</div></div>
<div class="card" style="left:990px;top:520px;width:538px;border-color:#5bd0ff"><div class="m cy">Slice 10 · just the edge</div>
 <div style="font-size:30px;margin-top:10px">Only a pale rim shows.</div><div class="mu" style="font-size:23px;margin-top:6px">Readers found it and called it a vein.</div></div>"""
    return page(6, "An MRI is a <em>loaf of bread.</em>", body)


# ---------- 7. surprises ----------
def surprises():
    teams = [("No hint", 2, 2), ("Small hint", 2, 2), ("Strong hint", 3, 3), ("Wrong hint", 3, 2)]
    rows = "".join(
        f"<div style='display:flex;align-items:center;height:56px;border-top:1px solid #1c2433;font-size:23px'><div style='width:190px'>{t}</div>"
        f"<div style='width:170px'>{dots(['w' if k < b else '' for k in range(3)])}</div>"
        f"<div>{dots([('r' if tm < b else 'w') if k < tm else '' for k in range(3)])}</div></div>"
        for t, b, tm in teams)
    body = f"""
<div class="card" style="left:72px;top:290px;width:700px;height:480px"><div class="m rd">01 · a confident wrong hint works</div>
 <div style="margin-top:34px">{dots('rrwww', 'width:64px;height:64px;margin-right:18px')}</div>
 <div style="font-size:34px;line-height:1.2;margin-top:30px">2 of 5 agents followed the decoy to a <span class="rd">healthy disc.</span></div>
 <div class="mu" style="font-size:23px;margin-top:14px">One reader ignored it and still called the cyst.</div></div>
<div class="card" style="left:812px;top:290px;width:716px;height:480px"><div class="m cy">02 · teams didn't beat solo agents</div>
 <div style="display:flex;font-size:14px;margin-top:26px" class="m"><div style="width:190px"></div><div style="width:170px">best reader</div><div>team answer</div></div>
 {rows}
 <div class="mu" style="font-size:23px;margin-top:14px;border-top:1px solid #1c2433;padding-top:14px">The skeptic and chair never added a point, and once removed one.</div></div>"""
    return page(7, "Two things I <em>didn't</em> expect.", body)


# ---------- 8. definition ----------
def definition():
    body = """
<div style="position:absolute;left:72px;top:250px;font-size:150px;font-weight:500;letter-spacing:-.04em;line-height:1">vibe research</div>
<div class="m" style="position:absolute;left:80px;top:420px;font-size:19px">/vaɪb rɪˈsɜːtʃ/ · noun</div>
<div class="q" style="position:absolute;left:72px;top:480px;font-size:52px;max-width:1300px">You bring the question. A team of AI agents does the legwork. The design keeps them honest.</div>
<div style="position:absolute;left:72px;top:700px;display:flex;gap:16px">
 <div class="card m" style="position:static;padding:16px 22px;color:#eef0f4">blind readers</div>
 <div class="card m" style="position:static;padding:16px 22px;color:#eef0f4">decoy hints</div>
 <div class="card m" style="position:static;padding:16px 22px;color:#eef0f4">a rule fixed in advance</div>
 <div class="card m" style="position:static;padding:16px 22px;color:#eef0f4">a blind grader</div></div>"""
    return page(8, "", body)


PAGES = [("1_hook", hook), ("2_story", story), ("3_setup", setup), ("4_result1", r1), ("5_result2", r2),
         ("6_loaf", loaf), ("7_surprises", surprises), ("8_definition", definition)]
for name, fn in PAGES:
    f = HERE / f"{name}.html"
    f.write_text(fn(), encoding="utf-8")
    out = HERE / f"{name}.png"
    subprocess.run([EDGE, "--headless", "--disable-gpu", "--hide-scrollbars", "--force-device-scale-factor=1",
                    "--virtual-time-budget=6000", "--window-size=1600,900", f"--screenshot={out}", f.as_uri()],
                   capture_output=True, timeout=90)
    print(name, os.path.getsize(out) // 1024 if out.exists() else "MISSING")
