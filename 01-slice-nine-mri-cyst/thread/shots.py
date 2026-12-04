import subprocess, os, pathlib
E = r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"
here = pathlib.Path(__file__).parent.resolve()
jobs = [
    ("1_hook.png", (here / "hook.html").as_uri(), "1600,900"),
    ("2_system.png", "http://localhost:8778/?shot=%23system", "1400,1330"),
    ("3_results.png", "http://localhost:8778/?shot=%23results", "1400,1500"),
    ("4_crops.png", "http://localhost:8778/?shot=.mq", "1400,560"),
    ("5_hero.png", "http://localhost:8778/?shot=%23top", "1400,860"),
]
for name, url, size in jobs:
    subprocess.run([E, "--headless", "--disable-gpu", "--hide-scrollbars", "--force-device-scale-factor=1",
                    "--virtual-time-budget=7000", f"--window-size={size}", f"--screenshot={here / name}", url],
                   capture_output=True, timeout=90)
    print(name, os.path.getsize(here / name) // 1024 if (here / name).exists() else "MISSING")
