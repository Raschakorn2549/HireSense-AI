"""Step 6.6 — the pictures in the README, taken from the running copy of the system (stack.yml).

    .venv/Scripts/python.exe -I -B -X utf8 experiments/07-system/take_pictures.py

The copy holds nothing but the 155 synthetic resumes: no upload and no earlier conversation can get
into a picture. The real models answer, so the texts can differ a little from one time to the next.
The wait for the model plays 5 times faster in the animation (the README says so); nothing else is edited.
"""

from __future__ import annotations

import io
import sys
import time
from pathlib import Path

from PIL import Image, ImageChops
from playwright.sync_api import Page, sync_playwright

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "docs" / "images"
sys.path[:0] = [str(Path(__file__).resolve().parent)]
from live import ok, wait  # noqa: E402

PAGE = "http://127.0.0.1:18080"
SIZE = {"width": 1280, "height": 800}
GIF_WIDTH, FASTER, LAST_MS = 960, 5, 3500


def frame(page: Page) -> tuple[float, Image.Image]:
    return time.time(), Image.open(io.BytesIO(page.screenshot())).convert("RGB")


def film(page: Page, frames: list, until, seconds: float = 240) -> None:
    end = time.time() + seconds
    while True:
        frames.append(frame(page))
        if until():
            return
        if time.time() > end:
            raise TimeoutError("the page did not get there")
        page.wait_for_timeout(120)


def save_gif(frames: list, path: Path, sent: float, answered: float) -> None:
    kept: list[list] = []                                  # [picture, milliseconds]
    for n, (at, picture) in enumerate(frames):
        ms = 1000 * (frames[n + 1][0] - at) if n + 1 < len(frames) else LAST_MS
        ms /= FASTER if sent <= at < answered else 1
        # Browsers slow down frames shorter than 20 ms, so short ones are joined to the one before.
        if kept and (kept[-1][1] < 60 or ImageChops.difference(kept[-1][0], picture).getbbox() is None):
            kept[-1][1] += ms
        else:
            kept.append([picture, ms])
    small = [p.resize((GIF_WIDTH, round(p.height * GIF_WIDTH / p.width)), Image.LANCZOS) for p, _ in kept]
    few = small[::max(1, len(small) // 12)] + small[-1:]          # one palette for all, so that nothing flickers
    together = Image.new("RGB", (GIF_WIDTH, sum(p.height for p in few)))
    for n, p in enumerate(few):
        together.paste(p, (0, n * p.height))
    colours = together.quantize(128)
    small = [p.quantize(palette=colours, dither=Image.Dither.NONE) for p in small]
    times = [round(ms) for _, ms in kept]
    small[0].save(path, save_all=True, append_images=small[1:], duration=times, loop=0, optimize=True)
    print(path.name, len(small), "frames,", round(sum(times) / 1000), "s,", path.stat().st_size // 1024, "KB")


def main() -> int:
    if ok("/outbox") or ok("/agent/threads"):
        raise SystemExit("this copy was used before: start it with empty volumes")
    OUT.mkdir(exist_ok=True)
    best = ok("/jobs/job-002/candidates")[0]["resume"]
    wait(ok(f"/resumes/{best}/profile", method="POST")["task"])
    asked = ok("/ask", {"question": "Who has used TensorFlow at work?"})["task"]
    wait(asked)
    with sync_playwright() as pw:
        browser = pw.chromium.launch(channel="msedge")
        page = browser.new_context(viewport=SIZE, device_scale_factor=1.5, locale="en-GB").new_page()
        page.goto(PAGE)
        page.evaluate("localStorage.setItem('language', 'en')")

        def show(address: str) -> None:
            page.goto("about:blank")
            page.goto(f"{PAGE}/#/{address}")
            page.wait_for_load_state("networkidle")
            page.wait_for_timeout(900)

        def shot(name: str) -> None:
            page.mouse.move(0, 0)
            page.wait_for_timeout(700)
            page.screenshot(path=OUT / f"{name}.png")
            print(name, (OUT / f"{name}.png").stat().st_size // 1024, "KB", flush=True)

        show(f"resumes/{best}")
        shot("resume")
        # A job in the middle of hiring: the page shows nobody until somebody applied or was added.
        for person, status in zip(ok("/jobs/job-002/candidates"), ("interview", "shortlist", "new", "new", "rejected")):
            body = {"applied": True, "status": status} | ({"reason": "skills"} if status == "rejected" else {})
            ok(f"/jobs/job-002/candidates/{person['resume']}", body, method="PUT")
        show("match/job-002")
        shot("match")
        show("match/job-002/review/new")
        page.locator("main ul button[aria-pressed]").first.click()
        shot("review")
        show(f"ask/{asked}")
        page.locator("main button", has_text="line").first.click()
        shot("ask")

        show("assistant")
        frames: list = []
        film(page, frames, lambda: True)
        page.get_by_role("button", name="Invite R-041 to an interview").click()          # sends it at once
        sent = time.time()
        approve = page.get_by_role("button", name="Approve letter", exact=True)
        film(page, frames, lambda: approve.count() > 0, 90)
        answered = time.time()
        until = time.time() + 4                        # time to read the letter
        film(page, frames, lambda: time.time() > until)
        shot("approval")
        frames.append(frame(page))
        approve.click()
        until = time.time() + 6
        film(page, frames, lambda: time.time() > until)
        browser.close()
    save_gif(frames, OUT / "approval.gif", sent, answered)
    assert len(ok("/outbox")) == 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
