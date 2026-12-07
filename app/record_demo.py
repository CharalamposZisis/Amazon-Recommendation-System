"""Αυτόματη εγγραφή demo βίντεο της εφαρμογής chat (χωρίς άνθρωπο).

Ένας headless browser (Playwright/Chromium) ανοίγει την εφαρμογή Streamlit που ήδη τρέχει, γράφει τα μηνύματα
σαν χρήστης και καταγράφει βίντεο. Γράφει και timeline.json με τις στιγμές αποστολής/απάντησης, ώστε το
μοντάζ (κόψιμο των αναμονών) να γίνει μετά με ffmpeg.

Χρήση (GPU, Kaggle: notebooks/kaggle_07_demo_video.ipynb):
    streamlit run app/streamlit_app.py --server.port 8501 --server.headless true &
    python app/record_demo.py --url http://localhost:8501 --out demo
Έξοδος: demo/demo.webm, demo/timeline.json, demo/screens/NN_{a,b}.png (στιγμιότυπα για την εργασία)
"""
import argparse
import json
import shutil
import time
from pathlib import Path

from playwright.sync_api import sync_playwright

# Κάθε λίστα = μία συζήτηση· ανάμεσα πατιέται «Νέα συζήτηση»
SCRIPT = [
    ["I want wireless earbuds for running", "and they should be waterproof"],
    ["iphone 13 case without magnet"],
    ["I'm looking for a gift"],
]
SIZE = {"width": 1280, "height": 800}
CHAT_INPUT = '[data-testid="stChatInputTextArea"]'
MESSAGE = '[data-testid="stChatMessage"]'
SPINNER = '[data-testid="stSpinner"]'


def wait_ready(page, timeout_min):
    """Το chat input εμφανίζεται μόνο αφού φορτώσει το μοντέλο (get_assistant πριν από το st.chat_input)."""
    page.wait_for_selector(CHAT_INPUT, timeout=timeout_min * 60_000)


def send(page, text, log, t0, shot=None):
    n = page.locator(MESSAGE).count()
    box = page.locator(CHAT_INPUT)
    box.click()
    page.keyboard.type(text, delay=60)
    time.sleep(0.6)
    page.keyboard.press("Enter")
    log.append({"t": round(time.time() - t0, 2), "event": "send", "text": text})
    # απάντηση έτοιμη: +2 μηνύματα (χρήστη και βοηθού), το spinner εμφανίστηκε και έφυγε
    page.wait_for_function(f"document.querySelectorAll('{MESSAGE}').length >= {n + 2}", timeout=600_000)
    try:
        page.wait_for_selector(SPINNER, state="attached", timeout=30_000)
    except Exception:  # πολύ γρήγορη απάντηση (π.χ. διευκρινιστική ερώτηση): το spinner δεν προλάβαμε να το δούμε
        pass
    page.wait_for_selector(SPINNER, state="detached", timeout=600_000)
    log.append({"t": round(time.time() - t0, 2), "event": "answer", "text": text})
    time.sleep(1.5)
    if shot:
        page.screenshot(path=f"{shot}_a.png")
    page.mouse.move(SIZE["width"] * 0.6, SIZE["height"] * 0.5)
    for _ in range(4):  # αργό scroll για να φανούν η εξήγηση και ο πίνακας προϊόντων
        page.mouse.wheel(0, 350)
        time.sleep(1.2)
    if shot:
        page.screenshot(path=f"{shot}_b.png")
    time.sleep(2.5)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="http://localhost:8501")
    parser.add_argument("--out", default="demo")
    parser.add_argument("--load-timeout-min", type=int, default=20)
    args = parser.parse_args()
    out = Path(args.out)
    (out / "screens").mkdir(parents=True, exist_ok=True)

    with sync_playwright() as p:
        browser = p.chromium.launch()
        # 1. ζέσταμα χωρίς εγγραφή: φορτώνει το μοντέλο (cache της Streamlit) και κάνει μία απάντηση
        warm = browser.new_page(viewport=SIZE)
        warm.goto(args.url)
        wait_ready(warm, args.load_timeout_min)
        send(warm, "test", [], time.time())
        warm.close()
        print("μοντέλο φορτωμένο, ξεκινά η εγγραφή", flush=True)

        # 2. εγγραφή σε καθαρή συνεδρία (νέο session state, ίδιο φορτωμένο μοντέλο)
        ctx = browser.new_context(viewport=SIZE, record_video_dir=str(out / "raw"), record_video_size=SIZE,
                                  device_scale_factor=1)
        page = ctx.new_page()
        t0 = time.time()
        log = []
        page.goto(args.url)
        wait_ready(page, 5)
        time.sleep(2.5)
        try:
            for i, convo in enumerate(SCRIPT):
                if i:
                    page.get_by_role("button", name="New conversation").click()
                    log.append({"t": round(time.time() - t0, 2), "event": "reset"})
                    time.sleep(2)
                for msg in convo:
                    k = len([e for e in log if e["event"] == "answer"]) + 1
                    send(page, msg, log, t0, shot=str(out / "screens" / f"{k:02d}"))
                    print(f"  ✔ {msg}", flush=True)
        except Exception as e:  # κράτα ό,τι γράφτηκε μέχρι εκεί και ένα στιγμιότυπο για διάγνωση
            page.screenshot(path=str(out / "error.png"))
            print("ΣΦΑΛΜΑ στην εγγραφή:", repr(e), flush=True)
        time.sleep(2)
        video = page.video.path()
        ctx.close()
        browser.close()

    shutil.move(video, out / "demo.webm")
    shutil.rmtree(out / "raw", ignore_errors=True)
    (out / "timeline.json").write_text(json.dumps(log, indent=2, ensure_ascii=False), encoding="utf-8")
    print("βίντεο →", out / "demo.webm")


if __name__ == "__main__":
    main()
