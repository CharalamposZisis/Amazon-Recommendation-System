"""Μοντάζ του demo βίντεο (CPU, ffmpeg): κόβει τις αναμονές του μοντέλου και βγάζει MP4 + GIF για το README.

Από το timeline.json (app/record_demo.py) κρατά τα πρώτα `--keep-start` δευτερόλεπτα κάθε αναμονής (φαίνεται το
spinner) και το τελευταίο `--keep-end`· τα ενδιάμεσα κόβονται. Η πραγματική διάρκεια κάθε αναμονής γράφεται
στο cuts.json (για να δηλωθεί δίπλα στο βίντεο: «οι αναμονές έχουν συντομευτεί»).

Χρήση:
    python app/edit_demo.py --src demo/demo.webm --timeline demo/timeline.json --out docs/demo
Έξοδος: docs/demo.mp4, docs/demo.gif, docs/demo_cuts.json
"""
import argparse
import json
import subprocess
from pathlib import Path


def cut_intervals(timeline, keep_start, keep_end, min_wait):
    cuts, send = [], None
    for e in timeline:
        if e["event"] == "send":
            send = e
        elif e["event"] == "answer" and send is not None:
            a, b = send["t"] + keep_start, e["t"] - keep_end
            if e["t"] - send["t"] >= min_wait and b > a:
                cuts.append({"from": round(a, 2), "to": round(b, 2), "message": send["text"],
                             "real_wait_seconds": round(e["t"] - send["t"], 1)})
            send = None
    return cuts


def run(cmd):
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--timeline", required=True)
    ap.add_argument("--out", default="docs/demo")
    ap.add_argument("--keep-start", type=float, default=2.5)
    ap.add_argument("--keep-end", type=float, default=0.8)
    ap.add_argument("--min-wait", type=float, default=6.0)
    ap.add_argument("--speed", type=float, default=1.25, help="συνολική επιτάχυνση μετά το κόψιμο")
    ap.add_argument("--gif-width", type=int, default=900)
    ap.add_argument("--gif-fps", type=int, default=8)
    args = ap.parse_args()

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    cuts = cut_intervals(json.loads(Path(args.timeline).read_text(encoding="utf-8")),
                         args.keep_start, args.keep_end, args.min_wait)
    drop = "+".join(f"between(t,{c['from']},{c['to']})" for c in cuts) or "0"
    vf = f"fps=25,select='not({drop})',setpts=N/25/TB/{args.speed}"
    mp4 = out.with_suffix(".mp4")
    run(["ffmpeg", "-y", "-i", args.src, "-vf", vf + ",scale=1280:-2", "-an", "-c:v", "libx264", "-crf", "28",
         "-preset", "slow", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(mp4)])
    pal = out.parent / "palette.png"
    gvf = f"fps={args.gif_fps},scale={args.gif_width}:-1:flags=lanczos"
    run(["ffmpeg", "-y", "-i", str(mp4), "-vf", gvf + ",palettegen=stats_mode=diff", str(pal)])
    run(["ffmpeg", "-y", "-i", str(mp4), "-i", str(pal), "-lavfi", gvf + "[x];[x][1:v]paletteuse=dither=bayer:bayer_scale=4",
         str(out.with_suffix(".gif"))])
    pal.unlink()
    Path(f"{out}_cuts.json").write_text(json.dumps(cuts, indent=2, ensure_ascii=False), encoding="utf-8")
    for p in [mp4, out.with_suffix(".gif")]:
        dur = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(p)],
                             capture_output=True, text=True).stdout.strip()
        print(f"{p}: {p.stat().st_size / 1e6:.1f} MB, {float(dur or 0):.0f}s")
    print("κομμένες αναμονές:", [(c["message"], c["real_wait_seconds"]) for c in cuts])


if __name__ == "__main__":
    main()
