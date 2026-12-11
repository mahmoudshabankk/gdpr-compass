"""Assemble the 2-minute video: slide images + live app recording + narration.

Needs: docs/build/slides/*.png (docs/build_docs.py), docs/build/video/demo.webm (record_demo.py),
results/*.json, ffmpeg on PATH or FFMPEG env var. Narration uses Windows text-to-speech (System.Speech).

    python docs/video/make_video.py
Writes docs/build/video/GDPR_Compass_demo.mp4
"""
import json
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
B = ROOT / "docs" / "build"
V = B / "video"
FFMPEG = os.getenv("FFMPEG") or shutil.which("ffmpeg") or "ffmpeg"
FFPROBE = str(Path(FFMPEG).with_name("ffprobe.exe")) if FFMPEG.endswith(".exe") else "ffprobe"

ret = json.loads((ROOT / "results" / "retrieval_results.json").read_text(encoding="utf-8"))["summary"]
gen = json.loads((ROOT / "results" / "generation_summary.json").read_text(encoding="utf-8"))
events = json.loads((V / "demo_events.json").read_text(encoding="utf-8"))
ev = {e["event"]: e for e in events}


def say_pct(x):
    return f"{round(x * 100)} percent"


def tts(text, path):
    ps = ("Add-Type -AssemblyName System.Speech; $s = New-Object System.Speech.Synthesis.SpeechSynthesizer; "
          "$s.SelectVoice('Microsoft Zira Desktop'); $s.Rate = 1; "
          f"$s.SetOutputToWaveFile('{path}'); $s.Speak([IO.File]::ReadAllText('{path}.txt')); $s.Dispose()")
    Path(f"{path}.txt").write_text(text, encoding="utf-8")
    subprocess.run(["powershell", "-NoProfile", "-Command", ps], check=True)
    return duration(path)


def duration(path):
    out = subprocess.run([FFPROBE, "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(path)],
                         capture_output=True, text=True, check=True).stdout
    return float(out.strip())


def run(args):
    subprocess.run([FFMPEG, "-y", "-loglevel", "error", *args], check=True)


ENC = ["-c:v", "libx264", "-preset", "slow", "-crf", "18", "-pix_fmt", "yuv420p", "-r", "30", "-b:a", "192k", "-c:a", "aac", "-ar", "44100", "-ac", "2"]


def slide_segment(images, wav, out, pad=0.6):
    """images: list of (png, seconds or None = remaining time)."""
    total = duration(wav) + pad
    fixed = sum(s for _, s in images if s)
    inputs, filt = [], []
    for i, (png, s) in enumerate(images):
        d = s if s else max(1.0, total - fixed)
        inputs += ["-loop", "1", "-framerate", "30", "-t", f"{d:.2f}", "-i", str(png)]
        filt.append(f"[{i}:v]scale=1920:1080:flags=lanczos,setsar=1,format=yuv420p[v{i}]")
    k = len(images)
    filt.append("".join(f"[v{i}]" for i in range(k)) + f"concat=n={k}:v=1:a=0[vid]")
    filt.append(f"[{k}:a]apad=pad_dur={pad}[aud]")
    run([*inputs, "-i", str(wav), "-filter_complex", ";".join(filt), "-map", "[vid]", "-map", "[aud]",
         "-t", f"{total:.2f}", *ENC, str(out)])
    return total


def main():
    tmp = V / "tmp"
    tmp.mkdir(parents=True, exist_ok=True)
    s = lambda n: B / "slides" / f"{n:02d}.png"
    r, g, nr = ret["hybrid_rerank"]["all"], gen["hybrid_rerank"], gen["no_rag"]

    A = ("GDPR Compass helps developers and small companies answer questions about the EU's data protection regulation. "
         "Instead of searching ninety-nine articles, or trusting a chatbot that may invent article numbers, "
         "they get a short answer that cites the official text.")
    Bn = ("Building on retrieval augmented generation, BM25, dense retrieval and cross-encoder reranking, we compared four retrieval methods "
          f"and a model without retrieval. Hybrid search with reranking found the right article in the top five for {say_pct(r['hit@5'])} "
          f"of our fifty test questions, against {say_pct(ret['bm25']['all']['hit@5'])} for keyword search.")
    C = ("The official text is split into six hundred twenty-six passages, embedded with multilingual E5 and stored in Chroma D B. "
         "Each question runs through BM25 and dense search, rank fusion and a cross-encoder, locally on the CPU. "
         "Gemini answers only from the top five passages, and a second call checks every claim.")
    a1, a2, a3 = ev["easy_answered"]["answer"], ev["turkish_answered"]["answer"], ev["difficult_answered"]["answer"]
    D = [
        ("easy_typing", "Now the live app. A new question: how fast must a data breach be reported?"),
        ("easy_answered", ("The answer, seventy-two hours, cites Article thirty-three, and the source passage is shown on the right."
                           if "72" in a1 else "The answer cites the article it comes from, and the source passage is shown on the right.")),
        ("turkish_typing", "The same question in Turkish."),
        ("turkish_answered", "It answers in Turkish, from the English text, with the same citation."),
        ("difficult_typing", "A difficult case: the EU A I Act, which the GDPR does not cover."),
        ("difficult_answered", ("Instead of guessing, the assistant says that the regulation does not answer it."
                                if "do not answer" in a3 or "declined" in a3 else "Here the assistant answers from the retrieved passages.")),
    ]
    b = gen["bm25"]
    E = (f"On fifty test questions, GDPR Compass was correct {say_pct(g['answer_accuracy'])} of the time, against "
         f"{say_pct(b['answer_accuracy'])} with keyword retrieval. Gemini alone was just as accurate on this famous law, "
         f"but {say_pct(g['answers_with_source_text_shown'])} of our answers show the source text, and no unsupported claims were found. "
         "Cost: about half a dollar per thousand questions. Fast answers you can verify.")

    for name, text in (("a", A), ("b", Bn), ("c", C), ("e", E)):
        tts(text, tmp / f"{name}.wav")
    parts = []
    parts.append(slide_segment([(s(1), 4.0), (s(2), None)], tmp / "a.wav", tmp / "1.mp4"))
    parts.append(slide_segment([(s(3), 6.0), (s(4), None)], tmp / "b.wav", tmp / "2.mp4"))
    parts.append(slide_segment([(s(5), None)], tmp / "c.wav", tmp / "3.mp4"))

    # demo: trim the recording, place narration clips at the real event times
    start = max(0.0, ev["ready"]["t"] - 0.5)
    clips, cursor = [], 0.0
    for i, (key, text) in enumerate(D):
        wav = tmp / f"d{i}.wav"
        d = tts(text, wav)
        at = max(ev[key]["t"] - start + (0.4 if key.endswith("answered") else 0.0), cursor + 0.3)
        clips.append((wav, at))
        cursor = at + d
    vid_len = ev["end"]["t"] - start
    demo_len = max(vid_len, cursor + 0.8)
    inputs, filt = ["-ss", f"{start:.2f}", "-i", str(V / "demo.webm")], []
    for i, (wav, at) in enumerate(clips):
        inputs += ["-i", str(wav)]
        filt.append(f"[{i + 1}:a]adelay={int(at * 1000)}|{int(at * 1000)}[d{i}]")
    filt.append("".join(f"[d{i}]" for i in range(len(clips))) + f"amix=inputs={len(clips)}:normalize=0,apad[aud]")
    filt.append(f"[0:v]scale=1920:1080:flags=lanczos,tpad=stop_mode=clone:stop_duration={max(0, demo_len - vid_len) + 1:.2f}[vid]")
    run([*inputs, "-filter_complex", ";".join(filt), "-map", "[vid]", "-map", "[aud]", "-t", f"{demo_len:.2f}", *ENC, str(tmp / "4.mp4")])
    parts.append(demo_len)

    parts.append(slide_segment([(s(9), None)], tmp / "e.wav", tmp / "5.mp4", pad=1.0))

    lst = tmp / "concat.txt"
    lst.write_text("\n".join(f"file '{(tmp / f'{i}.mp4').as_posix()}'" for i in range(1, 6)), encoding="utf-8")
    out = V / "GDPR_Compass_demo.mp4"
    run(["-f", "concat", "-safe", "0", "-i", str(lst), "-c", "copy", str(out)])
    total = duration(out)
    names = ["problem", "literature+alternatives", "architecture", "live demo", "gain/value"]
    acc = 0.0
    for n, d in zip(names, parts):
        print(f"{acc:6.1f}s - {acc + d:6.1f}s  {n}")
        acc += d
    print(f"TOTAL {total:.1f}s -> {out}")
    if total > 120:
        print("WARNING: longer than 2:00")


if __name__ == "__main__":
    main()
