"""Makes one story video per run and (optionally) uploads it to YouTube."""
import json, os, re, subprocess, time
import numpy as np, requests, soundfile as sf
from PIL import Image, ImageDraw, ImageFont
from kokoro_onnx import Kokoro

W, H, FPS = 1080, 1920, 24
FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
MODELS = [m for m in (os.getenv("GEMINI_MODEL"), "gemini-3.5-flash-lite", "gemini-3.8-flash") if m]
VOICES = ["am_puck", "af_bella", "am_michael", "bf_emma", "bm_george", "af_nicole"]
PLACES = ["town", "house", "school", "room", "forest"]

def load(path, default):
    if not os.path.exists(path):
        return default
    with open(path, encoding="utf-8") as f:
        return json.load(f)

def save(path, data):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=1, ensure_ascii=False)

def check(s):
    assert s["title"] and len(s["parts"]) == 10, "need a title and 10 parts"
    names = {c["name"] for c in s["characters"]}
    for c in s["characters"]:
        assert re.fullmatch("#[0-9a-fA-F]{6}", c["shirt"]) and re.fullmatch("#[0-9a-fA-F]{6}", c["hair"])
    for p in s["parts"]:
        assert 6 <= len(p["scenes"]) <= 14
        for sc in p["scenes"]:
            assert sc["text"].strip() and sc["place"] in PLACES
            assert sc["speaker"] == "narrator" or sc["speaker"] in names
    return s

def new_series(old_titles):
    prompt = f"""Write an original 10-part mystery story for vertical videos, told like a game roleplay story.
Family friendly: no gore, romance, self-harm, real people, brands or existing characters.
Do not resemble these earlier stories: {old_titles[-30:]}.
Each part: 8 to 11 scenes, about 90 spoken words in total, a strong first line, a cliffhanger (part 10 resolves it).
Return only JSON:
{{"title":"...","characters":[{{"name":"...","shirt":"#rrggbb","hair":"#rrggbb"}}],
"parts":[{{"scenes":[{{"place":"one of {PLACES}","night":false,"characters":["up to 2 names"],
"speaker":"narrator or a character name","mood":"normal, happy or scared","text":"one short sentence"}}]}}]}}
Use 2 to 4 characters."""
    error = None
    for attempt in range(6):
        model = MODELS[attempt % len(MODELS)]
        try:
            r = requests.post(
                f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent",
                headers={"x-goog-api-key": os.environ["GEMINI_API_KEY"]},
                json={"contents": [{"parts": [{"text": prompt}]}],
                      "generationConfig": {"responseMimeType": "application/json"}},
                timeout=300)
            if not r.ok:
                raise RuntimeError(f"{model}: HTTP {r.status_code} {r.text[:300]}")
            parts = r.json()["candidates"][0]["content"]["parts"]
            return check(json.loads("".join(p.get("text", "") for p in parts)))
        except Exception as e:
            error = e
            print("Story attempt failed:", e)
            time.sleep(20)
    raise SystemExit(f"Could not get a story: {error}")

def person(d, x, y, c, mouth, s, mood):
    def box(a, b, e, f, col, r=20):
        d.rounded_rectangle([x+a*s, y+b*s, x+e*s, y+f*s], r*s, fill=col, outline=(25, 25, 35), width=5)
    box(-70, 250, -10, 400, (50, 60, 110)); box(10, 250, 70, 400, (50, 60, 110))
    box(-100, 60, 100, 270, c["shirt"], 45); box(-150, 75, -105, 240, c["shirt"]); box(105, 75, 150, 240, c["shirt"])
    box(-115, -150, 115, 70, (255, 214, 170), 90); box(-120, -170, 120, -75, c["hair"], 60)
    eye = 22 if mood == "scared" else 14
    for ex in (-45, 45):
        d.ellipse([x+(ex-eye)*s, y+(-45-eye)*s, x+(ex+eye)*s, y+(-45+eye)*s], fill=(25, 25, 35))
    if mood == "happy" and mouth < 8:
        d.arc([x-40*s, y-20*s, x+40*s, y+35*s], 20, 160, fill=(120, 40, 50), width=9)
    else:
        d.ellipse([x-30*s, y+10*s, x+30*s, y+(16+mouth)*s], fill=(120, 40, 50))

def background(d, place, night, shift):
    sky = (20, 24, 55) if night else (140, 205, 245)
    ground = (35, 70, 55) if night else (110, 185, 95)
    if place == "room":
        d.rectangle([0, 0, W, H], fill=(75, 65, 100) if night else (240, 220, 195))
        d.rectangle([0, 1350, W, H], fill=(140, 100, 70))
        d.rectangle([330, 800, 750, 1100], fill=sky, outline="white", width=18)
        return
    d.rectangle([0, 0, W, H], fill=sky)
    d.ellipse([820, 260, 960, 400], fill=(235, 235, 210) if night else (255, 225, 90))
    d.rectangle([0, 1350, W, H], fill=ground)
    if place == "town":
        for i, col in enumerate([(230, 110, 100), (120, 150, 220), (240, 200, 80)]):
            x = 50 + i*350 - shift
            d.rectangle([x, 900, x+280, 1350], fill=col)
            d.polygon([(x-30, 900), (x+140, 740), (x+310, 900)], fill=(100, 60, 60))
            d.rectangle([x+100, 1180, x+180, 1350], fill=(90, 60, 45))
    elif place in ("house", "school"):
        col = (240, 200, 80) if place == "house" else (195, 110, 90)
        d.rectangle([150, 850-shift, 930, 1350], fill=col)
        roof = [(100, 850-shift), (540, 650-shift), (980, 850-shift)]
        d.polygon(roof, fill=(130, 60, 60))
        for wx in (220, 450, 680):
            d.rectangle([wx, 930-shift, wx+170, 1120-shift],
                        fill=(255, 245, 160) if night else (60, 80, 120), outline="white", width=10)
    else:  # forest
        for i in range(6):
            x = i*220 - shift
            d.rectangle([x+55, 1100, x+105, 1350], fill=(90, 60, 45))
            d.polygon([(x-50, 1150), (x+80, 700+(i % 2)*120), (x+210, 1150)],
                      fill=(20, 55, 45) if night else (50, 130, 70))

def render(series, number):
    scenes = series["parts"][number]["scenes"]
    cast = {c["name"]: c for c in series["characters"]}
    voices = {n: VOICES[i % len(VOICES)] for i, n in enumerate(cast)}
    voices["narrator"] = "af_heart"
    tts = Kokoro("k.onnx", "v.bin")
    audio, counts = [], []
    for sc in scenes:
        s, sr = tts.create(sc["text"], voice=voices[sc["speaker"]], speed=1.05, lang="en-us")
        s = np.concatenate([s, np.zeros(int(sr*.25), dtype=s.dtype)])
        n = int(np.ceil(len(s)/sr*FPS))
        audio.append(np.pad(s, (0, max(0, n*sr//FPS - len(s)))))
        counts.append(n)
    sf.write("voice.wav", np.concatenate(audio), sr)
    assert sum(counts)/FPS < 178, "too long for a Short"
    big, small = ImageFont.truetype(FONT, 68), ImageFont.truetype(FONT, 40)
    ff = subprocess.Popen(
        ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}",
         "-r", str(FPS), "-i", "-", "-i", "voice.wav", "-c:v", "libx264", "-preset", "veryfast",
         "-pix_fmt", "yuv420p", "-c:a", "aac", "-af", "loudnorm=I=-15", "-ar", "48000", "video.mp4"],
        stdin=subprocess.PIPE)
    header = f"{series['title']}  |  Part {number+1}"
    for sc, n, a in zip(scenes, counts, audio):
        words = sc["text"].split()
        chunks = [" ".join(words[i:i+4]) for i in range(0, len(words), 4)]
        ends = np.cumsum([len(c) for c in chunks]) / sum(len(c) for c in chunks)
        shown = [x for x in sc.get("characters", []) if x in cast][:2]
        if sc["speaker"] in cast and sc["speaker"] not in shown:
            shown = [sc["speaker"]] + shown[:1]
        hop = len(a)//n
        for f in range(n):
            level = np.sqrt(np.mean(a[f*hop:(f+1)*hop]**2))
            im = Image.new("RGB", (W, H))
            d = ImageDraw.Draw(im)
            background(d, sc["place"], sc.get("night", False), f*30//n)
            for i, name in enumerate(shown):
                x = 540 if len(shown) == 1 else 320 + i*440
                mouth = int(min(45, level*300)) if sc["speaker"] == name else 0
                person(d, x, 1150, cast[name], mouth, 1.3 + .08*f/n, sc.get("mood"))
            text = chunks[min(int(np.searchsorted(ends, (f+1)/n)), len(chunks)-1)]
            lines = [""]
            for w in text.split():
                c = (lines[-1] + " " + w).strip()
                if d.textlength(c, font=big) < 940: lines[-1] = c
                else: lines.append(w)
            d.multiline_text((540, 500), "\n".join(lines).strip(), font=big, fill="white",
                             stroke_width=8, stroke_fill="black", anchor="mm", align="center")
            d.text((540, 170), header[:45], font=small, fill="white",
                   stroke_width=5, stroke_fill="black", anchor="mm")
            ff.stdin.write(im.tobytes())
    ff.stdin.close()
    if ff.wait() != 0:
        raise SystemExit("ffmpeg failed")

def upload(title):
    from google.oauth2.credentials import Credentials
    from googleapiclient.discovery import build
    from googleapiclient.http import MediaFileUpload
    creds = Credentials(None, refresh_token=os.environ["YT_REFRESH_TOKEN"],
                        client_id=os.environ["YT_CLIENT_ID"], client_secret=os.environ["YT_CLIENT_SECRET"],
                        token_uri="https://oauth2.googleapis.com/token")
    body = {"snippet": {"title": title[:100], "categoryId": "24",
                        "description": "An original animated story with an AI voice. #shorts #story"},
            "status": {"privacyStatus": os.getenv("PRIVACY") or "private",
                       "selfDeclaredMadeForKids": (os.getenv("MADE_FOR_KIDS") or "yes") == "yes"}}
    req = build("youtube", "v3", credentials=creds).videos().insert(
        part="snippet,status", body=body,
        media_body=MediaFileUpload("video.mp4", mimetype="video/mp4", resumable=True))
    res = None
    while res is None:
        _, res = req.next_chunk(num_retries=3)
    print("Uploaded: https://youtube.com/shorts/" + res["id"])

def main():
    state = load("series.json", {})
    history = load("history.json", [])
    if not state or state["next"] >= 10:
        series = new_series(history)
        state = {"next": 0, "series": series}
        history.append(series["title"])
        save("series.json", state); save("history.json", history)
    series, n = state["series"], state["next"]
    render(series, n)
    if os.getenv("UPLOAD") == "yes":
        upload(f"{series['title']} (Part {n+1})")
        state["next"] = n + 1
        save("series.json", state)
    else:
        print("Test run: video made, nothing uploaded.")

if __name__ == "__main__":
    main()
