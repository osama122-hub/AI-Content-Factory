import asyncio
import io
import json
import math
import os
import random
import re
import subprocess
import textwrap
import time
import urllib.parse
import wave
import zipfile

import edge_tts
from google import genai
from google.genai import types
from gtts import gTTS
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import requests
import streamlit as st

st.set_page_config(page_title="AI Story & Design Studio", page_icon="🎬", layout="wide")
st.title("🎬 AI Story & Visual Studio")
st.caption("Natural Emotional Storytelling • Scenic Story Visuals • Explainer Tables • LinkedIn Visual Cards")

MODES = {
    "🎬 YouTube Long Story (16:9 Scenic + Voiceover)": {"ratio": "16:9", "static": False, "table": False},
    "📱 Instagram Reel (9:16 Vertical Story + Voiceover)": {"ratio": "9:16", "static": False, "table": False},
    "📊 Explainer Video (16:9 Visuals + Data Tables)": {"ratio": "16:9", "static": False, "table": True},
    "💼 LinkedIn Visual Post (1:1 Editorial Design Deck)": {"ratio": "1:1", "static": True, "table": True},
}

VOICE_MAP = {
    "English (Warm Storyteller - Male)": ("en-US-AndrewMultilingualNeural", "en", "com"),
    "English (Expressive Narrator - Female)": ("en-US-AvaMultilingualNeural", "en", "com"),
    "English (British Cinematic - Male)": ("en-GB-RyanNeural", "en", "co.uk"),
    "English (South Asian - Female)": ("en-IN-NeerjaNeural", "en", "co.in"),
    "Urdu (Male - Asad)": ("ur-PK-AsadNeural", "ur", "com"),
    "Urdu (Female - Uzma)": ("ur-PK-UzmaNeural", "ur", "com"),
    "Hindi (Male - Madhur)": ("hi-IN-MadhurNeural", "hi", "co.in"),
    "Hindi (Female - Swara)": ("hi-IN-SwaraNeural", "hi", "co.in"),
}

EMOTION_STYLE = {
    "warm": ("+0%", "+0Hz"),
    "emotional": ("-10%", "-3Hz"),
    "joyful": ("+10%", "+4Hz"),
    "tense": ("+8%", "-2Hz"),
    "dramatic": ("-6%", "-2Hz"),
}

def _get_font(size: int, bold: bool = False):
    paths = (
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf" if bold else "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "C:\\Windows\\Fonts\\arialbd.ttf" if bold else "C:\\Windows\\Fonts\\arial.ttf",
    )
    for p in paths:
        if os.path.exists(p):
            try:
                return ImageFont.truetype(p, size=size)
            except Exception:
                pass
    return ImageFont.load_default()

def _clean_json(raw: str) -> dict:
    txt = raw.strip()
    if txt.startswith("```"):
        txt = re.sub(r"^```[a-zA-Z]*\s*|\s*```$", "", txt).strip()
    s, e = txt.find("{"), txt.rfind("}")
    return json.loads(txt[s : e + 1])

def generate_story_plan(idea: str, mode_name: str, minutes: float, slides: int, gemini_key: str, groq_key: str) -> dict:
    cfg = MODES[mode_name]
    count = slides if cfg["static"] else max(4, min(60, int(round(minutes * 6))))

    if cfg["table"]:
        sys_prompt = (
            f"Create a {count}-part structured visual presentation for: {idea}. "
            'Return ONLY valid JSON with keys: "title", "scenes" (list of objects with: '
            '"headline" (max 6 words), "narration" (natural 20-28 word spoken explanation), '
            '"scene_visual" (detailed English visual description of the concept, zero text in image), '
            '"table_headers" (list of 2-3 short headers), "table_rows" (list of 3 rows of 2-3 short cells), '
            '"emotion" (one of: "warm", "joyful", "dramatic")).'
        )
    else:
        sys_prompt = (
            f"Write a deeply emotional, connected {count}-scene narrated story for: {idea}. "
            "Write like a master storyteller (such as Pixar or BBC Radio)—every scene must flow seamlessly from the previous sentence with warmth, sensory detail, and human feeling. "
            "Do NOT use character names as prefixes or stage brackets. Pure natural spoken storytelling. "
            'Return ONLY valid JSON with keys: "title", "scenes" (list of objects with: '
            '"narration" (22-32 words of natural, emotionally gripping spoken story), '
            '"scene_visual" (vivid English description of the scenery, atmosphere, lighting, and objects reflecting this exact moment—NO close-up talking heads, NO text), '
            '"emotion" (one of: "warm", "emotional", "joyful", "tense", "dramatic")).'
        )

    errors = list()
    if gemini_key:
        client = genai.Client(api_key=gemini_key)
        candidate_models = ["gemini-3-flash-preview", "gemini-2.5-pro", "gemini-2.5-flash-lite", "gemini-2.0-flash"]
        try:
            live = [
                m.name.replace("models/", "")
                for m in client.models.list()
                if "generateContent" in (getattr(m, "supported_actions", None) or ())
                and ("flash" in m.name.lower() or "pro" in m.name.lower())
                and "image" not in m.name.lower()
                and "tts" not in m.name.lower()
            ]
            if live:
                candidate_models = live[:5]
        except Exception:
            pass

        for m in candidate_models:
            try:
                res = client.models.generate_content(
                    model=m,
                    contents=f"Topic/Story: {idea}",
                    config=types.GenerateContentConfig(
                        system_instruction=sys_prompt,
                        temperature=0.7,
                        response_mime_type="application/json",
                    ),
                )
                if res and res.text:
                    data = _clean_json(res.text)
                    data["mode"] = mode_name
                    return data
            except Exception as e:
                errors.append(f"{m}: {str(e)[:80]}")


    if groq_key:
        try:
            r = requests.post(
                "https://groq.com",
                headers={"Authorization": f"Bearer {groq_key}", "Content-Type": "application/json"},
                json={
                    "model": "llama-3.3-70b-versatile",
                    "messages": [{"role": "system", "content": sys_prompt}, {"role": "user", "content": idea}],
                    "temperature": 0.7,
                    "response_format": {"type": "json_object"},
                },
                timeout=45,
            )
            if r.status_code == 200:
                data = _clean_json(r.json()["choices"]["message"]["content"])
                data["mode"] = mode_name
                return data
        except Exception as e:
            errors.append(str(e)[:80])

    for free_m in ("mistral", "openai-fast"):
        try:
            r = requests.post(
                "https://pollinations.ai",
                headers={"Content-Type": "application/json"},
                json={"messages": [{"role": "system", "content": sys_prompt}, {"role": "user", "content": idea}], "model": free_m, "jsonMode": True},
                timeout=60,
            )
            if r.status_code == 200 and r.text:
                data = _clean_json(r.text)
                data["mode"] = mode_name
                return data
        except Exception as e:
            errors.append(str(e)[:80])

    raise RuntimeError("Could not generate script. Please check your Gemini or Groq key. Details: " + " | ".join(errors))

def synthesize_voice(text: str, emotion: str, voice_choice: str, out_mp3: str) -> float:
    clean_txt = re.sub(r"\[[^\]]+\]|\([^)]+\)|\*[^*]+\*", "", text).strip() or "Let us continue."
    edge_voice, gtts_lang, gtts_tld = VOICE_MAP[voice_choice]
    rate, pitch = EMOTION_STYLE.get(emotion, ("+0%", "+0Hz"))

    voiced_ok = False
    try:
        async def _run():
            comm = edge_tts.Communicate(text=clean_txt, voice=edge_voice, rate=rate, pitch=pitch)
            await comm.save(out_mp3)

        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        loop.run_until_complete(_run())
        loop.close()
        if os.path.exists(out_mp3) and os.path.getsize(out_mp3) > 1200:
            voiced_ok = True
    except Exception:
        voiced_ok = False

    if not voiced_ok:
        tts = gTTS(text=clean_txt, lang=gtts_lang, tld=gtts_tld, slow=(emotion == "emotional"))
        tts.save(out_mp3)

    # Measure exact duration via ffprobe
    p = subprocess.run(
        ("ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "default=noprint_wrappers=1:nokey=1", out_mp3),
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
    )
    try:
        return max(2.5, round(float(p.stdout.strip()), 2))
    except Exception:
        return 4.0

def fetch_scene_image(prompt: str, w: int, h: int, seed: int, gemini_key: str) -> Image.Image:
    if gemini_key:
        try:
            client = genai.Client(api_key=gemini_key)
            res = client.models.generate_content(
                model="gemini-2.5-flash-image",
                contents=f"Cinematic atmospheric illustration, no text, no letters, no faces close-up: {prompt}",
                config=types.GenerateContentConfig(response_modalities=["IMAGE"]),
            )
            for cand in (getattr(res, "candidates", None) or ()):
                for part in (getattr(getattr(cand, "content", None), "parts", None) or ()):
                    if getattr(part, "inline_data", None) and part.inline_data.data:
                        return Image.open(io.BytesIO(part.inline_data.data)).convert("RGB").resize((w, h), Image.Resampling.LANCZOS)
        except Exception:
            pass

    encoded = urllib.parse.quote(f"cinematic atmospheric illustration, {prompt[:220]}, rich lighting, no text")
    for attempt, mod in enumerate(("flux", "turbo")):
        try:
            url = f"https://pollinations.ai{encoded}?width={w}&height={int(h*1.08)}&seed={seed+attempt*19}&model={mod}&nologo=true"
            r = requests.get(url, headers={"User-Agent": "Mozilla/5.0"}, timeout=45)
            if r.status_code == 200 and "image" in r.headers.get("content-type", ""):
                im = Image.open(io.BytesIO(r.content)).convert("RGB")
                return im.crop((0, 0, im.width, int(im.height * 0.92))).resize((w, h), Image.Resampling.LANCZOS)
        except Exception:
            time.sleep(1.0)

    # Rich atmospheric gradient fallback
    im = Image.new("RGB", (w, h), (18, 26, 42))
    dr = ImageDraw.Draw(im)
    for y in range(h):
        t = y / max(1, h)
        dr.line([(0, y), (w, y)], fill=(int(18 + 30 * t), int(26 + 42 * t), int(42 + 55 * t)))
    return im

def draw_story_card(bg: Image.Image, narration: str, is_vertical: bool) -> Image.Image:
    """Clean, cinema-grade bottom gradient & readable subtitle bar (no character boxes)."""
    canvas = bg.convert("RGBA")
    w, h = canvas.size
    overlay = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    dr = ImageDraw.Draw(overlay)

    # Smooth dark gradient at bottom for crystal-clear caption readability
    grad_h = int(h * 0.34)
    for i in range(grad_h):
        alpha = int(215 * (i / grad_h))
        y = h - grad_h + i
        dr.line([(0, y), (w, y)], fill=(8, 12, 20, alpha))

    font = _get_font(28 if is_vertical else 26, bold=True)
    clean_txt = re.sub(r"\[[^\]]+\]|\([^)]+\)|\*[^*]+\*", "", narration).strip()
    lines = textwrap.wrap(clean_txt, width=28 if is_vertical else 54)[:4]

    y_cursor = h - int(h * (0.22 if is_vertical else 0.19))
    for line in lines:
        bbox = dr.textbbox((0, 0), line, font=font)
        tw = bbox[2] - bbox[0]
        x = (w - tw) // 2
        dr.text((x + 2, y_cursor + 2), line, font=font, fill=(0, 0, 0, 220))
        dr.text((x, y_cursor), line, font=font, fill=(248, 250, 252, 255))
        y_cursor += 38 if is_vertical else 36

    return Image.alpha_composite(canvas, overlay).convert("RGB")

def draw_table_slide(bg: Image.Image, scene: dict, idx: int, total: int, is_square: bool) -> Image.Image:
    w, h = (1080, 1080) if is_square else (1280, 720)
    canvas = Image.new("RGB", (w, h), (248, 250, 252) if is_square else (15, 23, 42))
    dr = ImageDraw.Draw(canvas)

    hdr_h = 105
    dr.rectangle((0, 0, w, hdr_h), fill=(15, 23, 42) if is_square else (30, 58, 138))
    f_badge = _get_font(18, bold=True)
    f_title = _get_font(30, bold=True)
    dr.text((40, 18), f"PART {idx:02d} / {total:02d}", font=f_badge, fill=(56, 189, 248))
    dr.text((40, 48), str(scene.get("headline") or "Key Concept")[:46], font=f_title, fill=(255, 255, 255))

    if is_square:
        vis = bg.resize((w - 80, 360), Image.Resampling.LANCZOS)
        canvas.paste(vis, (40, hdr_h + 24))
        tx1, ty1, tx2, ty2 = 40, hdr_h + 404, w - 40, h - 40
    else:
        vis = bg.resize((500, h - hdr_h - 60), Image.Resampling.LANCZOS)
        canvas.paste(vis, (40, hdr_h + 30))
        tx1, ty1, tx2, ty2 = 570, hdr_h + 30, w - 40, h - 30

    headers = list(scene.get("table_headers") or ("Factor", "Insight"))[:3]
    rows = list(scene.get("table_rows") or (("Overview", scene.get("narration", "")[:35]),))[:3]
    cols = max(1, len(headers))
    cw = (tx2 - tx1) // cols
    rh = min(95, (ty2 - ty1) // (len(rows) + 1))

    f_th = _get_font(20, bold=True)
    f_td = _get_font(18, bold=False)
    dr.rounded_rectangle((tx1, ty1, tx2, ty1 + rh - 6), radius=10, fill=(37, 99, 235))
    for c, htxt in enumerate(headers):
        dr.text((tx1 + c * cw + 14, ty1 + 18), str(htxt)[:22], font=f_th, fill=(255, 255, 255))

    for r_i, row in enumerate(rows):
        ry = ty1 + (r_i + 1) * rh
        fill_c = (255, 255, 255) if is_square else (30, 41, 59)
        txt_c = (15, 23, 42) if is_square else (241, 245, 249)
        dr.rounded_rectangle((tx1, ry, tx2, ry + rh - 6), radius=8, fill=fill_c, outline=(148, 163, 184), width=1)
        for c in range(cols):
            val = textwrap.fill(str(row[c]) if c < len(row) else "-", width=max(12, cw // 12))
            dr.text((tx1 + c * cw + 14, ry + 14), val, font=f_td, fill=txt_c)

    return canvas

def make_ambient_music(duration: float, out_wav: str):
    sr = 22050
    t = np.linspace(0, duration, int(sr * duration), endpoint=False, dtype=np.float32)
    pad = np.zeros_like(t)
    for f in (220.0, 261.63, 329.63, 392.0):
        pad += np.sin(2 * np.pi * f * t) * 0.05
    pcm = np.clip(pad * 32767, -32767, 32767).astype(np.int16)
    with wave.open(out_wav, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())

# ---------------- UI ----------------
with st.sidebar:
    mode = st.selectbox("1. Content Format", tuple(MODES.keys()))
    cfg = MODES[mode]
    if cfg["static"]:
        slide_count = st.slider("Number of LinkedIn Slides", 3, 8, 5)
        minutes = 1.0
    else:
        slide_count = 5
        minutes = st.selectbox("Target Length (Minutes)", (0.5, 1.0, 2.0, 5.0, 10.0), index=1)
    voice_choice = st.selectbox("2. Natural Voice", tuple(VOICE_MAP.keys()))
    add_bgm = st.checkbox("Soft Background Music", value=True, disabled=cfg["static"])
    with st.expander("API Keys (Optional)"):
        gemini_key = st.text_input("Gemini API Key", value=os.environ.get("GEMINI_API_KEY", ""), type="password")
        groq_key = st.text_input("Groq API Key", value=os.environ.get("GROQ_API_KEY", ""), type="password")

idea = st.text_area("Enter your story idea or topic:", height=90, placeholder="e.g., A lonely lighthouse keeper discovers a message in a bottle from 50 years in the future...")

if st.button("🚀 Create Complete Production", type="primary", use_container_width=True):
    if not idea.strip():
        st.warning("Please enter an idea first.")
        st.stop()

    work_dir = os.path.abspath("studio_output")
    os.makedirs(work_dir, exist_ok=True)
    prog = st.progress(5, text="Writing connected story & visual plan...")

    try:
        plan = generate_story_plan(idea.strip(), mode, minutes, slide_count, gemini_key.strip(), groq_key.strip())
        scenes = plan.get("scenes") or list()
        w, h = (720, 1280) if cfg["ratio"] == "9:16" else ((1080, 1080) if cfg["ratio"] == "1:1" else (1280, 720))
        seed = random.randint(1000, 99999)

        clip_list = list()
        slide_files = list()
        total_dur = 0.0

        for idx, sc in enumerate(scenes):
            num = idx + 1
            prog.progress(10 + int((num / max(1, len(scenes))) * 80), text=f"Producing Scene {num}/{len(scenes)} (Voice + Scenic Visual)...")

            img = fetch_scene_image(sc.get("scene_visual", idea), w, h, seed + num * 31, gemini_key.strip())
            if cfg["table"]:
                card = draw_table_slide(img, sc, num, len(scenes), is_square=(cfg["ratio"] == "1:1"))
            else:
                card = draw_story_card(img, sc.get("narration", ""), is_vertical=(cfg["ratio"] == "9:16"))

            png_path = os.path.join(work_dir, f"slide_{num:02d}.png")
            card.save(png_path, "PNG")
            slide_files.append(png_path)

            if not cfg["static"]:
                mp3_path = os.path.join(work_dir, f"vox_{num:02d}.mp3")
                dur = synthesize_voice(sc.get("narration", ""), sc.get("emotion", "warm"), voice_choice, mp3_path)
                total_dur += dur
                clip_mp4 = os.path.join(work_dir, f"clip_{num:02d}.mp4")

                vf = f"scale={int(w*1.08)}:{int(h*1.08)},zoompan=z='min(zoom+0.0006,1.06)':x='iw/2-(iw/zoom/2)':y='ih/2-(ih/zoom/2)':d={int(dur*24)}:s={w}x{h}:fps=24,format=yuv420p"
                subprocess.run(
                    ("ffmpeg", "-y", "-loop", "1", "-i", png_path, "-i", mp3_path, "-vf", vf, "-c:v", "libx264", "-preset", "ultrafast", "-crf", "22", "-c:a", "aac", "-ar", "44100", "-ac", "2", "-b:a", "192k", "-t", str(dur), clip_mp4),
                    stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True,
                )
                clip_list.append(os.path.abspath(clip_mp4).replace(chr(92), "/"))

        if cfg["static"]:
            zip_out = os.path.join(work_dir, "linkedin_slides.zip")
            with zipfile.ZipFile(zip_out, "w") as zf:
                for sp in slide_files:
                    zf.write(sp, os.path.basename(sp))
            prog.progress(100, text="Done!")
            st.success(f"💼 LinkedIn Visual Deck Ready: **{plan.get('title', 'Visual Post')}**")
            with open(zip_out, "rb") as f:
                st.download_button("⬇️ Download All Slides (ZIP)", f, "linkedin_slides.zip", "application/zip", type="primary")
            cols = st.columns(min(3, len(slide_files)))
            for i, sp in enumerate(slide_files):
                cols[i % len(cols)].image(sp, caption=f"Slide {i+1}", use_container_width=True)
        else:
            prog.progress(92, text="Combining scenes & mastering audio...")
            concat_txt = os.path.join(work_dir, "concat.txt")
            with open(concat_txt, "w", encoding="utf-8") as cf:
                for cp in clip_list:
                    cf.write(f"file '{cp}'\n")

            merged_mp4 = os.path.join(work_dir, "merged.mp4")
            subprocess.run(("ffmpeg", "-y", "-f", "concat", "-safe", "0", "-i", concat_txt, "-c", "copy", merged_mp4), stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)

            final_mp4 = os.path.join(work_dir, "final_story.mp4")
            if add_bgm:
                bgm_wav = os.path.join(work_dir, "bgm.wav")
                make_ambient_music(total_dur + 1.0, bgm_wav)
                subprocess.run(
                    ("ffmpeg", "-y", "-i", merged_mp4, "-i", bgm_wav, "-filter_complex", "[0:a]volume=1.4[v];[1:a]volume=0.15[m];[v][m]amix=inputs=2:duration=first:normalize=0[a]", "-map", "0:v", "-map", "[a]", "-c:v", "copy", "-c:a", "aac", "-b:a", "192k", final_mp4),
                    stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True,
                )
            else:
                os.replace(merged_mp4, final_mp4)

            prog.progress(100, text="Complete!")
            st.success(f"🎉 Video Ready: **{plan.get('title', 'Story')}**")
            st.video(final_mp4)
            with open(final_mp4, "rb") as vf:
                st.download_button("⬇️ Download Final MP4", vf, "final_story.mp4", "video/mp4", type="primary")

    except Exception as err:
        st.error(f"Stopped: {err}")
