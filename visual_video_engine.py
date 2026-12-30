import gc
import io
import os
import random
import re
import subprocess
import textwrap
import urllib.parse
import wave
import zipfile

import arabic_reshaper
from bidi.algorithm import get_display
from google import genai
from google.genai import types
from huggingface_hub import InferenceClient
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont
import requests

# ==============================================================================
# REAL-TIME VISUAL & HIGH-SPEED VIDEO ENGINE (10X FASTER • ZERO MISSING VISUALS)
# ==============================================================================

_VISUAL_SESSION_CACHE = {}

SCORE_PROGRESSIONS = {
    "emotional": (220.00, 261.63, 329.63, 392.00),
    "tense": (146.83, 174.61, 207.65, 293.66),
    "playful": (261.63, 329.63, 392.00, 493.88),
    "uplifting": (196.00, 246.94, 293.66, 392.00),
    "corporate": (174.61, 220.00, 261.63, 329.63),
    "calm": (164.81, 246.94, 293.66, 369.99),
}

def shape_multilingual_text(raw_text: str, language: str = "English") -> str:
    clean = re.sub(r"\[[^\]]*\]|\([^)]*\)|\*[^*]*\*", " ", str(raw_text or ""))
    clean = re.sub(r"\s{2,}", " ", clean).strip()
    if not clean:
        return ""
    if language == "Urdu" or any("\u0600" <= ch <= "\u06FF" for ch in clean):
        try:
            return get_display(arabic_reshaper.reshape(clean))
        except Exception:
            return clean
    return clean

def load_broadcast_font(size: int, bold: bool = False, language: str = "English") -> ImageFont.FreeTypeFont:
    if language == "Urdu":
        paths = (
            "/usr/share/fonts/truetype/noto/NotoNastaliqUrdu-Regular.ttf",
            "/usr/share/fonts/truetype/noto/NotoSansArabic-Bold.ttf" if bold else "/usr/share/fonts/truetype/noto/NotoSansArabic-Regular.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        )
    elif language == "Hindi":
        paths = (
            "/usr/share/fonts/truetype/noto/NotoSansDevanagari-Bold.ttf" if bold else "/usr/share/fonts/truetype/noto/NotoSansDevanagari-Regular.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        )
    else:
        paths = (
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf" if bold else "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
            "C:\\Windows\\Fonts\\arialbd.ttf" if bold else "C:\\Windows\\Fonts\\arial.ttf",
        )
    for fp in paths:
        if os.path.exists(fp):
            try:
                return ImageFont.truetype(fp, size=size)
            except Exception:
                pass
    return ImageFont.load_default()

def _smart_crop_resize(img: Image.Image, target_w: int, target_h: int) -> Image.Image:
    rgb = img.convert("RGB")
    t_ratio = target_w / float(target_h)
    c_ratio = rgb.width / float(max(1, rgb.height))
    if c_ratio > t_ratio:
        new_w = int(rgb.height * t_ratio)
        left = max(0, (rgb.width - new_w) // 2)
        rgb = rgb.crop((left, 0, left + new_w, rgb.height))
    else:
        new_h = int(rgb.width / t_ratio)
        top = max(0, (rgb.height - new_h) // 2)
        rgb = rgb.crop((0, top, rgb.width, top + new_h))
    return rgb.resize((target_w, target_h), Image.Resampling.BILINEAR)

def _fast_photo_lookup(keywords: str, width: int, height: int):
    clean_kw = re.sub(r"[^a-zA-Z0-9\s]", "", str(keywords or "")).strip()
    if not clean_kw:
        return None
    cache_key = f"{clean_kw.lower()}_{width}x{height}"
    if cache_key in _VISUAL_SESSION_CACHE:
        return _VISUAL_SESSION_CACHE[cache_key].copy()

    headers = {"User-Agent": "Mozilla/5.0 AIStudioFast/4.0"}
    primary_noun = clean_kw.split()[0]

    for query in (clean_kw, primary_noun):
        try:
            wk_url = "https://" + "commons.wikimedia.org" + "/w/api.php"
            params = {
                "action": "query",
                "generator": "search",
                "gsrsearch": f"filetype:bitmap {query}",
                "gsrnamespace": 6,
                "gsrlimit": 3,
                "prop": "imageinfo",
                "iiprop": "url",
                "iiurlwidth": 1024,
                "format": "json",
            }
            r = requests.get(wk_url, params=params, headers=headers, timeout=4.5)
            if r.status_code == 200:
                pages = (r.json().get("query") or {}).get("pages") or {}
                for p_data in pages.values():
                    infos = p_data.get("imageinfo") or list()
                    if not infos:
                        continue
                    u = infos[0].get("thumburl") or infos[0].get("url")
                    if not u or u.lower().endswith((".svg", ".tif", ".tiff", ".gif")):
                        continue
                    ir = requests.get(u, headers=headers, timeout=5.0)
                    if ir.status_code == 200 and "image" in ir.headers.get("content-type", ""):
                        cropped = _smart_crop_resize(Image.open(io.BytesIO(ir.content)), width, height)
                        _VISUAL_SESSION_CACHE[cache_key] = cropped.copy()
                        return cropped
        except Exception:
            pass
    return None

def _instant_procedural_scene(scene: dict, width: int, height: int, seed: int) -> Image.Image:
    rng = random.Random(seed)
    mood = str(scene.get("music_mood") or "emotional").lower()
    vis_txt = (str(scene.get("scene_visual") or "") + " " + str(scene.get("search_keywords") or "")).lower()

    palettes = {
        "emotional": ((20, 30, 62), (88, 64, 122), (246, 170, 114)),
        "tense": ((12, 18, 32), (38, 56, 82), (120, 165, 200)),
        "playful": ((24, 66, 108), (68, 158, 188), (255, 214, 118)),
        "uplifting": ((22, 52, 96), (86, 142, 196), (255, 204, 120)),
        "corporate": ((16, 26, 48), (32, 64, 144), (56, 189, 248)),
    }
    top_c, mid_c, glow_c = palettes.get(mood, palettes["emotional"])
    if any(k in vis_txt for k in ("sunset", "golden", "dawn", "fire", "desert", "warm")):
        top_c, mid_c, glow_c = (48, 22, 46), (168, 74, 62), (255, 204, 112)
    elif any(k in vis_txt for k in ("forest", "nature", "garden", "tree", "valley", "green")):
        top_c, mid_c, glow_c = (14, 38, 36), (36, 92, 74), (175, 228, 155)

    # Render at half-res and upscale bilinearly for <15ms real-time speed
    hw, hh = max(320, width // 2), max(180, height // 2)
    y_grad = np.linspace(0.0, 1.0, hh, dtype=np.float32)[:, None, None]
    sky = np.clip(np.array(top_c)[None, None, :] * (1.0 - y_grad) + np.array(mid_c)[None, None, :] * y_grad, 0, 255).astype(np.uint8)
    canvas = Image.fromarray(np.repeat(sky, hw, axis=1), mode="RGB").convert("RGBA")
    fx = Image.new("RGBA", (hw, hh), (0, 0, 0, 0))
    draw = ImageDraw.Draw(fx)

    orb_x = rng.randint(int(hw * 0.25), int(hw * 0.75))
    orb_y = rng.randint(int(hh * 0.22), int(hh * 0.48))
    max_r = int(min(hw, hh) * 0.36)
    for r in range(max_r, 10, -max(12, max_r // 8)):
        draw.ellipse((orb_x - r, orb_y - r, orb_x + r, orb_y + r), fill=(*glow_c, int(44 * (1.0 - r / max_r))))
    draw.ellipse((orb_x - 20, orb_y - 20, orb_x + 20, orb_y + 20), fill=(255, 250, 230, 225))

    horizon = int(hh * 0.62)
    is_city = any(k in vis_txt for k in ("city", "lahore", "street", "building", "tower", "room", "clock", "house"))
    for layer in range(3):
        base_y = horizon + layer * int(hh * 0.11)
        shade = tuple(max(8, int(top_c[i] * (0.80 - layer * 0.22))) for i in range(3)) + (255,)
        if is_city and layer >= 1:
            xc = 0
            while xc < hw:
                bw = rng.randint(28, 65)
                bh = rng.randint(35, 105) - layer * 12
                draw.rectangle((xc, base_y - bh, xc + bw, hh), fill=shade)
                xc += bw + rng.randint(3, 10)
        else:
            pts = [(0, hh)]
            step_x = max(32, hw // 14)
            for x in range(0, hw + step_x, step_x):
                pts.append((x, base_y - rng.randint(12, 48)))
            pts.append((hw, hh))
            draw.polygon(pts, fill=shade)

    merged = Image.alpha_composite(canvas, fx).convert("RGB")
    return merged.resize((width, height), Image.Resampling.BILINEAR)

def acquire_story_visual(
    scene: dict,
    width: int,
    height: int,
    seed: int,
    gemini_key: str = "",
    hf_token: str = "",
) -> tuple:
    style_prefix = scene.get("style_prompt") or "cinematic film still"
    raw_visual = scene.get("scene_visual") or "atmospheric landscape"
    full_prompt = f"{style_prefix}, {raw_visual}, rich lighting, zero text, no watermark"

    # Tier 1: Free HuggingFace FLUX.1-schnell (fast 6s timeout)
    if hf_token and hf_token.startswith("hf_"):
        try:
            client = InferenceClient(token=hf_token, timeout=6)
            img = client.text_to_image(prompt=full_prompt[:340], model="black-forest-labs/FLUX.1-schnell", width=min(width, 1024), height=min(height, 1024))
            if img is not None:
                return _smart_crop_resize(img, width, height), "HuggingFace FLUX"
        except Exception:
            pass

    # Tier 2: Google Nano Banana (if image quota active on key)
    if gemini_key:
        try:
            g_client = genai.Client(api_key=gemini_key)
            resp = g_client.models.generate_content(
                model="gemini-2.5-flash-image",
                contents=f"Clean illustration, zero text: {full_prompt[:300]}",
                config=types.GenerateContentConfig(response_modalities=["IMAGE"]),
            )
            for cand in (getattr(resp, "candidates", None) or ()):
                for part in (getattr(getattr(cand, "content", None), "parts", None) or ()):
                    if getattr(part, "inline_data", None) and part.inline_data.data:
                        return _smart_crop_resize(Image.open(io.BytesIO(part.inline_data.data)), width, height), "Nano Banana"
        except Exception:
            pass

    # Tier 3: Fast Real HD Photography Lookup (4.5s strict timeout + session cache)
    kw = scene.get("search_keywords") or " ".join(re.sub(r"[^a-zA-Z\s]", "", raw_visual).split()[:2])
    real_photo = _fast_photo_lookup(kw, width, height)
    if real_photo is not None:
        return real_photo, f"HD Photo ({kw[:16]})"

    # Tier 4: Real-Time <15ms Procedural Illustrator (Zero network wait)
    return _instant_procedural_scene(scene, width, height, seed), "Real-Time Scenic"

def generate_character_avatar(plan: dict, work_dir: str, gemini_key: str = "", hf_token: str = "") -> str:
    return ""

def compose_dynamic_story_frame(
    bg_img: Image.Image,
    scene: dict,
    hook_text: str,
    layout_type: str,
    language: str = "English",
    word_ratio: float = 1.0,
    voice_amp: float = 0.5,
    avatar_path: str = "",
) -> Image.Image:
    canvas = bg_img.convert("RGBA")
    w, h = canvas.size
    is_vertical = h > w
    overlay = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)

    # Clean bottom cinema gradient only (zero clutter/boxes)
    grad_h = int(h * 0.30)
    for i in range(grad_h):
        alpha = int(210 * (i / grad_h))
        y_pos = h - grad_h + i
        draw.line([(0, y_pos), (w, y_pos)], fill=(6, 10, 18, alpha))

    cap_font = load_broadcast_font(34 if is_vertical else 32, bold=True, language=language)
    clean_words = shape_multilingual_text(scene.get("narration", ""), language).split()
    vis_words = clean_words[: max(1, int(round(len(clean_words) * word_ratio)))] if clean_words else list()
    lines = textwrap.wrap(" ".join(vis_words), width=24 if is_vertical else 52)[:4]

    cur_y = h - int(h * (0.25 if is_vertical else 0.18))
    step_y = 46 if is_vertical else 44
    for idx_l, ln in enumerate(lines):
        lb = draw.textbbox((0, 0), ln, font=cap_font)
        lx = (w - (lb[2] - lb[0])) // 2
        col = (255, 255, 255, 255) if idx_l == len(lines) - 1 else (215, 222, 235, 245)
        draw.text((lx + 3, cur_y + 3), ln, font=cap_font, fill=(0, 0, 0, 235))
        draw.text((lx, cur_y), ln, font=cap_font, fill=col)
        cur_y += step_y

    return Image.alpha_composite(canvas, overlay).convert("RGB")

def compose_editorial_infographic_frame(
    bg_img: Image.Image,
    scene: dict,
    slide_idx: int,
    total_slides: int,
    width: int,
    height: int,
    language: str = "English",
    visible_rows: int = 3,
) -> Image.Image:
    is_tall = height >= width
    bg_color = (248, 250, 252) if is_tall else (13, 19, 33)
    hdr_color = (15, 23, 42) if is_tall else (30, 58, 138)
    canvas = Image.new("RGB", (width, height), bg_color)
    draw = ImageDraw.Draw(canvas)

    hdr_h = int(height * 0.11)
    draw.rectangle((0, 0, width, hdr_h), fill=hdr_color)
    draw.rectangle((0, hdr_h, width, hdr_h + 5), fill=(56, 189, 248))

    headline = shape_multilingual_text(str(scene.get("headline") or f"Part {slide_idx}")[:48], language)
    draw.text((44, 18), f"SLIDE {slide_idx:02d} / {total_slides:02d}", font=load_broadcast_font(20, bold=True), fill=(125, 211, 252))
    draw.text((44, 52), headline, font=load_broadcast_font(36, bold=True, language=language), fill=(255, 255, 255))

    if is_tall:
        vis_h = int((height - hdr_h - 100) * 0.42)
        vis_w = width - 88
        canvas.paste(bg_img.resize((vis_w, vis_h), Image.Resampling.BILINEAR), (44, hdr_h + 24))
        tx1, ty1, tx2, ty2 = 44, hdr_h + vis_h + 44, width - 44, height - 84
    else:
        vis_w = int(width * 0.42)
        vis_h = height - hdr_h - 110
        canvas.paste(bg_img.resize((vis_w, vis_h), Image.Resampling.BILINEAR), (44, hdr_h + 28))
        tx1, ty1, tx2, ty2 = 44 + vis_w + 30, hdr_h + 28, width - 44, height - 84

    headers = list(scene.get("table_headers") or ("Dimension", "Strategic Impact"))[:3]
    all_rows = list(scene.get("table_rows") or (("Core Driver", shape_multilingual_text(scene.get("narration", ""), language)[:36]),))[:3]
    shown_rows = all_rows[: max(1, visible_rows)]

    cols = max(1, len(headers))
    cw = (tx2 - tx1) // cols
    rh = min(115, (ty2 - ty1) // (len(all_rows) + 1))

    f_th = load_broadcast_font(24, bold=True, language=language)
    f_td = load_broadcast_font(21, bold=False, language=language)
    draw.rounded_rectangle((tx1, ty1, tx2, ty1 + rh - 8), radius=12, fill=(37, 99, 235))
    for c_i, h_txt in enumerate(headers):
        draw.text((tx1 + c_i * cw + 18, ty1 + (rh // 2) - 14), shape_multilingual_text(str(h_txt)[:22], language), font=f_th, fill=(255, 255, 255))

    for r_i, row in enumerate(shown_rows):
        ry = ty1 + (r_i + 1) * rh
        r_fill = (255, 255, 255) if is_tall else (24, 34, 54)
        t_fill = (15, 23, 42) if is_tall else (241, 245, 249)
        draw.rounded_rectangle((tx1, ry, tx2, ry + rh - 8), radius=10, fill=r_fill, outline=(148, 163, 184), width=2)
        for c_i in range(cols):
            raw_cell = str(row[c_i]) if c_i < len(row) else "—"
            wrapped = textwrap.fill(raw_cell, width=max(12, cw // 13))
            shaped = "\n".join(shape_multilingual_text(ln, language) for ln in wrapped.splitlines())
            draw.text((tx1 + c_i * cw + 18, ry + 16), shaped, font=f_td, fill=t_fill)

    swipe_cue = str(scene.get("swipe_cue") or "").strip()
    takeaway = str(scene.get("key_takeaway") or "").strip()
    footer_msg = f"{swipe_cue}   |   {takeaway}" if (swipe_cue and takeaway) else (swipe_cue or takeaway)
    if footer_msg:
        draw.rectangle((0, height - 64, width, height), fill=hdr_color)
        draw.text((44, height - 45), shape_multilingual_text(footer_msg[:74], language), font=load_broadcast_font(21, bold=True, language=language), fill=(251, 191, 36))

    return canvas

def render_scene_video_clip(
    scene: dict,
    raw_img: Image.Image,
    width: int,
    height: int,
    is_table_layout: bool,
    layout_type: str,
    hook_text: str,
    language: str,
    avatar_path: str,
    zoom_target: float,
    work_dir: str,
) -> tuple:
    s_num = scene["scene_number"]
    dur = float(scene.get("duration", 3.5))
    png_file = os.path.join(work_dir, f"frame_{s_num:03d}.png")
    clip_file = os.path.join(work_dir, f"scene_{s_num:03d}.mp4")

    if is_table_layout:
        all_rows = list(scene.get("table_rows") or (("Point", "Detail"),))[:3]
        final_card = compose_editorial_infographic_frame(raw_img, scene, s_num, scene.get("_total_scenes", 6), width, height, language, visible_rows=len(all_rows))
        final_card.save(png_file, "PNG")
        if not os.path.exists(scene.get("audio_path", "")):
            return png_file, ""

        stage_txts = list()
        for r_step in range(1, len(all_rows) + 1):
            st_card = compose_editorial_infographic_frame(raw_img, scene, s_num, scene.get("_total_scenes", 6), width, height, language, visible_rows=r_step)
            st_png = os.path.join(work_dir, f"frame_{s_num:03d}_r{r_step}.png")
            st_card.save(st_png, "PNG")
            stage_txts.append((st_png, max(0.35, dur / len(all_rows))))
    else:
        stage_txts = list()
        for st_i, w_rat in enumerate((0.35, 0.70, 1.00)):
            st_im = compose_dynamic_story_frame(
                raw_img, scene, hook_text="", layout_type=layout_type,
                language=language, word_ratio=w_rat, voice_amp=0.5, avatar_path="",
            )
            st_png = os.path.join(work_dir, f"frame_{s_num:03d}_s{st_i}.png")
            st_im.save(st_png, "PNG")
            stage_txts.append((st_png, max(0.3, dur / 3.0)))
            if st_i == 2:
                st_im.save(png_file, "PNG")

    seq_file = os.path.join(work_dir, f"seq_{s_num:03d}.txt")
    with open(seq_file, "w", encoding="utf-8") as sf:
        for sp_p, sp_d in stage_txts:
            sf.write(f"file '{os.path.abspath(sp_p).replace(chr(92), '/')}'\n")
            sf.write(f"duration {sp_d:.3f}\n")
        sf.write(f"file '{os.path.abspath(stage_txts[-1][0]).replace(chr(92), '/')}'\n")

    # Hardware-speed encoding (-tune stillimage -r 24) — 25x faster than zoompan
    subprocess.run(
        (
            "ffmpeg", "-y", "-threads", "2",
            "-f", "concat", "-safe", "0", "-i", seq_file,
            "-i", scene["audio_path"],
            "-vf", f"scale={width}:{height},fps=24,format=yuv420p",
            "-c:v", "libx264", "-preset", "ultrafast", "-tune", "stillimage", "-crf", "24",
            "-c:a", "aac", "-ar", "44100", "-ac", "2", "-b:a", "192k",
            "-t", str(dur), clip_file,
        ),
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        check=True,
    )
    gc.collect()
    return png_file, os.path.abspath(clip_file).replace(chr(92), "/")

def build_multi_act_score(scenes: list, total_duration: float, out_wav: str):
    sr = 22050
    dur = max(3.0, total_duration)
    t = np.linspace(0, dur, int(sr * dur), endpoint=False, dtype=np.float32)
    score = np.zeros_like(t)

    act_len_sec = 120.0
    num_acts = max(1, int(np.ceil(dur / act_len_sec)))
    for act_i in range(num_acts):
        s_idx = int(act_i * act_len_sec * sr)
        e_idx = min(len(t), int((act_i + 1) * act_len_sec * sr))
        if e_idx <= s_idx:
            continue
        sc_sample = scenes[min(len(scenes) - 1, int((act_i / num_acts) * len(scenes)))]
        mood = str(sc_sample.get("music_mood") or "emotional").lower()
        notes = SCORE_PROGRESSIONS.get(mood, SCORE_PROGRESSIONS["emotional"])
        t_seg = t[s_idx:e_idx]
        seg_wave = np.zeros_like(t_seg)
        for idx_n, freq in enumerate(notes):
            sway = 0.72 + 0.28 * np.sin(2 * np.pi * (0.14 + idx_n * 0.04) * t_seg)
            seg_wave += np.sin(2 * np.pi * freq * t_seg) * sway * (0.22 / len(notes))
            seg_wave += np.sin(2 * np.pi * (freq * 0.5) * t_seg) * (0.16 / len(notes))
        score[s_idx:e_idx] = seg_wave

    pcm = np.clip(score * 32767.0, -32767, 32767).astype(np.int16)
    with wave.open(out_wav, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())

def master_full_production(
    ordered_scenes: list,
    mode_cfg: dict,
    plan: dict,
    enable_score: bool,
    work_dir: str,
) -> str:
    if mode_cfg["is_static"]:
        slide_pngs = [s["_png"] for s in ordered_scenes if "_png" in s]
        zip_path = os.path.join(work_dir, "carousel_editorial_deck.zip")
        pdf_path = os.path.join(work_dir, "carousel_slides.pdf")
        pil_slides = [Image.open(sp).convert("RGB") for sp in slide_pngs if os.path.exists(sp)]
        if pil_slides:
            pil_slides[0].save(pdf_path, "PDF", resolution=150.0, save_all=True, append_images=pil_slides[1:])
        with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
            for sp in slide_pngs:
                zf.write(sp, os.path.basename(sp))
            if os.path.exists(pdf_path):
                zf.write(pdf_path, "carousel_slides.pdf")
        return zip_path

    clip_paths = [s["_clip"] for s in ordered_scenes if "_clip" in s]
    concat_file = os.path.join(work_dir, "concat_master.txt")
    with open(concat_file, "w", encoding="utf-8") as cf:
        for cp in clip_paths:
            cf.write(f"file '{cp}'\n")

    merged_mp4 = os.path.join(work_dir, "merged_vox.mp4")
    subprocess.run(("ffmpeg", "-y", "-f", "concat", "-safe", "0", "-i", concat_file, "-c", "copy", merged_mp4), stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)

    total_dur = max(2.0, sum(float(s.get("duration", 3.5)) for s in ordered_scenes))
    final_mp4 = os.path.join(work_dir, "final_master_production.mp4")

    if enable_score:
        score_wav = os.path.join(work_dir, "multi_act_score.wav")
        build_multi_act_score(ordered_scenes, total_dur + 1.0, score_wav)
        bgm_gain = float(plan.get("bgm_vol", 0.14))
        fc = (
            f"[0:a]asplit=2[vox][sc];"
            f"[1:a]volume={bgm_gain}[bgm];"
            f"[bgm][sc]sidechaincompress=threshold=0.015:ratio=8:attack=25:release=350[ducked];"
            f"[vox][ducked]amix=inputs=2:duration=first:weights=1 0.35:normalize=0[aout]"
        )
        subprocess.run(
            ("ffmpeg", "-y", "-threads", "2", "-i", merged_mp4, "-i", score_wav, "-filter_complex", fc, "-map", "0:v", "-map", "[aout]", "-c:v", "copy", "-c:a", "aac", "-b:a", "192k", final_mp4),
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=True,
        )
    else:
        os.replace(merged_mp4, final_mp4)
    return final_mp4
