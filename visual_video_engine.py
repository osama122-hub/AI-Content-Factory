import gc
import io
import os
import random
import re
import subprocess
import textwrap
import time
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

# ==============================================================================
# DEDICATED VISUAL & VIDEO PRODUCTION ENGINE (ALL GENRES & PLATFORMS)
# ==============================================================================

GENRE_VISUAL_THEMES = {
    "story": {"accent": (251, 191, 36), "hud_bg": (10, 15, 28, 224), "vignette": True, "show_avatar": True},
    "comedy": {"accent": (255, 95, 65), "hud_bg": (18, 12, 28, 232), "vignette": False, "show_avatar": True},
    "documentary": {"accent": (56, 189, 248), "hud_bg": (12, 18, 30, 230), "vignette": True, "show_avatar": False},
    "motivational": {"accent": (245, 158, 11), "hud_bg": (8, 10, 18, 195), "vignette": True, "show_avatar": False},
    "table": {"accent": (37, 99, 235), "hud_bg": (15, 23, 42, 240), "vignette": False, "show_avatar": False},
    "listicle": {"accent": (16, 185, 129), "hud_bg": (15, 23, 42, 240), "vignette": False, "show_avatar": False},
}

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
            "/usr/share/fonts/truetype/noto/NotoSans-Bold.ttf" if bold else "/usr/share/fonts/truetype/noto/NotoSans-Regular.ttf",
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
    return rgb.resize((target_w, target_h), Image.Resampling.LANCZOS)

def _fetch_openverse_or_wikimedia_photo(keywords: str, width: int, height: int):
    import requests
    clean_kw = re.sub(r"[^a-zA-Z0-9\s]", "", str(keywords or "")).strip()
    if not clean_kw:
        return None
    headers = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AIStudioVisual/3.0"}

    # Source A: Openverse Open-Licensed Photography API
    try:
        ov_url = "https://" + "api.openverse.org" + "/v1/images/"
        r_ov = requests.get(ov_url, params={"q": clean_kw, "page_size": 5}, headers=headers, timeout=12)
        if r_ov.status_code == 200:
            for item in (r_ov.json().get("results") or list()):
                u = item.get("url")
                if not u or u.lower().endswith((".svg", ".gif")):
                    continue
                ir = requests.get(u, headers=headers, timeout=14)
                if ir.status_code == 200 and "image" in ir.headers.get("content-type", ""):
                    return _smart_crop_resize(Image.open(io.BytesIO(ir.content)), width, height)
    except Exception:
        pass

    # Source B: Wikimedia Commons High-Res Bitmaps
    try:
        wk_url = "https://" + "commons.wikimedia.org" + "/w/api.php"
        params = {
            "action": "query",
            "generator": "search",
            "gsrsearch": f"filetype:bitmap {clean_kw}",
            "gsrnamespace": 6,
            "gsrlimit": 5,
            "prop": "imageinfo",
            "iiprop": "url|size",
            "iiurlwidth": max(width, 1280),
            "format": "json",
        }
        r_wk = requests.get(wk_url, params=params, headers=headers, timeout=14)
        if r_wk.status_code == 200:
            pages = (r_wk.json().get("query") or {}).get("pages") or {}
            for p_data in pages.values():
                infos = p_data.get("imageinfo") or list()
                if not infos:
                    continue
                u = infos[0].get("thumburl") or infos[0].get("url")
                if not u or u.lower().endswith((".svg", ".tif", ".tiff", ".gif")):
                    continue
                ir = requests.get(u, headers=headers, timeout=16)
                if ir.status_code == 200 and "image" in ir.headers.get("content-type", ""):
                    return _smart_crop_resize(Image.open(io.BytesIO(ir.content)), width, height)
    except Exception:
        pass
    return None

def _render_scenic_illustration_fallback(scene: dict, width: int, height: int, seed: int) -> Image.Image:
    rng = random.Random(seed)
    mood = str(scene.get("music_mood") or "emotional").lower()
    vis_txt = (str(scene.get("scene_visual") or "") + " " + str(scene.get("search_keywords") or "")).lower()

    palettes = {
        "emotional": ((22, 32, 68), (94, 68, 128), (248, 174, 118)),
        "tense": ((14, 22, 36), (42, 62, 88), (125, 170, 205)),
        "playful": ((28, 72, 114), (72, 165, 195), (255, 218, 122)),
        "uplifting": ((26, 58, 104), (92, 148, 202), (255, 208, 125)),
        "corporate": ((18, 28, 52), (34, 68, 152), (56, 189, 248)),
    }
    top_c, mid_c, glow_c = palettes.get(mood, palettes["emotional"])
    y_grad = np.linspace(0.0, 1.0, height, dtype=np.float32)[:, None, None]
    sky = np.clip(np.array(top_c)[None, None, :] * (1.0 - y_grad) + np.array(mid_c)[None, None, :] * y_grad, 0, 255).astype(np.uint8)
    canvas = Image.fromarray(np.repeat(sky, width, axis=1), mode="RGB").convert("RGBA")
    fx = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    draw = ImageDraw.Draw(fx)

    orb_x = rng.randint(int(width * 0.25), int(width * 0.75))
    orb_y = rng.randint(int(height * 0.22), int(height * 0.48))
    max_r = int(min(width, height) * 0.35)
    for r in range(max_r, 15, -max(14, max_r // 10)):
        draw.ellipse((orb_x - r, orb_y - r, orb_x + r, orb_y + r), fill=(*glow_c, int(42 * (1.0 - r / max_r))))
    draw.ellipse((orb_x - 34, orb_y - 34, orb_x + 34, orb_y + 34), fill=(255, 250, 230, 220))

    horizon = int(height * 0.62)
    for layer in range(3):
        base_y = horizon + layer * int(height * 0.11)
        shade = tuple(max(8, int(top_c[i] * (0.82 - layer * 0.22))) for i in range(3)) + (255,)
        pts = [(0, height)]
        step_x = max(60, width // 14)
        for x in range(0, width + step_x, step_x):
            pts.append((x, base_y - rng.randint(20, 90)))
        pts.append((width, height))
        draw.polygon(pts, fill=shade)

    return Image.alpha_composite(canvas, fx).convert("RGB").filter(ImageFilter.GaussianBlur(radius=0.5))

def acquire_story_visual(
    scene: dict,
    width: int,
    height: int,
    seed: int,
    gemini_key: str = "",
    hf_token: str = "",
) -> tuple:
    import requests
    style_prefix = scene.get("style_prompt") or "cinematic film still"
    raw_visual = scene.get("scene_visual") or "atmospheric landscape"
    full_prompt = f"{style_prefix}, {raw_visual}, rich lighting, zero text, no watermark"
    errors = list()

    # Tier 1: Google Nano Banana / Nano Banana 2
    if gemini_key:
        try:
            g_client = genai.Client(api_key=gemini_key)
            for nb_model, label in (("gemini-2.5-flash-image", "Nano Banana"), ("gemini-3.1-flash-image-preview", "Nano Banana 2")):
                try:
                    resp = g_client.models.generate_content(
                        model=nb_model,
                        contents=f"Generate a clean full-bleed illustration with zero text: {full_prompt[:360]}",
                        config=types.GenerateContentConfig(response_modalities=["IMAGE"]),
                    )
                    for cand in (getattr(resp, "candidates", None) or ()):
                        for part in (getattr(getattr(cand, "content", None), "parts", None) or ()):
                            if getattr(part, "inline_data", None) and part.inline_data.data:
                                pil_im = Image.open(io.BytesIO(part.inline_data.data))
                                return _smart_crop_resize(pil_im, width, height), label
                except Exception as ge:
                    errors.append(f"{label}: {str(ge)[:40]}")
        except Exception as e:
            errors.append(f"Gemini: {str(e)[:40]}")

    # Tier 2: Free HuggingFace FLUX.1-schnell
    if hf_token and hf_token.startswith("hf_"):
        try:
            client = InferenceClient(token=hf_token, timeout=16)
            img = client.text_to_image(
                prompt=full_prompt[:360],
                model="black-forest-labs/FLUX.1-schnell",
                width=min(width, 1024),
                height=min(height, 1024),
            )
            if img is not None:
                return _smart_crop_resize(img, width, height), "HuggingFace FLUX"
        except Exception as hfe:
            errors.append(f"HF: {str(hfe)[:40]}")

    # Tier 3: Free Pollinations AI Image Generation
    encoded_q = urllib.parse.quote(f"{raw_visual[:180]}, {style_prefix[:75]}, cinematic lighting, no text")
    pub_host = "https://" + "image.pollinations.ai"
    for attempt, mod in enumerate(("flux", "turbo")):
        try:
            p_url = f"{pub_host}/prompt/{encoded_q}?width={min(width, 1280)}&height={min(int(height*1.08), 1380)}&seed={seed+attempt*31}&model={mod}&nologo=true"
            r = requests.get(p_url, headers={"User-Agent": "Mozilla/5.0"}, timeout=32)
            if r.status_code == 200 and "image" in r.headers.get("content-type", ""):
                im = Image.open(io.BytesIO(r.content)).convert("RGB")
                im = im.crop((0, 0, im.width, int(im.height * 0.92)))
                return _smart_crop_resize(im, width, height), f"Pollinations ({mod})"
            errors.append(f"Poly {mod}: HTTP {r.status_code}")
        except Exception:
            errors.append(f"Poly {mod}: timeout")
            time.sleep(1.0)

    # Tier 4: Real HD Story Photography (Openverse + Wikimedia Commons)
    kw = scene.get("search_keywords") or " ".join(re.sub(r"[^a-zA-Z\s]", "", raw_visual).split()[:3])
    real_photo = _fetch_openverse_or_wikimedia_photo(kw, width, height)
    if real_photo is not None:
        return real_photo, f"HD Story Photo ({kw[:18]})"

    scene["_vis_debug"] = " | ".join(errors)
    return _render_scenic_illustration_fallback(scene, width, height, seed), "Scenic Illustration"

def generate_character_avatar(plan: dict, work_dir: str, gemini_key: str = "", hf_token: str = "") -> str:
    char_name = str(plan.get("lead_character_name") or "Storyteller").strip()
    char_desc = str(plan.get("lead_character_visual") or "expressive cinematic character portrait").strip()
    avatar_path = os.path.join(work_dir, "lead_character_avatar.png")
    if os.path.exists(avatar_path) and os.path.getsize(avatar_path) > 2500:
        return avatar_path
    mock_sc = {
        "style_prompt": "stylized 3D animated character headshot portrait, sharp focus, studio rim light",
        "scene_visual": f"close-up expressive portrait of {char_name}, {char_desc}, warm lighting, zero text",
        "search_keywords": "portrait person warm light",
        "music_mood": "emotional",
    }
    img, _ = acquire_story_visual(mock_sc, 384, 384, seed=8821, gemini_key=gemini_key, hf_token=hf_token)
    img.save(avatar_path, "PNG")
    return avatar_path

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
    theme = GENRE_VISUAL_THEMES.get(layout_type, GENRE_VISUAL_THEMES["story"])
    accent = theme["accent"]
    hud_bg = theme["hud_bg"]

    canvas = bg_img.convert("RGBA")
    w, h = canvas.size
    is_vertical = h > w
    overlay = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)

    # Subtle cinema edge vignette
    if theme["vignette"]:
        for step in range(5):
            alpha = int(16 * (5 - step))
            inset = step * 22
            draw.rectangle((inset, inset, w - inset, h - inset), outline=(6, 10, 18, alpha), width=22)

    # Top Curiosity Hook / Documentary Source / Listicle Rank Badge
    top_label = str(scene.get("rank_badge") or hook_text or "").strip()
    if top_label:
        h_font = load_broadcast_font(26 if is_vertical else 24, bold=True, language=language)
        shaped_top = shape_multilingual_text(top_label.upper()[:52], language)
        hb = draw.textbbox((0, 0), shaped_top, font=h_font)
        hw = min(w - 80, (hb[2] - hb[0]) + 52)
        hx1 = (w - hw) // 2
        hy1 = 68 if is_vertical else 36
        draw.rounded_rectangle((hx1, hy1, hx1 + hw, hy1 + 54), radius=14, fill=(10, 15, 28, 220), outline=(*accent, 240), width=3)
        draw.text((hx1 + 26, hy1 + 13), shaped_top, font=h_font, fill=(255, 255, 255, 255))

    # Motivational layout: minimalist centered quote typography over scenic art
    if layout_type == "motivational":
        q_font = load_broadcast_font(40 if is_vertical else 42, bold=True, language=language)
        words = shape_multilingual_text(scene.get("narration", ""), language).split()
        shown = " ".join(words[: max(1, int(round(len(words) * word_ratio)))]) if words else ""
        lines = textwrap.wrap(shown, width=22 if is_vertical else 36)[:4]
        total_h = len(lines) * 56
        cy = (h - total_h) // 2
        for ln in lines:
            lb = draw.textbbox((0, 0), ln, font=q_font)
            lx = (w - (lb[2] - lb[0])) // 2
            draw.text((lx + 3, cy + 3), ln, font=q_font, fill=(0, 0, 0, 230))
            draw.text((lx, cy), ln, font=q_font, fill=(255, 255, 255, 255))
            cy += 56
        return Image.alpha_composite(canvas, overlay).convert("RGB")

    # Live Audio-Synced Dialogue HUD Box (Safe-zone aligned for 1920x1080 and 1080x1920)
    box_mx = int(w * (0.06 if is_vertical else 0.08))
    box_h = int(h * (0.22 if is_vertical else 0.24))
    box_y2 = h - int(h * (0.15 if is_vertical else 0.06))
    box_y1 = box_y2 - box_h
    box_x1, box_x2 = box_mx, w - box_mx

    draw.rounded_rectangle((box_x1, box_y1, box_x2, box_y2), radius=24, fill=hud_bg, outline=(*accent, 240), width=3)

    text_x = box_x1 + 28
    if theme["show_avatar"] and avatar_path and os.path.exists(avatar_path):
        pad = 16
        base_sz = box_h - pad * 2
        pulse_sz = int(base_sz * (1.0 + 0.06 * max(0.0, min(1.0, voice_amp))))
        off = (pulse_sz - base_sz) // 2
        ax, ay = box_x1 + pad - off, box_y1 + pad - off
        av_im = Image.open(avatar_path).convert("RGBA").resize((pulse_sz, pulse_sz), Image.Resampling.LANCZOS)
        mask = Image.new("L", (pulse_sz, pulse_sz), 0)
        ImageDraw.Draw(mask).rounded_rectangle((0, 0, pulse_sz, pulse_sz), radius=18, fill=255)
        overlay.paste(av_im, (ax, ay), mask)
        draw.rounded_rectangle((ax, ay, ax + pulse_sz, ay + pulse_sz), radius=18, outline=(*accent, 255), width=3)
        text_x = box_x1 + pad + base_sz + 26

    # Speaker Badge + Live Audio Waveform Bars
    sp_name = str(scene.get("speaker_label") or "NARRATOR").upper()[:22]
    sp_shaped = shape_multilingual_text(sp_name, language)
    sp_font = load_broadcast_font(22 if is_vertical else 24, bold=True, language=language)
    sb = draw.textbbox((0, 0), sp_shaped, font=sp_font)
    sp_w = (sb[2] - sb[0]) + 32
    draw.rounded_rectangle((text_x, box_y1 - 20, text_x + sp_w, box_y1 + 20), radius=11, fill=(*accent, 255))
    draw.text((text_x + 16, box_y1 - 13), sp_shaped, font=sp_font, fill=(15, 23, 42, 255))

    for b_i in range(4):
        bh = int(8 + 22 * voice_amp * (0.6 + 0.2 * ((b_i + 1) % 3)))
        bx = text_x + sp_w + 16 + b_i * 8
        draw.rounded_rectangle((bx, box_y1 - bh // 2, bx + 5, box_y1 + bh // 2), radius=2, fill=(*accent, 240))

    # Live Audio-Synced Word Reveal
    cap_font = load_broadcast_font(30 if is_vertical else 32, bold=True if is_vertical else False, language=language)
    clean_words = shape_multilingual_text(scene.get("narration", ""), language).split()
    vis_words = clean_words[: max(1, int(round(len(clean_words) * word_ratio)))] if clean_words else list()
    avail_px = (box_x2 - 24) - text_x
    wrap_w = max(20, int(avail_px / (16 if is_vertical else 17)))
    lines = textwrap.wrap(" ".join(vis_words), width=wrap_w)[:4]

    cur_y = box_y1 + 34
    step_y = 42 if is_vertical else 44
    for idx_l, ln in enumerate(lines):
        col = (255, 255, 255, 255) if idx_l == len(lines) - 1 else (203, 213, 225, 245)
        draw.text((text_x, cur_y), ln, font=cap_font, fill=col)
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

    badge_txt = str(scene.get("rank_badge") or f"PART {slide_idx:02d} OF {total_slides:02d}").upper()
    headline = shape_multilingual_text(str(scene.get("headline") or f"Insight #{slide_idx}")[:48], language)
    draw.text((44, 18), badge_txt[:34], font=load_broadcast_font(20, bold=True), fill=(125, 211, 252))
    draw.text((44, 52), headline, font=load_broadcast_font(36, bold=True, language=language), fill=(255, 255, 255))

    if is_tall:
        vis_h = int((height - hdr_h - 100) * 0.42)
        vis_w = width - 88
        canvas.paste(bg_img.resize((vis_w, vis_h), Image.Resampling.LANCZOS), (44, hdr_h + 24))
        draw.rounded_rectangle((44, hdr_h + 24, 44 + vis_w, hdr_h + 24 + vis_h), radius=14, outline=(203, 213, 225), width=3)
        tx1, ty1, tx2, ty2 = 44, hdr_h + vis_h + 44, width - 44, height - 84
    else:
        vis_w = int(width * 0.42)
        vis_h = height - hdr_h - 110
        canvas.paste(bg_img.resize((vis_w, vis_h), Image.Resampling.LANCZOS), (44, hdr_h + 28))
        draw.rounded_rectangle((44, hdr_h + 28, 44 + vis_w, hdr_h + 28 + vis_h), radius=14, outline=(51, 65, 85), width=3)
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
        env = list(scene.get("rms_envelope") or (0.4, 0.8, 0.5, 0.7))
        stage_txts = list()
        for st_i, w_rat in enumerate((0.34, 0.68, 1.00)):
            amp = float(env[min(len(env) - 1, int(w_rat * (len(env) - 1)))])
            st_im = compose_dynamic_story_frame(
                raw_img, scene, hook_text=hook_text, layout_type=layout_type,
                language=language, word_ratio=w_rat, voice_amp=amp, avatar_path=avatar_path,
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

    # Smooth Ken Burns Zoom + Broadcast H.264 Encoding
    total_f = max(24, int(dur * 24))
    z_step = round((max(1.01, zoom_target) - 1.0) / total_f, 6)
    vf = f"scale={int(width*1.06)}:{int(height*1.06)},zoompan=z='min(zoom+{z_step},{zoom_target})':x='iw/2-(iw/zoom/2)':y='ih/2-(ih/zoom/2)':d=1:s={width}x{height}:fps=24,format=yuv420p"

    subprocess.run(
        (
            "ffmpeg", "-y", "-threads", "2",
            "-f", "concat", "-safe", "0", "-i", seq_file,
            "-i", scene["audio_path"],
            "-vf", vf,
            "-c:v", "libx264", "-preset", "ultrafast", "-crf", "23",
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

    # Shift musical progression every 120 seconds (2 minutes) to reset viewer attention on long videos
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
        if mood in ("playful", "uplifting"):
            seg_wave *= (0.84 + 0.16 * np.sin(2 * np.pi * 2.1 * t_seg))
        score[s_idx:e_idx] = seg_wave

    fade_n = min(int(sr * 1.5), len(score) // 4)
    if fade_n > 0:
        env = np.ones_like(score)
        env[:fade_n] = np.linspace(0.0, 1.0, fade_n)
        env[-fade_n:] = np.linspace(1.0, 0.0, fade_n)
        score *= env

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

    final_mp4 = os.path.join(work_dir, "final_master_production.mp4")
    if enable_score:
        total_dur = sum(float(s.get("duration", 3.5)) for s in ordered_scenes)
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
