import io
import os
import random
import re
import subprocess
import textwrap
import time
import urllib.parse
import arabic_reshaper
from bidi.algorithm import get_display
import numpy as np
import requests
from PIL import Image, ImageDraw, ImageFont
from google import genai
from google.genai import types
from huggingface_hub import InferenceClient

EMOTION_ACCENTS = {
    "laughing": (255, 200, 55),
    "giggling": (255, 210, 85),
    "crying": (90, 165, 255),
    "heartbroken": (75, 130, 235),
    "excited": (255, 110, 64),
    "angry": (239, 68, 68),
    "dramatic": (220, 65, 95),
    "urgent": (255, 85, 85),
    "cheerful": (72, 215, 150),
    "calm": (110, 195, 225),
    "whisper": (175, 150, 235),
    "default": (240, 190, 75),
}

EXPRESSION_PROMPTS = {
    "neutral": "calm composed expression, looking forward",
    "happy": "bright joyful laughing smile, sparkling eyes",
    "sad": "tearful emotional sad expression, glistening eyes",
    "intense": "dramatic determined serious expression, furrowed brows",
}

def get_resolution(aspect_ratio: str) -> tuple:
    if aspect_ratio == "9:16":
        return (720, 1280)
    elif aspect_ratio == "1:1":
        return (1080, 1080)
    return (1280, 720)

def _shape_text(text: str, language: str = "English") -> str:
    clean = re.sub(r"\([^)]+\)|\[[^\]]+\]|\*[^*]+\*", "", str(text or "")).strip()
    if not clean:
        return ""
    if language == "Urdu" or any("\u0600" <= ch <= "\u06FF" for ch in clean):
        try:
            reshaped = arabic_reshaper.reshape(clean)
            return get_display(reshaped)
        except Exception:
            return clean
    return clean

def _load_font(size: int, bold: bool = False, language: str = "English") -> ImageFont.FreeTypeFont:
    if language == "Urdu":
        candidates = (
            "/usr/share/fonts/truetype/noto/NotoNastaliqUrdu-Regular.ttf",
            "/usr/share/fonts/truetype/noto/NotoSansArabic-Bold.ttf" if bold else "/usr/share/fonts/truetype/noto/NotoSansArabic-Regular.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        )
    elif language == "Hindi":
        candidates = (
            "/usr/share/fonts/truetype/noto/NotoSansDevanagari-Bold.ttf" if bold else "/usr/share/fonts/truetype/noto/NotoSansDevanagari-Regular.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        )
    else:
        candidates = (
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf" if bold else "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
            "/usr/share/fonts/truetype/noto/NotoSans-Bold.ttf" if bold else "/usr/share/fonts/truetype/noto/NotoSans-Regular.ttf",
            "C:\\Windows\\Fonts\\arialbd.ttf" if bold else "C:\\Windows\\Fonts\\arial.ttf",
            "/System/Library/Fonts/Helvetica.ttc",
        )
    for path in candidates:
        if os.path.exists(path):
            try:
                return ImageFont.truetype(path, size=size)
            except Exception:
                pass
    return ImageFont.load_default()

def _generate_via_huggingface(prompt: str, width: int, height: int, hf_token: str):
    clean_token = (hf_token or "").strip().strip("'\"")
    if not clean_token or not clean_token.startswith("hf_"):
        return None
    client = InferenceClient(token=clean_token)
    for model_name in ("black-forest-labs/FLUX.1-schnell", "stabilityai/stable-diffusion-xl-base-1.0"):
        try:
            img = client.text_to_image(prompt=prompt[:420], model=model_name, width=min(width, 1024), height=min(height, 1024))
            if img is not None:
                return img.convert("RGBA").resize((width, height), Image.Resampling.LANCZOS)
        except Exception:
            continue
    return None

def _generate_via_gemini_native(prompt: str, width: int, height: int, api_key: str):
    if not api_key:
        return None
    try:
        client = genai.Client(api_key=api_key)
        aspect_hint = "vertical 9:16" if height > width else ("square 1:1" if height == width else "widescreen 16:9")
        full_prompt = f"Generate a clean full-bleed illustration ({aspect_hint}) with zero text, zero letters, zero watermarks: {prompt}"
        for model_name in ("gemini-2.5-flash-image", "gemini-2.0-flash-exp-image-generation"):
            try:
                response = client.models.generate_content(
                    model=model_name,
                    contents=full_prompt,
                    config=types.GenerateContentConfig(response_modalities=["IMAGE"]),
                )
                candidates = getattr(response, "candidates", None) or ()
                for cand in candidates:
                    content = getattr(cand, "content", None)
                    parts = getattr(content, "parts", None) or ()
                    for part in parts:
                        inline_data = getattr(part, "inline_data", None)
                        if inline_data and getattr(inline_data, "data", None):
                            img = Image.open(io.BytesIO(inline_data.data)).convert("RGBA")
                            return img.resize((width, height), Image.Resampling.LANCZOS)
            except Exception:
                continue
    except Exception:
        pass
    return None

def _fetch_clean_image(prompt: str, width: int, height: int, seed: int, api_key: str = "", image_api_key: str = "") -> Image.Image:
    clean_img_key = (image_api_key or "").strip().strip("'\"")
    img = _generate_via_huggingface(prompt, width, height, clean_img_key)
    if img is not None:
        return img
    img = _generate_via_gemini_native(prompt, width, height, api_key)
    if img is not None:
        return img

    encoded = urllib.parse.quote(prompt[:260])
    req_h = int(height * 1.08)
    headers = {"User-Agent": "Mozilla/5.0"}
    models = ("flux", "zimage", "turbo")

    gen_host = "https://" + "gen.pollinations.ai"
    pub_host = "https://" + "image.pollinations.ai"

    for attempt in range(4):
        model_name = models[attempt % len(models)]
        cur_seed = seed + (attempt * 37)
        if clean_img_key and not clean_img_key.startswith("hf_"):
            headers["Authorization"] = f"Bearer {clean_img_key}"
            url = f"{gen_host}/image/{encoded}?width={width}&height={req_h}&seed={cur_seed}&model={model_name}&nologo=true&key={clean_img_key}"
        else:
            url = f"{pub_host}/prompt/{encoded}?width={width}&height={req_h}&seed={cur_seed}&model={model_name}&nologo=true"

        try:
            resp = requests.get(url, headers=headers, timeout=80)
            if resp.status_code == 200 and "image" in resp.headers.get("content-type", ""):
                raw = Image.open(io.BytesIO(resp.content)).convert("RGBA")
                w_act, h_act = raw.size
                cropped = raw.crop((0, 0, w_act, int(h_act * 0.93)))
                return cropped.resize((width, height), Image.Resampling.LANCZOS)
        except Exception:
            pass
        time.sleep(1.5 + attempt * 1.5)

    fallback = Image.new("RGBA", (width, height), (18, 24, 38, 255))
    draw = ImageDraw.Draw(fallback)
    for y in range(height):
        ratio = y / max(1, height)
        draw.line([(0, y), (width, y)], fill=(int(18 + 28 * ratio), int(24 + 38 * ratio), int(42 + 48 * ratio), 255))
    return fallback

def _apply_atmospheric_fx(base_img: Image.Image, atmosphere: str, phase: int) -> Image.Image:
    """Adds procedural cinematic vignette + animated atmospheric particles (rain, dust, glow) on CPU."""
    canvas = base_img.convert("RGBA")
    w, h = canvas.size
    fx = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    draw = ImageDraw.Draw(fx)

    # Subtle dark edge vignette for cinema contrast
    for step in range(6):
        alpha = int(14 * (6 - step))
        inset = step * 18
        draw.rectangle((inset, inset, w - inset, h - inset), outline=(5, 8, 15, alpha), width=18)

    rng = random.Random(9001 + phase * 131)
    atm = (atmosphere or "none").lower().strip()

    if atm == "rain":
        for _ in range(85):
            x = rng.randint(0, w)
            y = rng.randint(0, h)
            length = rng.randint(22, 46)
            draw.line([(x, y), (x - 8, y + length)], fill=(195, 220, 255, 115), width=2)
    elif atm == "dust":
        for _ in range(45):
            x = rng.randint(20, w - 20)
            y = rng.randint(20, h - 20)
            r = rng.randint(2, 5)
            draw.ellipse((x - r, y - r, x + r, y + r), fill=(255, 232, 165, 110))
    elif atm == "glow":
        cx = int(w * (0.25 + 0.15 * phase))
        cy = int(h * 0.22)
        for rad in range(180, 30, -30):
            draw.ellipse((cx - rad, cy - rad, cx + rad, cy + rad), fill=(255, 210, 130, 14))

    # Reliable high-resolution atmospheric fallback (never returns a blank flat color box)
    try:
        keywords = re.sub(r"[^a-zA-Z0-9\s]", "", prompt).split()[:4]
        kw_query = ",".join(keywords) if keywords else "cinematic,landscape,moody"
        lorem_url = f"https://loremflickr.com{width}/{height}/{urllib.parse.quote(kw_query)}/all"
        r_fb = requests.get(lorem_url, headers={"User-Agent": "Mozilla/5.0"}, timeout=20)
        if r_fb.status_code == 200 and "image" in r_fb.headers.get("content-type", ""):
            return Image.open(io.BytesIO(r_fb.content)).convert("RGBA").resize((width, height), Image.Resampling.LANCZOS)
    except Exception:
        pass

    fallback = Image.new("RGBA", (width, height), (18, 24, 38, 255))
    draw = ImageDraw.Draw(fallback)
    for y in range(height):
        ratio = y / max(1, height)
        draw.line([(0, y), (width, y)], fill=(int(18 + 28 * ratio), int(24 + 38 * ratio), int(42 + 48 * ratio), 255))
    return fallback


def generate_character_portraits(script_data: dict, output_dir: str, api_key: str = "", image_api_key: str = "") -> dict:
    os.makedirs(output_dir, exist_ok=True)
    if script_data.get("is_explainer") or script_data.get("is_static"):
        script_data["portrait_images"] = {}
        return script_data

    raw_chars = script_data.get("characters")
    characters = raw_chars if isinstance(raw_chars, dict) else {}
    style_prefix = script_data.get("style_prefix") or "Vibrant 3D Pixar-style animation"
    base_seed = script_data.get("master_seed") or random.randint(10000, 89999)
    script_data["master_seed"] = base_seed

    needed_pairs = set()
    for sc in script_data.get("scenes") or ():
        if not isinstance(sc, dict):
            continue
        sp = (sc.get("active_speaker") or "").strip()
        if sp in characters and sp.lower() != "narrator":
            expr = (sc.get("portrait_expression") or "neutral").lower()
            if expr not in EXPRESSION_PROMPTS:
                expr = "neutral"
            needed_pairs.add((sp, expr))

    portraits = {}
    for idx, (char_name, expr) in enumerate(sorted(needed_pairs)):
        char_desc = str(characters.get(char_name) or "")
        safe_name = re.sub(r"[^a-z0-9_]", "_", char_name.lower())
        p_path = os.path.join(output_dir, f"avatar_{safe_name}_{expr}.png")
        if not os.path.exists(p_path):
            expr_cue = EXPRESSION_PROMPTS[expr]
            prompt = f"{style_prefix}, expressive character headshot avatar of {char_name}, {char_desc}, {expr_cue}, clean solid soft background, centered face, sharp focus, no text"
            img = _fetch_clean_image(prompt, 384, 384, seed=base_seed + (idx * 17), api_key=api_key, image_api_key=image_api_key)
            img.convert("RGB").save(p_path, format="PNG")
        portraits[f"{char_name}::{expr}"] = p_path

    script_data["portrait_images"] = portraits
    return script_data

def _render_story_dialogue_hud(
    bg_img: Image.Image,
    script_data: dict,
    scene: dict,
    word_progress_ratio: float,
    voice_amp: float,
    stage_idx: int,
) -> Image.Image:
    """
    Renders 2.5D Story HUD:
    - Top Hook Banner (for Instagram Reels or Chapter Opening)
    - Voice-Synced Pulsing Character Portrait + Live Equalizer Bars
    - Kinetic Active-Word Highlighting inside Dialogue Box
    """
    canvas = _apply_atmospheric_fx(bg_img, scene.get("atmosphere", "none"), stage_idx)
    w, h = canvas.size
    is_vertical = h > w
    language = script_data.get("language", "English")

    speaker = (scene.get("active_speaker") or "Narrator").strip()
    emotion = str(scene.get("emotion", "default")).lower()
    expr = str(scene.get("portrait_expression", "neutral")).lower()
    accent = EMOTION_ACCENTS.get(emotion, EMOTION_ACCENTS["default"])

    overlay = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    odraw = ImageDraw.Draw(overlay)

    # Top Hook Banner for Instagram Reels (first 3 scenes) or Chapter Title Card (YouTube)
    scene_num = int(scene.get("scene_number", 1))
    top_banner_text = ""
    if is_vertical and scene_num <= 3:
        top_banner_text = str(script_data.get("hook_banner") or script_data.get("title") or "").strip()
    elif not is_vertical and str(scene.get("chapter_title") or "").strip():
        top_banner_text = f"CHAPTER {scene.get('chapter', 1)}  •  {scene.get('chapter_title')}"

    if top_banner_text:
        banner_font = _load_font(22 if is_vertical else 20, bold=True, language=language)
        shaped_banner = _shape_text(top_banner_text.upper()[:52], language)
        b_box = odraw.textbbox((0, 0), shaped_banner, font=banner_font)
        bw = min(w - 60, (b_box[2] - b_box[0]) + 48)
        bx1 = (w - bw) // 2
        by1 = 44 if is_vertical else 28
        odraw.rounded_rectangle((bx1, by1, bx1 + bw, by1 + 48), radius=14, fill=(12, 16, 26, 220), outline=(*accent, 230), width=2)
        odraw.text((bx1 + 24, by1 + 11), shaped_banner, font=banner_font, fill=(255, 255, 255, 255))

    # Dialogue Box Geometry (Center-lower eye zone for Reels, Cinematic bottom HUD for YouTube)
    box_margin_x = int(w * (0.05 if is_vertical else 0.07))
    box_h = int(h * (0.25 if is_vertical else 0.25))
    box_y2 = h - int(h * (0.14 if is_vertical else 0.05))
    box_y1 = box_y2 - box_h
    box_x1, box_x2 = box_margin_x, w - box_margin_x

    odraw.rounded_rectangle((box_x1, box_y1, box_x2, box_y2), radius=24, fill=(10, 14, 24, 232), outline=(*accent, 245), width=3)

    portraits = script_data.get("portrait_images") or {}
    portrait_path = portraits.get(f"{speaker}::{expr}") or portraits.get(f"{speaker}::neutral")
    text_left_x = box_x1 + 28

    if portrait_path and os.path.exists(portrait_path):
        pad = 16
        base_av = box_h - (pad * 2)
        # Voice-synced scale pulse (1.00 to 1.07x) based on actual speech amplitude
        pulse_scale = 1.0 + (0.07 * max(0.0, min(1.0, voice_amp)))
        av_size = int(base_av * pulse_scale)
        offset = (av_size - base_av) // 2
        av_x = box_x1 + pad - offset
        av_y = box_y1 + pad - offset

        avatar = Image.open(portrait_path).convert("RGBA").resize((av_size, av_size), Image.Resampling.LANCZOS)
        mask = Image.new("L", (av_size, av_size), 0)
        ImageDraw.Draw(mask).rounded_rectangle((0, 0, av_size, av_size), radius=18, fill=255)
        overlay.paste(avatar, (av_x, av_y), mask)
        odraw.rounded_rectangle((av_x, av_y, av_x + av_size, av_y + av_size), radius=18, outline=(*accent, 255), width=3)
        text_left_x = box_x1 + pad + base_av + 24

    # Speaker Name Pill + Emotion Tag + Live Equalizer Bars
    name_font = _load_font(23 if is_vertical else 25, bold=True, language=language)
    tag_font = _load_font(15 if is_vertical else 17, bold=True, language="English")
    body_font = _load_font(24 if is_vertical else 26, bold=True if is_vertical else False, language=language)

    pill_h = 40
    pill_y1 = box_y1 - (pill_h // 2)
    shaped_speaker = _shape_text(speaker.upper(), language)
    name_bbox = odraw.textbbox((0, 0), shaped_speaker, font=name_font)
    pill_w = (name_bbox[2] - name_bbox[0]) + 36
    odraw.rounded_rectangle((text_left_x, pill_y1, text_left_x + pill_w, pill_y1 + pill_h), radius=12, fill=(*accent, 255))
    odraw.text((text_left_x + 18, pill_y1 + 6), shaped_speaker, font=name_font, fill=(15, 18, 25, 255))

    # Mini animated audio waveform bars next to speaker pill
    eq_x = text_left_x + pill_w + 14
    bar_heights = (
        int(8 + 18 * voice_amp),
        int(12 + 22 * min(1.0, voice_amp * 1.2)),
        int(6 + 16 * max(0.2, 1.0 - voice_amp * 0.5)),
        int(10 + 20 * voice_amp),
    )
    for b_i, bh in enumerate(bar_heights):
        bx = eq_x + b_i * 7
        by_mid = pill_y1 + (pill_h // 2)
        odraw.rounded_rectangle((bx, by_mid - bh // 2, bx + 4, by_mid + bh // 2), radius=2, fill=(*accent, 240))

    if emotion and emotion != "default":
        odraw.text((eq_x + 36, pill_y1 + 10), f"{emotion.upper()}", font=tag_font, fill=(*accent, 245))

    # Kinetic Word-by-Word Highlighting
    clean_full = re.sub(r"\([^)]+\)|\[[^\]]+\]|\*[^*]+\*", "", str(scene.get("dialogue", ""))).strip()
    words = clean_full.split()
    active_count = max(1, int(round(len(words) * word_progress_ratio))) if words else 0
    shown_text = " ".join(words[:active_count])

    avail_px = (box_x2 - 24) - text_left_x
    avg_char_w = 13 if is_vertical else 14
    wrap_cols = max(20, int(avail_px / avg_char_w))
    raw_lines = textwrap.wrap(shown_text, width=wrap_cols)[:4]

    cur_y = box_y1 + 34
    line_step = 34 if is_vertical else 38
    for l_idx, line in enumerate(raw_lines):
        shaped_line = _shape_text(line, language)
        text_color = (255, 255, 255, 255) if l_idx == len(raw_lines) - 1 else (205, 215, 235, 240)
        odraw.text((text_left_x, cur_y), shaped_line, font=body_font, fill=text_color)
        cur_y += line_step

    comp = Image.alpha_composite(canvas, overlay)
    return comp if is_transparent_hud else comp.convert("RGB")

def _render_editorial_table_card(
    visual_img: Image.Image,
    script_data: dict,
    scene: dict,
    slide_idx: int,
    total_slides: int,
    visible_rows_count: int = 99,
) -> Image.Image:
    """
    Renders high-craft Executive Editorial Infographic Cards for LinkedIn & Explainers:
    - Clean Swiss-grid layout with crisp typography, card shadows, visual diagram, and progressive row reveal.
    """
    w, h = get_resolution(script_data.get("aspect_ratio", "16:9"))
    is_square = (w == h)
    language = script_data.get("language", "English")

    # Modern Executive Off-White / Slate Theme for LinkedIn 1:1, Deep Navy Slate for 16:9 Explainer
    if is_square:
        bg_main = (248, 250, 252, 255)
        card_bg = (255, 255, 255, 255)
        card_border = (203, 213, 225, 255)
        header_bg = (15, 23, 42, 255)
        accent = (37, 99, 235, 255)
        row_alt = (241, 245, 249, 255)
        text_primary = (15, 23, 42, 255)
        text_muted = (51, 65, 85, 255)
    else:
        bg_main = (11, 17, 30, 255)
        card_bg = (20, 29, 48, 255)
        card_border = (51, 65, 85, 255)
        header_bg = (30, 58, 138, 255)
        accent = (56, 189, 248, 255)
        row_alt = (26, 38, 62, 255)
        text_primary = (248, 250, 252, 255)
        text_muted = (203, 213, 225, 255)

    canvas = Image.new("RGBA", (w, h), bg_main)
    draw = ImageDraw.Draw(canvas)

    pad = 44 if is_square else 40
    top_bar_h = 122 if is_square else 102
    draw.rectangle((0, 0, w, top_bar_h), fill=header_bg)
    draw.rectangle((0, top_bar_h, w, top_bar_h + 5), fill=accent)

    badge_font = _load_font(17, bold=True, language="English")
    title_font = _load_font(30 if is_square else 32, bold=True, language=language)
    sec_tag = str(scene.get("chapter_title") or "EXECUTIVE BRIEF").upper()
    headline = _shape_text(scene.get("headline") or f"Key Insight #{slide_idx}", language)

    draw.text((pad, 18), f"0{slide_idx} / 0{total_slides}  •  {sec_tag[:34]}", font=badge_font, fill=(125, 211, 252, 255))
    draw.text((pad, 48), headline[:48], font=title_font, fill=(255, 255, 255, 255))

    content_y1 = top_bar_h + 26
    content_y2 = h - 82

    if is_square:
        vis_h = int((content_y2 - content_y1) * 0.40)
        vis_w = w - (pad * 2)
        vis_resized = visual_img.convert("RGBA").resize((vis_w, vis_h), Image.Resampling.LANCZOS)
        canvas.paste(vis_resized, (pad, content_y1))
        draw.rounded_rectangle((pad, content_y1, pad + vis_w, content_y1 + vis_h), radius=14, outline=card_border, width=3)
        tbl_x1, tbl_y1 = pad, content_y1 + vis_h + 20
        tbl_x2, tbl_y2 = w - pad, content_y2
    else:
        mid_x = int(w * 0.43)
        vis_w = mid_x - pad - 16
        vis_h = content_y2 - content_y1
        vis_resized = visual_img.convert("RGBA").resize((vis_w, vis_h), Image.Resampling.LANCZOS)
        canvas.paste(vis_resized, (pad, content_y1))
        draw.rounded_rectangle((pad, content_y1, pad + vis_w, content_y1 + vis_h), radius=14, outline=card_border, width=3)
        tbl_x1, tbl_y1 = mid_x + 14, content_y1
        tbl_x2, tbl_y2 = w - pad, content_y2

    headers = list(scene.get("table_headers") or ("Metric / Dimension", "Strategic Impact"))[:3]
    all_rows = list(scene.get("table_rows") or (("Core Driver", scene.get("dialogue", "Structured insight")[:40]),))[:4]
    shown_rows = all_rows[:max(1, visible_rows_count)]

    num_cols = max(1, len(headers))
    max_total_rows = len(all_rows) + 1
    tbl_w = tbl_x2 - tbl_x1
    tbl_h = tbl_y2 - tbl_y1
    col_w = tbl_w // num_cols
    row_h = min(88, tbl_h // max(2, max_total_rows))

    th_font = _load_font(20, bold=True, language=language)
    td_font = _load_font(18, bold=False, language=language)

    # Table Header
    draw.rounded_rectangle((tbl_x1, tbl_y1, tbl_x2, tbl_y1 + row_h - 4), radius=12, fill=header_bg)
    for c_idx, h_text in enumerate(headers):
        cx = tbl_x1 + (c_idx * col_w) + 16
        draw.text((cx, tbl_y1 + (row_h // 2) - 12), _shape_text(str(h_text)[:24], language), font=th_font, fill=(255, 255, 255, 255))

    # Progressive Table Rows
    for r_idx, row in enumerate(shown_rows):
        ry = tbl_y1 + ((r_idx + 1) * row_h)
        is_newest = (r_idx == len(shown_rows) - 1) and (visible_rows_count < len(all_rows))
        r_fill = card_bg if r_idx % 2 == 0 else row_alt
        r_outline = accent if is_newest else card_border
        draw.rounded_rectangle((tbl_x1, ry, tbl_x2, ry + row_h - 6), radius=10, fill=r_fill, outline=r_outline, width=2 if is_newest else 1)

        for c_idx in range(num_cols):
            cell_val = str(row[c_idx]) if c_idx < len(row) else "—"
            cx = tbl_x1 + (c_idx * col_w) + 16
            wrapped_cell = textwrap.fill(cell_val, width=max(12, col_w // 12))
            shaped_cell = "\n".join(_shape_text(ln, language) for ln in wrapped_cell.splitlines())
            c_color = text_primary if c_idx == 0 else text_muted
            draw.text((cx, ry + 13), shaped_cell, font=td_font, fill=c_color)

    # Takeaway Footer Bar
    takeaway = _shape_text(scene.get("key_takeaway") or script_data.get("synopsis", "")[:80], language)
    foot_font = _load_font(19, bold=True, language=language)
    draw.rectangle((0, h - 62, w, h), fill=header_bg)
    draw.text((pad, h - 43), f"KEY TAKEAWAY:  {takeaway[:74]}", font=foot_font, fill=(110, 231, 183, 255))

    return canvas.convert("RGB")

def _build_camera_vf(camera_move: str, width: int, height: int, total_frames: int) -> str:
    move = (camera_move or "push_in").lower().strip()
    if move == "pan_right":
        z_expr = "1.06"
        x_expr = f"(iw-iw/zoom)*(on/{max(1, total_frames)})"
        y_expr = "ih/2-(ih/zoom/2)"
    elif move == "pan_left":
        z_expr = "1.06"
        x_expr = f"(iw-iw/zoom)*(1 - on/{max(1, total_frames)})"
        y_expr = "ih/2-(ih/zoom/2)"
    elif move == "dramatic_shake":
        z_expr = "1.07"
        x_expr = "iw/2-(iw/zoom/2)+6*sin(on*0.9)"
        y_expr = "ih/2-(ih/zoom/2)+4*cos(on*1.1)"
    else:
        z_expr = "min(zoom+0.0009,1.08)"
        x_expr = "iw/2-(iw/zoom/2)"
        y_expr = "ih/2-(ih/zoom/2)"
    return f"scale={int(width*1.12)}:{int(height*1.12)},zoompan=z='{z_expr}':x='{x_expr}':y='{y_expr}':d={total_frames}:s={width}x{height}:fps=24,format=yuv420p"

def generate_visual_assets_and_clips(
    script_data: dict,
    output_dir: str,
    api_key: str = "",
    image_api_key: str = "",
    progress_callback=None,
) -> dict:
    os.makedirs(output_dir, exist_ok=True)
    scenes = [s for s in (script_data.get("scenes") or ()) if isinstance(s, dict)]
    width, height = get_resolution(script_data.get("aspect_ratio", "16:9"))
    style_prefix = script_data.get("style_prefix") or "Cinematic illustration"
    lighting_lock = script_data.get("lighting_lock") or "cinematic lighting"
    base_seed = script_data.get("master_seed") or random.randint(10000, 89999)
    is_static = script_data.get("is_static", False)
    is_explainer = script_data.get("is_explainer", False)

    location_cache = {}
    slide_paths = list()
    verified_clips = 0

    for idx, scene in enumerate(scenes):
        scene_num = scene["scene_number"]
        clip_path = os.path.join(output_dir, f"scene_{scene_num:03d}_clip.mp4")
        frame_path = os.path.join(output_dir, f"frame_{scene_num:03d}.png")

        if not scene.get("audio_path"):
            scene["audio_path"] = os.path.join(output_dir, f"scene_{scene_num:03d}_voice.mp3")
        if not os.path.exists(scene["audio_path"]) and not is_static:
            subprocess.run(
                ("ffmpeg", "-y", "-f", "lavfi", "-i", "anullsrc=r=44100:cl=mono", "-t", "3.0", "-c:a", "libmp3lame", scene["audio_path"]),
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )

        if is_static and os.path.exists(frame_path) and os.path.getsize(frame_path) > 5000:
            slide_paths.append(frame_path)
            verified_clips += 1
            continue
        if not is_static and os.path.exists(clip_path) and os.path.getsize(clip_path) > 15000:
            scene["video_clip_path"] = clip_path
            slide_paths.append(frame_path)
            verified_clips += 1
            continue

        if progress_callback:
            label = "Designing LinkedIn Slide" if is_static else "Animating Scene"
            progress_callback(idx, len(scenes), f"{label} {scene_num}/{len(scenes)}...")

        loc_id = (scene.get("location_id") or f"scene_{scene_num}").strip()
        if loc_id in location_cache:
            bg_img = location_cache[loc_id].copy()
            if scene_num % 2 == 0:
                mx, my = int(width * 0.04), int(height * 0.04)
                bg_img = bg_img.crop((mx, my, width - mx, height - my)).resize((width, height), Image.Resampling.LANCZOS)
        else:
            raw_prompt = scene.get("background_prompt") or scene.get("dialogue") or "cinematic scenery"
            full_prompt = f"{style_prefix}, {raw_prompt}, {lighting_lock}, high detail, zero text, no words, no watermark"
            bg_img = _fetch_clean_image(full_prompt, width, height, seed=base_seed + (scene_num * 53), api_key=api_key, image_api_key=image_api_key)
            location_cache[loc_id] = bg_img.copy()

        duration = float(scene.get("duration", 3.2))
        total_frames = max(int(duration * 24), 24)
        cam_vf = _build_camera_vf(scene.get("camera_move", "push_in"), width, height, total_frames)

        if is_explainer or is_static:
            all_rows = list(scene.get("table_rows") or (("Key Point", "Overview"),))[:4]
            final_frame = _render_editorial_table_card(bg_img, script_data, scene, scene_num, len(scenes), visible_rows_count=len(all_rows))
            final_frame.save(frame_path, format="PNG")
            scene["frame_path"] = frame_path
            slide_paths.append(frame_path)

            if not is_static:
                num_stages = max(1, len(all_rows))
                stage_files = list()
                for r_step in range(1, num_stages + 1):
                    st_img = _render_editorial_table_card(bg_img, script_data, scene, scene_num, len(scenes), visible_rows_count=r_step)
                    st_png = os.path.join(output_dir, f"frame_{scene_num:03d}_row{r_step}.png")
                    st_img.save(st_png, format="PNG")
                    stage_files.append((st_png, max(0.4, duration / num_stages)))

                concat_txt = os.path.join(output_dir, f"img_seq_{scene_num:03d}.txt")
                with open(concat_txt, "w", encoding="utf-8") as f:
                    for p_png, p_dur in stage_files:
                        f.write(f"file '{os.path.abspath(p_png).replace(chr(92), '/')}'\n")
                        f.write(f"duration {p_dur:.3f}\n")
                    f.write(f"file '{os.path.abspath(stage_files[-1][0]).replace(chr(92), '/')}'\n")

                subprocess.run(
                    (
                        "ffmpeg", "-y", "-threads", "2",
                        "-f", "concat", "-safe", "0", "-i", concat_txt,
                        "-i", scene["audio_path"],
                        "-vf", "fps=24,format=yuv420p",
                        "-c:v", "libx264", "-preset", "ultrafast", "-crf", "23",
                        "-c:a", "aac", "-b:a", "192k",
                        "-t", str(duration),
                        clip_path,
                    ),
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    check=True,
                )
                scene["video_clip_path"] = clip_path
                verified_clips += 1
        else:
            raw_bg_png = os.path.join(output_dir, f"raw_bg_{scene_num:03d}.png")
            bg_img.convert("RGB").save(raw_bg_png, format="PNG")
            motion_bg_mp4 = os.path.join(output_dir, f"motion_bg_{scene_num:03d}.mp4")

            subprocess.run(
                (
                    "ffmpeg", "-y", "-threads", "2",
                    "-loop", "1", "-i", raw_bg_png,
                    "-vf", cam_vf,
                    "-t", str(duration),
                    "-c:v", "libx264", "-preset", "ultrafast", "-crf", "24",
                    motion_bg_mp4,
                ),
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                check=True,
            )

            env = list(scene.get("speech_envelope") or (0.4, 0.8, 0.5, 0.7))
            ratios = (0.28, 0.54, 0.80, 1.00)
            hud_files = list()

            for st_idx, rat in enumerate(ratios):
                env_idx = min(len(env) - 1, int(rat * (len(env) - 1)))
                amp = float(env[env_idx])
                transparent_base = Image.new("RGBA", (width, height), (0, 0, 0, 0))
                hud_only = _render_story_dialogue_hud(transparent_base, script_data, scene, rat, amp, st_idx)
                hud_png = os.path.join(output_dir, f"hud_{scene_num:03d}_st{st_idx}.png")
                hud_only.save(hud_png, format="PNG")
                hud_files.append((hud_png, max(0.3, duration * 0.25)))

                if st_idx == len(ratios) - 1:
                    preview_comp = _render_story_dialogue_hud(bg_img, script_data, scene, 1.0, 0.7, st_idx)
                    preview_comp.save(frame_path, format="PNG")

            scene["frame_path"] = frame_path
            slide_paths.append(frame_path)

            hud_seq_txt = os.path.join(output_dir, f"hud_seq_{scene_num:03d}.txt")
            with open(hud_seq_txt, "w", encoding="utf-8") as f:
                for p_png, p_dur in hud_files:
                    f.write(f"file '{os.path.abspath(p_png).replace(chr(92), '/')}'\n")
                    f.write(f"duration {p_dur:.3f}\n")
                f.write(f"file '{os.path.abspath(hud_files[-1][0]).replace(chr(92), '/')}'\n")

            subprocess.run(
                (
                    "ffmpeg", "-y", "-threads", "2",
                    "-i", motion_bg_mp4,
                    "-f", "concat", "-safe", "0", "-i", hud_seq_txt,
                    "-i", scene["audio_path"],
                    "-filter_complex", "[1:v]format=rgba[hud];[0:v][hud]overlay=0:0:format=auto:shortest=1,fps=24,format=yuv420p[vout]",
                    "-map", "[vout]", "-map", "2:a",
                    "-c:v", "libx264", "-preset", "ultrafast", "-crf", "23",
                    "-c:a", "aac", "-b:a", "192k",
                    "-t", str(duration),
                    clip_path,
                ),
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                check=True,
            )
            scene["video_clip_path"] = clip_path
            verified_clips += 1

    script_data["slide_paths"] = slide_paths
    script_data["visual_qa"] = {
        "passed": verified_clips == len(scenes) and len(scenes) > 0,
        "verified_visuals": verified_clips,
        "total_expected": len(scenes),
    }
    return script_data
