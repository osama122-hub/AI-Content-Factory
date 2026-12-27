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
    clean = re.sub(r"\([^)]+\)|\*[^*]+\*", "", str(text or "")).strip()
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
        draw.line([(0, y), (width, y)], fill=(int(18 + 25 * ratio), int(24 + 35 * ratio), int(42 + 45 * ratio), 255))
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

def _render_story_dialogue_hud(bg_img: Image.Image, script_data: dict, scene: dict, visible_dialogue: str) -> Image.Image:
    canvas = bg_img.convert("RGBA")
    w, h = canvas.size
    is_vertical = h > w
    language = script_data.get("language", "English")

    speaker = (scene.get("active_speaker") or "Narrator").strip()
    emotion = str(scene.get("emotion", "default")).lower()
    expr = str(scene.get("portrait_expression", "neutral")).lower()
    accent = EMOTION_ACCENTS.get(emotion, EMOTION_ACCENTS["default"])

    box_margin_x = int(w * (0.05 if is_vertical else 0.07))
    box_h = int(h * (0.24 if is_vertical else 0.25))
    box_y2 = h - int(h * (0.06 if is_vertical else 0.05))
    box_y1 = box_y2 - box_h
    box_x1, box_x2 = box_margin_x, w - box_margin_x

    overlay = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    odraw = ImageDraw.Draw(overlay)

    odraw.rounded_rectangle((box_x1, box_y1, box_x2, box_y2), radius=22, fill=(12, 16, 26, 224), outline=(*accent, 235), width=3)

    portraits = script_data.get("portrait_images") or {}
    portrait_path = portraits.get(f"{speaker}::{expr}") or portraits.get(f"{speaker}::neutral")
    text_left_x = box_x1 + 26

    if portrait_path and os.path.exists(portrait_path):
        pad = 16
        av_size = box_h - (pad * 2)
        av_x = box_x1 + pad
        av_y = box_y1 + pad
        avatar = Image.open(portrait_path).convert("RGBA").resize((av_size, av_size), Image.Resampling.LANCZOS)

        mask = Image.new("L", (av_size, av_size), 0)
        ImageDraw.Draw(mask).rounded_rectangle((0, 0, av_size, av_size), radius=16, fill=255)
        overlay.paste(avatar, (av_x, av_y), mask)
        odraw.rounded_rectangle((av_x, av_y, av_x + av_size, av_y + av_size), radius=16, outline=(*accent, 255), width=3)
        text_left_x = av_x + av_size + 22

    name_font = _load_font(23 if is_vertical else 25, bold=True, language=language)
    tag_font = _load_font(15 if is_vertical else 17, bold=True, language="English")
    body_font = _load_font(23 if is_vertical else 25, bold=False, language=language)

    pill_h = 38
    pill_y1 = box_y1 - (pill_h // 2)
    shaped_speaker = _shape_text(speaker.upper(), language)
    name_bbox = odraw.textbbox((0, 0), shaped_speaker, font=name_font)
    pill_w = (name_bbox[2] - name_bbox[0]) + 36
    odraw.rounded_rectangle((text_left_x, pill_y1, text_left_x + pill_w, pill_y1 + pill_h), radius=12, fill=(*accent, 255))
    odraw.text((text_left_x + 18, pill_y1 + 5), shaped_speaker, font=name_font, fill=(15, 18, 25, 255))

    if emotion and emotion != "default":
        odraw.text((text_left_x + pill_w + 16, pill_y1 + 9), f"● {emotion.upper()}", font=tag_font, fill=(*accent, 240))

    avail_px = (box_x2 - 24) - text_left_x
    avg_char_w = 12 if is_vertical else 13
    wrap_cols = max(22, int(avail_px / avg_char_w))
    clean_vis = re.sub(r"\([^)]+\)|\*[^*]+\*", "", visible_dialogue).strip()
    raw_lines = textwrap.wrap(clean_vis, width=wrap_cols)[:4]

    cur_y = box_y1 + 32
    line_step = 32 if is_vertical else 36
    for line in raw_lines:
        shaped_line = _shape_text(line, language)
        odraw.text((text_left_x, cur_y), shaped_line, font=body_font, fill=(245, 248, 255, 255))
        cur_y += line_step

    return Image.alpha_composite(canvas, overlay).convert("RGB")


def _render_table_presentation_card(visual_img: Image.Image, script_data: dict, scene: dict, slide_idx: int, total_slides: int) -> Image.Image:
    w, h = get_resolution(script_data.get("aspect_ratio", "16:9"))
    is_square = (w == h)
    language = script_data.get("language", "English")

    canvas = Image.new("RGBA", (w, h), (13, 18, 30, 255))
    draw = ImageDraw.Draw(canvas)

    pad = 44 if is_square else 40
    header_h = 110 if is_square else 95
    draw.rectangle((0, 0, w, header_h), fill=(20, 28, 46, 255))
    draw.line([(0, header_h), (w, header_h)], fill=(56, 189, 248, 255), width=3)

    badge_font = _load_font(18, bold=True, language="English")
    title_font = _load_font(30 if is_square else 32, bold=True, language=language)
    headline = _shape_text(scene.get("headline") or f"Key Insight #{slide_idx}", language)

    draw.text((pad, 18), f"SLIDE {slide_idx:02d} / {total_slides:02d}  •  {script_data.get('title', 'Visual Brief').upper()[:42]}", font=badge_font, fill=(56, 189, 248, 255))
    draw.text((pad, 46), headline[:48], font=title_font, fill=(248, 250, 252, 255))

    content_y1 = header_h + 26
    content_y2 = h - 78

    if is_square:
        vis_h = int((content_y2 - content_y1) * 0.42)
        vis_w = w - (pad * 2)
        vis_resized = visual_img.convert("RGBA").resize((vis_w, vis_h), Image.Resampling.LANCZOS)
        canvas.paste(vis_resized, (pad, content_y1))
        draw.rectangle((pad, content_y1, pad + vis_w, content_y1 + vis_h), outline=(51, 65, 85, 255), width=2)
        tbl_x1, tbl_y1 = pad, content_y1 + vis_h + 22
        tbl_x2, tbl_y2 = w - pad, content_y2
    else:
        mid_x = int(w * 0.43)
        vis_w = mid_x - pad - 16
        vis_h = content_y2 - content_y1
        vis_resized = visual_img.convert("RGBA").resize((vis_w, vis_h), Image.Resampling.LANCZOS)
        canvas.paste(vis_resized, (pad, content_y1))
        draw.rectangle((pad, content_y1, pad + vis_w, content_y1 + vis_h), outline=(51, 65, 85, 255), width=2)
        tbl_x1, tbl_y1 = mid_x + 12, content_y1
        tbl_x2, tbl_y2 = w - pad, content_y2

    headers = list(scene.get("table_headers") or ("Metric / Aspect", "Key Details"))[:3]
    rows = list(scene.get("table_rows") or (("Core Concept", scene.get("dialogue", "Structured overview")[:40]),))[:4]
    num_cols = max(1, len(headers))
    num_rows = len(rows) + 1

    tbl_w = tbl_x2 - tbl_x1
    tbl_h = tbl_y2 - tbl_y1
    col_w = tbl_w // num_cols
    row_h = min(84, tbl_h // max(2, num_rows))

    th_font = _load_font(20, bold=True, language=language)
    td_font = _load_font(18, bold=False, language=language)

    draw.rounded_rectangle((tbl_x1, tbl_y1, tbl_x2, tbl_y1 + row_h), radius=10, fill=(30, 58, 138, 255))
    for c_idx, h_text in enumerate(headers):
        cx = tbl_x1 + (c_idx * col_w) + 14
        draw.text((cx, tbl_y1 + (row_h // 2) - 11), _shape_text(str(h_text)[:24], language), font=th_font, fill=(255, 255, 255, 255))

    for r_idx, row in enumerate(rows):
        ry = tbl_y1 + ((r_idx + 1) * row_h)
        bg_col = (22, 30, 48, 255) if r_idx % 2 == 0 else (28, 38, 60, 255)
        draw.rectangle((tbl_x1, ry, tbl_x2, ry + row_h - 4), fill=bg_col, outline=(51, 65, 85, 255), width=1)
        for c_idx in range(num_cols):
            cell_val = str(row[c_idx]) if c_idx < len(row) else "—"
            cx = tbl_x1 + (c_idx * col_w) + 14
            wrapped_cell = textwrap.fill(cell_val, width=max(12, col_w // 12))
            shaped_cell = "\n".join(_shape_text(ln, language) for ln in wrapped_cell.splitlines())
            draw.text((cx, ry + 12), shaped_cell, font=td_font, fill=(226, 232, 240, 255))

    takeaway = _shape_text(scene.get("key_takeaway") or script_data.get("synopsis", "")[:80], language)
    foot_font = _load_font(19, bold=True, language=language)
    draw.rectangle((0, h - 58, w, h), fill=(15, 23, 42, 255))
    draw.text((pad, h - 41), f"💡 {takeaway[:78]}", font=foot_font, fill=(52, 211, 153, 255))

    return canvas.convert("RGB")


def generate_visual_assets_and_clips(
    script_data: dict,
    output_dir: str,
    api_key: str = "",
    image_api_key: str = "",
    progress_callback=None,
) -> dict:
    os.makedirs(output_dir, exist_ok=True)
    scenes = list(script_data.get("scenes") or ())
    width, height = get_resolution(script_data.get("aspect_ratio", "16:9"))
    style_prefix = script_data.get("style_prefix", "Cinematic illustration")
    lighting_lock = script_data.get("lighting_lock", "cinematic lighting")
    base_seed = script_data.get("master_seed") or random.randint(10000, 89999)
    is_static = script_data.get("is_static", False)
    is_explainer = script_data.get("is_explainer", False)

    location_cache = {}
    slide_paths = list()

    for idx, scene in enumerate(scenes):
        scene_num = scene["scene_number"]
        if not scene.get("audio_path"):
            scene["audio_path"] = os.path.join(output_dir, f"scene_{scene_num:03d}_voice.mp3")
        if not os.path.exists(scene["audio_path"]) and not is_static:
            subprocess.run(("ffmpeg", "-y", "-f", "lavfi", "-i", "anullsrc=r=44100:cl=mono", "-t", "3.0", "-c:a", "libmp3lame", scene["audio_path"]), stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

        clip_path = os.path.join(output_dir, f"scene_{scene_num:03d}_clip.mp4")
        frame_path = os.path.join(output_dir, f"frame_{scene_num:03d}.png")

        if is_static and os.path.exists(frame_path):
            slide_paths.append(frame_path)
            continue
        if not is_static and os.path.exists(clip_path) and os.path.getsize(clip_path) > 15000:
            scene["video_clip_path"] = clip_path
            slide_paths.append(frame_path)
            continue

        if progress_callback:
            label = "Designing LinkedIn Slide" if is_static else "Rendering Scene"
            progress_callback(idx, len(scenes), f"{label} {scene_num}/{len(scenes)}...")

        loc_id = (scene.get("location_id") or f"scene_{scene_num}").strip()
        if loc_id in location_cache:
            bg_img = location_cache[loc_id].copy()
            if scene_num % 2 == 0:
                margin_x, margin_y = int(width * 0.04), int(height * 0.04)
                bg_img = bg_img.crop((margin_x, margin_y, width - margin_x, height - margin_y)).resize((width, height), Image.Resampling.LANCZOS)
        else:
            raw_prompt = scene.get("background_prompt") or scene.get("dialogue") or "cinematic scenery"
            full_prompt = f"{style_prefix}, {raw_prompt}, {lighting_lock}, high detail, zero text, no words, no watermark"
            bg_img = _fetch_clean_image(full_prompt, width, height, seed=base_seed + (scene_num * 53), api_key=api_key, image_api_key=image_api_key)
            location_cache[loc_id] = bg_img.copy()

        if is_explainer or is_static:
            final_frame = _render_table_presentation_card(bg_img, script_data, scene, scene_num, len(scenes))
            final_frame.save(frame_path, format="PNG")
            scene["frame_path"] = frame_path
            slide_paths.append(frame_path)

            if not is_static:
                duration = float(scene.get("duration", 3.2))
                total_frames = max(int(duration * 24), 24)
                zoom_expr = "min(zoom+0.0006,1.04)" if scene_num % 2 == 1 else "if(lte(zoom,1.0),1.04,max(1.001,zoom-0.0006))"
                vf = f"scale={int(width*1.08)}:{int(height*1.08)},zoompan=z='{zoom_expr}':x='iw/2-(iw/zoom/2)':y='ih/2-(ih/zoom/2)':d={total_frames}:s={width}x{height}:fps=24,format=yuv420p"
                subprocess.run(
                    ("ffmpeg", "-y", "-threads", "2", "-loop", "1", "-i", frame_path, "-i", scene["audio_path"], "-vf", vf, "-c:v", "libx264", "-preset", "ultrafast", "-crf", "23", "-c:a", "aac", "-b:a", "192k", "-t", str(duration), clip_path),
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    check=True,
                )
                scene["video_clip_path"] = clip_path
        else:
            full_dialogue = str(scene.get("dialogue", "")).strip()
            words = full_dialogue.split()
            duration = float(scene.get("duration", 3.2))

            if len(words) >= 6:
                cuts = (max(2, len(words) // 3), max(4, (2 * len(words)) // 3), len(words))
                stage_texts = tuple(" ".join(words[:c]) for c in cuts)
                stage_weights = (0.32, 0.33, 0.35)
            else:
                stage_texts = (full_dialogue,)
                stage_weights = (1.0,)

            stage_files = list()
            for st_idx, (st_text, st_w) in enumerate(zip(stage_texts, stage_weights)):
                st_img = _render_story_dialogue_hud(bg_img, script_data, scene, st_text)
                st_png = os.path.join(output_dir, f"frame_{scene_num:03d}_st{st_idx}.png")
                st_img.save(st_png, format="PNG")
                stage_files.append((st_png, max(0.3, duration * st_w)))
                if st_idx == len(stage_texts) - 1:
                    st_img.save(frame_path, format="PNG")

            scene["frame_path"] = frame_path
            slide_paths.append(frame_path)

            concat_img_txt = os.path.join(output_dir, f"img_seq_{scene_num:03d}.txt")
            with open(concat_img_txt, "w", encoding="utf-8") as f:
                for p_png, p_dur in stage_files:
                    f.write(f"file '{os.path.abspath(p_png).replace(chr(92), '/')}'\n")
                    f.write(f"duration {p_dur:.3f}\n")
                f.write(f"file '{os.path.abspath(stage_files[-1][0]).replace(chr(92), '/')}'\n")

            subprocess.run(
                (
                    "ffmpeg", "-y", "-threads", "2",
                    "-f", "concat", "-safe", "0", "-i", concat_img_txt,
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

    script_data["slide_paths"] = slide_paths
    return script_data
