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


def get_resolution(aspect_ratio: str) -> tuple[int, int]:
    if aspect_ratio == "9:16":
        return (720, 1280)
    elif aspect_ratio == "1:1":
        return (1080, 1080)
    return (1280, 720)


def _shape_text(text: str, language: str = "English") -> str:
    """Reshapes Urdu/Arabic RTL script so characters connect properly in Pillow."""
    clean = re.sub(r"\[[^\]]+\]|\*[^*]+\*", "", str(text or "")).strip()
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
        candidates = [
            "/usr/share/fonts/truetype/noto/NotoNastaliqUrdu-Regular.ttf",
            "/usr/share/fonts/truetype/noto/NotoSansArabic-Bold.ttf" if bold else "/usr/share/fonts/truetype/noto/NotoSansArabic-Regular.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        ]
    elif language == "Hindi":
        candidates = [
            "/usr/share/fonts/truetype/noto/NotoSansDevanagari-Bold.ttf" if bold else "/usr/share/fonts/truetype/noto/NotoSansDevanagari-Regular.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        ]
    else:
        candidates = [
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf" if bold else "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
            "/usr/share/fonts/truetype/noto/NotoSans-Bold.ttf" if bold else "/usr/share/fonts/truetype/noto/NotoSans-Regular.ttf",
            "C:\\Windows\\Fonts\\arialbd.ttf" if bold else "C:\\Windows\\Fonts\\arial.ttf",
            "/System/Library/Fonts/Helvetica.ttc",
        ]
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
            if response and response.candidates:
                for part in response.candidates[0].content.parts:
                    if getattr(part, "inline_data", None) and part.inline_data.data:
                        img = Image.open(io.BytesIO(part.inline_data.data)).convert("RGBA")
                        return img.resize((width, height), Image.Resampling.LANCZOS)
        except Exception:
            continue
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

    for attempt in range(4):
        model_name = models[attempt % len(models)]
        cur_seed = seed + (attempt * 37)
        if clean_img_key and not clean_img_key.startswith("hf_"):
            headers["Authorization"] = f"Bearer {clean_img_key}"
            url = f"https://pollinations.ai{encoded}?width={width}&height={req_h}&seed={cur_seed}&model={model_name}&nologo=true&key={clean_img_key}"
        else:
            url = f"https://pollinations.ai{encoded}?width={width}&height={req_h}&seed={cur_seed}&model={model_name}&nologo=true"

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
    """Generates reactive expression portraits (neutral, happy, sad, intense) only for needed character states."""
    os.makedirs(output_dir, exist_ok=True)
    if script_data.get("is_explainer") or script_data.get("is_static"):
        script_data["portrait_images"] = {}
        return script_data

    characters = script_data.get("characters") or {}
    style_prefix = script_data.get("style_prefix", "Vibrant 3D Pixar-style animation")
    base_seed = script_data.get("master_seed") or random.randint(10000, 89999)
    script_data["master_seed"] = base_seed

    needed_pairs = set()
    for sc in script_data.get("scenes") or []:
        sp = (sc.get("active_speaker") or "").strip()
        if sp in characters and sp.lower() != "narrator":
            expr = (sc.get("portrait_expression") or "neutral").lower()
            if expr not in EXPRESSION_PROMPTS:
                expr = "neutral"
            needed_pairs.add((sp, expr))

    portraits = {}
    for idx, (char_name, expr) in enumerate(sorted(needed_pairs)):
        char_desc = characters.get(char_name, "")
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
    """Composites the reactive character portrait + speaker badge + progressive dialogue text over the scene background."""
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

