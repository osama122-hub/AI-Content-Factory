import io
import math
import os
import random
import subprocess
import time
import urllib.parse
import wave
import numpy as np
import requests
from PIL import Image, ImageDraw, ImageEnhance, ImageFilter
from google import genai
from google.genai import types

def get_resolution(aspect_ratio: str) -> tuple[int, int]:
    if aspect_ratio == "9:16":
        return (720, 1280)
    elif aspect_ratio == "1:1":
        return (1024, 1024)
    return (1280, 720)

def _validate_image_quality(img: Image.Image) -> bool:
    arr = np.asarray(img.convert("RGB"), dtype=np.float32)
    overall_std = float(np.std(arr))
    dx = np.abs(arr[:, 1:, :] - arr[:, :-1, :])
    dy = np.abs(arr[1:, :, :] - arr[:-1, :, :])
    edge_energy = float(np.mean(dx) + np.mean(dy))
    return overall_std > 12.0 and edge_energy > 2.2

def _validate_video_file(video_path: str) -> bool:
    if not os.path.exists(video_path) or os.path.getsize(video_path) < 30000:
        return False
    cmd = ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=nb_frames,duration", "-of", "csv=p=0", video_path]
    res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    return bool(res.stdout.strip())

def _build_strict_env_constraints(scene: dict) -> tuple[str, str]:
    setting = (scene.get("setting_type") or "OUTDOOR_EXTERIOR").upper()
    weather = (scene.get("weather_state") or "DRIVING_RAIN_STORM").upper()

    pos_tags = list()
    neg_tags = list(["empty room", "still life object", "ceramic pitcher", "table without people", "anime style shift", "watermark", "text", "blurry", "ghosting", "cutout"])

    if setting == "INDOOR_INTERIOR":
        pos_tags.append("strictly inside enclosed interior room, wooden walls, warm lantern glow")
        neg_tags.extend(["ocean waves", "sea cave", "open sky", "outdoor beach", "cliffs", "stars"])
    else:
        pos_tags.append("outdoor exterior coastal environment")
        neg_tags.extend(["indoor living room", "bedroom"])

    if weather == "THICK_MIDNIGHT_FOG":
        pos_tags.append("dense pitch-black midnight fog, heavy mist, zero visibility sky")
        neg_tags.extend(["clear starry sky", "bright stars", "golden sunset", "sunny day", "blue sky"])
    elif weather == "DRIVING_RAIN_STORM":
        pos_tags.append("dark stormy midnight gale, heavy pouring rain, dark storm clouds")
        neg_tags.extend(["sunny sky", "golden sunset", "calm clear weather", "stars"])
    elif weather == "WARM_LANTERN_INTERIOR":
        pos_tags.append("dim moody candle and oil-lantern interior lighting, deep shadows")
        neg_tags.extend(["daylight", "sunbeams", "outdoor ocean"])

    return ", ".join(pos_tags), ", ".join(neg_tags)

def _generate_via_gemini_native(prompt: str, width: int, height: int, api_key: str) -> Image.Image | None:
    """Uses your free Google AI Studio key for fast, zero-rate-limit native image generation."""
    if not api_key:
        return None
    client = genai.Client(api_key=api_key)
    aspect_hint = "vertical 9:16 portrait framing" if height > width else ("square 1:1 framing" if height == width else "widescreen 16:9 cinema framing")
    full_prompt = f"Generate a single full-bleed cinematic image ({aspect_hint}) with no borders or text: {prompt}"

    image_models = ("gemini-2.5-flash-image", "gemini-2.0-flash-exp-image-generation")
    for model_name in image_models:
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
                        resized = img.resize((width, height), Image.Resampling.LANCZOS)
                        if _validate_image_quality(resized):
                            return resized
        except Exception:
            continue
    return None

def _fetch_verified_ai_frame(prompt: str, negative_prompt: str, width: int, height: int, seed: int, scene_num: int, api_key: str = "") -> Image.Image:
    full_query = f"{prompt}. Avoid: {negative_prompt}"

    # 1. Primary: Free Google Gemini Native Image Engine (uses your existing API key, ~2s, zero queue timeouts)
    gemini_img = _generate_via_gemini_native(full_query, width, height, api_key)
    if gemini_img is not None:
        return gemini_img

    # 2. Secondary: Pollinations Flux/Turbo with polite rate-limit backoff
    encoded = urllib.parse.quote(full_query[:450])
    req_h = int(height * 1.08)
    domains = ("https://pollinations.ai", "https://pollinations.ai")
    models = ("flux", "turbo")

    for attempt in range(4):
        domain = domains[attempt % len(domains)]
        model_name = models[attempt % len(models)]
        cur_seed = seed + (attempt * 31)
        url = domain + "/prompt/" + encoded + f"?width={width}&height={req_h}&seed={cur_seed}&model={model_name}&nologo=true"
        try:
            resp = requests.get(url, headers={"User-Agent": "Mozilla/5.0"}, timeout=75)
            if resp.status_code == 200 and "image" in resp.headers.get("content-type", ""):
                img = Image.open(io.BytesIO(resp.content)).convert("RGBA")
                w_act, h_act = img.size
                cropped = img.crop((0, 0, w_act, int(h_act * 0.93)))
                resized = cropped.resize((width, height), Image.Resampling.LANCZOS)
                if _validate_image_quality(resized):
                    return resized
        except Exception:
            pass
        time.sleep(5 + attempt * 3)

    raise RuntimeError(
        f"Asset Validation Gate halted Scene {scene_num}: both Gemini Image and backup endpoints failed after retries."
    )

def _extract_audio_envelope(audio_path: str, fps: int, total_frames: int) -> np.ndarray:
    wav_tmp = audio_path + ".tmp.wav"
    subprocess.run(["ffmpeg", "-y", "-i", audio_path, "-ac", "1", "-ar", "16000", wav_tmp], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    envelope = np.zeros(total_frames, dtype=np.float32)
    if os.path.exists(wav_tmp):
        try:
            with wave.open(wav_tmp, "rb") as wf:
                raw = wf.readframes(wf.getnframes())
                samples = np.frombuffer(raw, dtype=np.int16).astype(np.float32)
                if len(samples) > 0:
                    samples = np.abs(samples) / (np.max(np.abs(samples)) + 1e-6)
                    chunk = max(1, len(samples) // total_frames)
                    for i in range(total_frames):
                        seg = samples[i * chunk : (i + 1) * chunk]
                        if len(seg) > 0:
                            envelope[i] = float(np.mean(seg))
        finally:
            os.remove(wav_tmp)
    return np.clip(envelope * 2.2, 0.0, 1.0)

def _render_depth_parallax_motion_clip(
    scene: dict, characters: dict, global_style: str, width: int, height: int, output_clip: str, locked_seed: int, api_key: str = ""
):
    """
    Standalone CPU Cinema Motion Engine (zero Colab required):
    - Generates high-detail unified full-frame scene via Gemini Native Image
    - Applies 2.5D depth-weighted parallax displacement (foreground moves faster than background)
    - Adds speech-reactive camera breathing, dynamic lantern/lighting flicker, and environment physics
    """
    fps = 24
    duration = scene["duration"]
    total_frames = max(int(duration * fps), 24)
    scene_num = scene["scene_number"]

    subject = scene.get("on_screen_subject") or scene.get("active_speaker", "Narrator")
    if subject.lower() == "narrator" and characters:
        subject = next(iter(characters.keys()))
    char_desc = characters.get(subject, "")

    camera_angle = scene.get("camera_angle", "medium_closeup")
    pos_env, neg_env = _build_strict_env_constraints(scene)
    visual_anchors = scene.get("visual_anchors", "")

    unified_prompt = (
        f"{global_style}. {camera_angle} shot featuring {subject} ({char_desc}) clearly visible in foreground. "
        f"{pos_env}. {visual_anchors}. {scene.get('video_motion_prompt', '')}, "
        "single unified scene, rich depth of field, sharp focus"
    )

    canvas_w = int(width * 1.18)
    canvas_h = int(height * 1.14)
    base_img = _fetch_verified_ai_frame(unified_prompt, neg_env, canvas_w, canvas_h, seed=locked_seed, scene_num=scene_num, api_key=api_key)

    # Create a soft foreground depth mask (lower & center region shifts faster for true 3D parallax)
    y_norm = np.linspace(0.0, 1.0, height, dtype=np.float32)[:, None]
    x_norm = np.linspace(-1.0, 1.0, width, dtype=np.float32)[None, :]
    depth_weight = np.clip((y_norm * 0.75) + (1.0 - np.abs(x_norm)) * 0.35, 0.15, 1.0)

    speech_env = _extract_audio_envelope(scene["audio_path"], fps, total_frames)
    setting = (scene.get("setting_type") or "OUTDOOR_EXTERIOR").upper()
    env_fx = (scene.get("environment_fx") or "none").lower()
    if setting == "INDOOR_INTERIOR" and env_fx in ("storm_rain", "ocean_spray"):
        env_fx = "none"

    rng = random.Random(locked_seed + scene_num)
    particles = list()
    if env_fx != "none":
        count = 50 if env_fx == "storm_rain" else 22
        for _ in range(count):
            if env_fx == "storm_rain":
                particles.append({"x": rng.uniform(0, width), "y": rng.uniform(0, height), "vx": -5.0, "vy": 15.0, "len": rng.randint(14, 24), "alpha": rng.randint(100, 175)})
            elif env_fx == "fire_embers":
                particles.append({"x": rng.uniform(0, width), "y": rng.uniform(0, height), "vx": rng.uniform(-1.3, 1.3), "vy": rng.uniform(-3.2, -1.0), "r": rng.randint(2, 4), "alpha": rng.randint(120, 215)})

    ffmpeg_cmd = [
