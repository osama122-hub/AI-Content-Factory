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
from PIL import Image, ImageDraw, ImageEnhance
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

def _generate_via_gemini_native(prompt: str, width: int, height: int, api_key: str):
    if not api_key:
        return None
    client = genai.Client(api_key=api_key)
    aspect_hint = "vertical 9:16 portrait framing" if height > width else ("square 1:1 framing" if height == width else "widescreen 16:9 cinema framing")
    full_prompt = f"Generate a single full-bleed cinematic image ({aspect_hint}) with no borders or text: {prompt}"

    for model_name in ("gemini-2.5-flash-image", "gemini-2.0-flash-exp-image-generation"):
        try:
            response = client.models.generate_content(
                model=model_name,
                contents=full_prompt,
                config=types.GenerateContentConfig(response_modalities=["IMAGE"]),
            )
            if response and response.candidates:
                first_cand = next(iter(response.candidates))
                for part in first_cand.content.parts:
                    if getattr(part, "inline_data", None) and part.inline_data.data:
                        img = Image.open(io.BytesIO(part.inline_data.data)).convert("RGBA")
                        resized = img.resize((width, height), Image.Resampling.LANCZOS)
                        if _validate_image_quality(resized):
                            return resized
        except Exception:
            continue
    return None

def _fetch_verified_ai_frame(prompt: str, negative_prompt: str, width: int, height: int, seed: int, scene_num: int, api_key: str = "", image_api_key: str = "") -> Image.Image:
    full_query = f"{prompt}. Avoid: {negative_prompt}"

    # 1. Try Hugging Face Free Router if hf_ token provided
    hf_img = _generate_via_huggingface(full_query, width, height, image_api_key)
    if hf_img is not None:
        return hf_img

    # 2. Try Gemini Native Image if billing-enabled key
    gemini_img = _generate_via_gemini_native(full_query, width, height, api_key)
    if gemini_img is not None:
        return gemini_img

    # 3. Try Pollinations (authenticated gen.pollinations.ai if key provided, or public image.pollinations.ai)
    encoded = urllib.parse.quote(full_query[:440])
    req_h = int(height * 1.08)
    headers = {"User-Agent": "Mozilla/5.0"}
    if image_api_key and not image_api_key.startswith("hf_"):
        headers["Authorization"] = f"Bearer {image_api_key.strip()}"
        base_host = "https://" + "gen." + "pollinations.ai"
    else:
        base_host = "https://" + "image." + "pollinations.ai"

    models = ("flux", "turbo")
    for attempt in range(5):
        model_name = models[attempt % len(models)]
        cur_seed = seed + (attempt * 31)
        url = base_host + "/prompt/" + encoded + f"?width={width}&height={req_h}&seed={cur_seed}&model={model_name}&nologo=true"
        try:
            resp = requests.get(url, headers=headers, timeout=85)
            if resp.status_code == 200 and "image" in resp.headers.get("content-type", ""):
                img = Image.open(io.BytesIO(resp.content)).convert("RGBA")
                w_act, h_act = img.size
                cropped = img.crop((0, 0, w_act, int(h_act * 0.93)))
                resized = cropped.resize((width, height), Image.Resampling.LANCZOS)
                if _validate_image_quality(resized):
                    return resized
        except Exception:
            pass
        time.sleep(6 + attempt * 3)

    raise RuntimeError(f"Asset Validation Gate halted Scene {scene_num}: add a free Pollinations or Hugging Face key in the sidebar to bypass shared IP rate limits.")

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
    
def _render_depth_parallax_motion_clip(scene: dict, characters: dict, global_style: str, width: int, height: int, output_clip: str, locked_seed: int, api_key: str = "", image_api_key: str = ""):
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
    base_img = _fetch_verified_ai_frame(unified_prompt, neg_env, canvas_w, canvas_h, seed=locked_seed, scene_num=scene_num, api_key=api_key, image_api_key=image_api_key)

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

    ffmpeg_cmd = ["ffmpeg", "-y", "-f", "rawvideo", "-vcodec", "rawvideo", "-s", f"{width}x{height}", "-pix_fmt", "rgb24", "-r", str(fps), "-i", "-", "-i", scene["audio_path"], "-c:v", "libx264", "-preset", "fast", "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "192k", "-shortest", output_clip]
    proc = subprocess.Popen(ffmpeg_cmd, stdin=subprocess.PIPE, stderr=subprocess.DEVNULL)

    base_arr = np.asarray(base_img.convert("RGB"), dtype=np.uint8)
    max_shift_x = canvas_w - width
    max_shift_y = canvas_h - height
    direction = 1 if scene_num % 2 == 1 else -1
    grid_y, grid_x = np.mgrid[0:height, 0:width]

    for f_idx in range(total_frames):
        t = f_idx / max(1, total_frames - 1)
        sec = f_idx / fps
        voice_amp = float(speech_env[f_idx])

        prog = t if direction == 1 else (1.0 - t)
        shift_x = (prog * max_shift_x * 0.55) + (depth_weight * prog * max_shift_x * 0.42)
        shift_y = (max_shift_y * 0.5) + np.sin(sec * 1.7) * (max_shift_y * 0.25) - (depth_weight * voice_amp * 8.0)

        sample_x = np.clip((grid_x + shift_x).astype(np.int32), 0, canvas_w - 1)
        sample_y = np.clip((grid_y + shift_y).astype(np.int32), 0, canvas_h - 1)
        warped_rgb = base_arr[sample_y, sample_x]
        frame = Image.fromarray(warped_rgb, mode="RGB").convert("RGBA")

        if setting == "INDOOR_INTERIOR":
            flicker = 1.0 + math.sin(sec * 6.5) * 0.03 + (voice_amp * 0.04)
            frame = ImageEnhance.Brightness(frame).enhance(flicker)
        elif env_fx == "storm_rain" and abs(math.sin(sec * 3.1)) > 0.985:
            frame = ImageEnhance.Brightness(frame).enhance(1.25)

        if particles:
            fx_layer = Image.new("RGBA", (width, height), (0, 0, 0, 0))
            fx_draw = ImageDraw.Draw(fx_layer)
            for p in particles:
                p["x"] = (p["x"] + p["vx"]) % width
                p["y"] = (p["y"] + p["vy"]) % height
                px, py = int(p["x"]), int(p["y"])
                if env_fx == "storm_rain":
                    fx_draw.line([(px, py), (px - 5, py + p["len"])], fill=(205, 225, 250, p["alpha"]), width=1)
                elif env_fx == "fire_embers":
                    pr = p["r"]
                    fx_draw.ellipse([px - pr, py - pr, px + pr, py + pr], fill=(255, 145, 50, p["alpha"]))
            frame = Image.alpha_composite(frame, fx_layer)

        proc.stdin.write(frame.convert("RGB").tobytes())

    proc.stdin.close()
    proc.wait()

def _generate_via_huggingface(prompt: str, width: int, height: int, hf_token: str):
    if not hf_token or not hf_token.startswith("hf_"):
        return None
    api_url = "https://" + "router.huggingface.co" + "/hf-inference/models/black-forest-labs/FLUX.1-schnell"
    headers = {"Authorization": f"Bearer {hf_token}", "Content-Type": "application/json"}
    payload = {"inputs": prompt[:450], "parameters": {"width": min(width, 1024), "height": min(height, 1024)}}
    try:
        resp = requests.post(api_url, headers=headers, json=payload, timeout=60)
        if resp.status_code == 200 and "image" in resp.headers.get("content-type", ""):
            img = Image.open(io.BytesIO(resp.content)).convert("RGBA")
            resized = img.resize((width, height), Image.Resampling.LANCZOS)
            if _validate_image_quality(resized):
                return resized
    except Exception:
        pass
    return None

def generate_scene_videos(script_data: dict, output_dir: str, colab_gpu_url: str = "", api_key: str = "", image_api_key: str = "", progress_callback=None) -> dict:
    os.makedirs(output_dir, exist_ok=True)
    width, height = get_resolution(script_data.get("aspect_ratio", "16:9"))
    global_style = script_data.get("global_style_constant") or script_data.get("style_bible", "Cinematic 3D Animation")
    characters = script_data.get("characters", {})
    scenes = list(script_data.get("scenes") or ())
    locked_seed = random.randint(10000, 89999)

    for idx, scene in enumerate(scenes):
        scene_num = scene["scene_number"]
        clip_path = os.path.join(output_dir, f"scene_{scene_num:02d}_clip.mp4")

        if progress_callback:
            progress_callback(idx, len(scenes), f"Rendering 3D depth-parallax scene {scene_num}/{len(scenes)}...")

        _render_depth_parallax_motion_clip(scene, characters, global_style, width, height, clip_path, locked_seed, api_key=api_key, image_api_key=image_api_key)

        if not _validate_video_file(clip_path):
            raise RuntimeError(f"Asset validation failed for Scene {scene_num}: invalid video output.")

        scene["video_clip_path"] = clip_path
        scene["render_mode"] = "Standalone 3D Depth-Parallax Engine"

    return script_data
