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
    shot_cat = (scene.get("shot_category") or "DIALOGUE_ACTING").upper()

    pos_tags = list()
    neg_tags = list(["pasted cutout", "green screen halo", "floating head", "distorted hands", "full body wide shot", "hair length change", "watermark", "text", "blurry"])

    if shot_cat == "EVENT_ENVIRONMENT":
        pos_tags.append("dramatic wide cinematic event shot, rich atmospheric depth")
        neg_tags.extend(["smiling portrait", "talking head closeup", "looking at camera smiling"])
    else:
        pos_tags.append("chest-up medium close-up portrait, authentic serious dramatic expression, unified background lighting")
        neg_tags.extend(["smiling happily", "grinning", "empty room without person", "still life object"])

    if setting == "INDOOR_INTERIOR":
        pos_tags.append("strictly inside enclosed interior architecture, walls, warm lantern light")
        neg_tags.extend(["open ocean waves", "sea cave", "outdoor beach", "open sky", "stars"])
    else:
        pos_tags.append("outdoor exterior coastal setting")
        neg_tags.extend(["indoor living room", "bedroom"])

    if weather == "THICK_MIDNIGHT_FOG":
        pos_tags.append("dense pitch-black midnight fog, heavy mist, dark moody atmosphere")
        neg_tags.extend(["clear starry sky", "bright daylight", "golden sunny sky", "blue sky"])
    elif weather == "DRIVING_RAIN_STORM":
        pos_tags.append("dark stormy midnight gale, heavy pouring rain, storm clouds")
        neg_tags.extend(["sunny sky", "golden sunset", "bright daylight", "calm clear weather"])
    elif weather == "WARM_LANTERN_INTERIOR":
        pos_tags.append("moody warm oil-lantern interior lighting, deep realistic shadows")
        neg_tags.extend(["bright daylight", "sunbeams"])

    return ", ".join(pos_tags), ", ".join(neg_tags)

def _generate_via_huggingface(prompt: str, width: int, height: int, seed: int, hf_token: str):
    clean_token = (hf_token or "").strip().strip("'\"")
    if not clean_token or not clean_token.startswith("hf_"):
        return None

    hf_models = (
        "black-forest-labs/FLUX.1-schnell",
        "stabilityai/stable-diffusion-xl-base-1.0",
    )
    headers = {"Authorization": f"Bearer {clean_token}", "Content-Type": "application/json"}
    payload = {
        "inputs": prompt[:480],
        "parameters": {"width": min(width, 1024), "height": min(height, 1024), "seed": seed},
    }

    for model_name in hf_models:
        api_url = "https://" + "router.huggingface.co" + "/hf-inference/models/" + model_name
        for attempt in range(2):
            try:
                resp = requests.post(api_url, headers=headers, json=payload, timeout=70)
                if resp.status_code == 200 and "image" in resp.headers.get("content-type", ""):
                    img = Image.open(io.BytesIO(resp.content)).convert("RGBA")
                    resized = img.resize((width, height), Image.Resampling.LANCZOS)
                    if _validate_image_quality(resized):
                        return resized
                elif resp.status_code in (401, 403):
                    raise RuntimeError(f"Hugging Face token rejected ({resp.status_code}): enable 'Make calls to Inference Providers' on your HF token.")
            except RuntimeError:
                raise
            except Exception:
                pass
            time.sleep(3 + attempt * 2)
    return None

def _generate_via_gemini_native(prompt: str, width: int, height: int, api_key: str):
    if not api_key:
        return None
    client = genai.Client(api_key=api_key)
    aspect_hint = "vertical 9:16 portrait framing" if height > width else ("square 1:1 framing" if height == width else "widescreen 16:9 cinema framing")
    full_prompt = f"Generate a single full-bleed cinematic frame ({aspect_hint}) with no borders or text: {prompt}"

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

    hf_img = _generate_via_huggingface(full_query, width, height, seed, image_api_key)
    if hf_img is not None:
        return hf_img

    gemini_img = _generate_via_gemini_native(full_query, width, height, api_key)
    if gemini_img is not None:
        return gemini_img

    encoded = urllib.parse.quote(full_query[:440])
    req_h = int(height * 1.08)
    headers = {"User-Agent": "Mozilla/5.0"}
    if image_api_key and not image_api_key.startswith("hf_"):
        headers["Authorization"] = f"Bearer {image_api_key.strip()}"
        base_host = "https://" + "gen." + "pollinations.ai"
    else:
        base_host = "https://" + "image." + "pollinations.ai"

    models = ("flux", "turbo")
    for attempt in range(4):
        model_name = models[attempt % len(models)]
        cur_seed = seed + (attempt * 37)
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
        time.sleep(5 + attempt * 3)

    raise RuntimeError(f"Asset Validation Gate halted Scene {scene_num}: image endpoints timed out after retries.")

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

def _render_unified_cinema_clip(scene: dict, characters: dict, global_style: str, width: int, height: int, output_clip: str, base_seed: int, api_key: str = "", image_api_key: str = ""):
    fps = 24
    duration = scene["duration"]
    total_frames = max(int(duration * fps), 24)
    scene_num = scene["scene_number"]

    # Unique per-scene seed so backgrounds NEVER recycle across shots
    scene_seed = base_seed + (scene_num * 1009)

    shot_cat = (scene.get("shot_category") or "DIALOGUE_ACTING").upper()
    speaker = scene.get("active_speaker", "Narrator")
    if speaker.lower() == "narrator":
        shot_cat = "EVENT_ENVIRONMENT"

    location = scene.get("location_setting", "coastal lighthouse")
    pos_env, neg_env = _build_strict_env_constraints(scene)
    visual_anchors = scene.get("visual_anchors", "")

    if shot_cat == "EVENT_ENVIRONMENT":
        unified_prompt = (
            f"{global_style}. Location: {location}. {pos_env}. "
            f"Cinematic event scene: {visual_anchors}. {scene.get('video_motion_prompt', '')}, "
            "unified full-frame composition, dramatic lighting, sharp focus"
        )
    else:
        subject = scene.get("on_screen_subject") or speaker
        char_desc = characters.get(subject, "")
        unified_prompt = (
            f"{global_style}. Location: {location}. Chest-up medium close-up portrait of {subject} ({char_desc}). "
            f"{pos_env}. {visual_anchors}. {scene.get('video_motion_prompt', '')}, "
            "unified full-frame composition, natural depth of field, integrated lighting, sharp focus"
        )

    canvas_w = int(width * 1.16)
    canvas_h = int(height * 1.12)
    base_img = _fetch_verified_ai_frame(unified_prompt, neg_env, canvas_w, canvas_h, seed=scene_seed, scene_num=scene_num, api_key=api_key, image_api_key=image_api_key)

    y_norm = np.linspace(0.0, 1.0, height, dtype=np.float32)[:, None]
    x_norm = np.linspace(-1.0, 1.0, width, dtype=np.float32)[None, :]
    depth_weight = np.clip((y_norm * 0.75) + (1.0 - np.abs(x_norm)) * 0.35, 0.15, 1.0)

    speech_env = _extract_audio_envelope(scene["audio_path"], fps, total_frames)
    setting = (scene.get("setting_type") or "OUTDOOR_EXTERIOR").upper()
    env_fx = (scene.get("environment_fx") or "none").lower()
    if setting == "INDOOR_INTERIOR" and env_fx in ("storm_rain", "ocean_spray"):
        env_fx = "none"

    rng = random.Random(scene_seed)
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
        # Organic head-nod / breathing micro-motion + 3D depth parallax
        head_nod = math.sin(sec * 2.4) * (3.0 + voice_amp * 5.0)
        shift_x = (prog * max_shift_x * 0.52) + (depth_weight * prog * max_shift_x * 0.44) + math.sin(sec * 1.3) * 4.0
        shift_y = (max_shift_y * 0.5) + np.sin(sec * 1.6) * (max_shift_y * 0.22) - (depth_weight * (voice_amp * 7.0 + head_nod))

        sample_x = np.clip((grid_x + shift_x).astype(np.int32), 0, canvas_w - 1)
        sample_y = np.clip((grid_y + shift_y).astype(np.int32), 0, canvas_h - 1)
        warped_rgb = base_arr[sample_y, sample_x]
        frame = Image.fromarray(warped_rgb, mode="RGB").convert("RGBA")

        if setting == "INDOOR_INTERIOR":
            flicker = 1.0 + math.sin(sec * 6.5) * 0.03 + (voice_amp * 0.035)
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

def generate_scene_videos(script_data: dict, output_dir: str, colab_gpu_url: str = "", api_key: str = "", image_api_key: str = "", progress_callback=None) -> dict:
    os.makedirs(output_dir, exist_ok=True)
    width, height = get_resolution(script_data.get("aspect_ratio", "16:9"))
    global_style = script_data.get("global_style_constant") or script_data.get("style_bible", "Cinematic 3D Animation")
    characters = script_data.get("characters", {})
    scenes = list(script_data.get("scenes") or ())
    base_seed = random.randint(10000, 89999)

    for idx, scene in enumerate(scenes):
        scene_num = scene["scene_number"]
        clip_path = os.path.join(output_dir, f"scene_{scene_num:02d}_clip.mp4")

        if progress_callback:
            progress_callback(idx, len(scenes), f"Rendering unique scene {scene_num}/{len(scenes)}...")

        _render_unified_cinema_clip(scene, characters, global_style, width, height, clip_path, base_seed, api_key=api_key, image_api_key=image_api_key)

        if not _validate_video_file(clip_path):
            raise RuntimeError(f"Asset validation failed for Scene {scene_num}: invalid video output.")

        scene["video_clip_path"] = clip_path
        scene["render_mode"] = "Unified Full-Frame 3D Cinema"

    return script_data
