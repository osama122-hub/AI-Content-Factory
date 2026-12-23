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
from PIL import Image, ImageDraw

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
    # Allows moody dark midnight fog scenes while still blocking flat blank gradients
    return overall_std > 12.0 and edge_energy > 2.2

def _validate_video_file(video_path: str) -> bool:
    if not os.path.exists(video_path) or os.path.getsize(video_path) < 30000:
        return False
    cmd = ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=nb_frames,duration", "-of", "csv=p=0", video_path]
    res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    return bool(res.stdout.strip())

def _build_strict_env_constraints(scene: dict) -> tuple[str, str]:
    """Derives hard positive and negative visual constraints from setting_type & weather_state."""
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

def _fetch_verified_ai_frame(prompt: str, negative_prompt: str, width: int, height: int, seed: int, scene_num: int) -> Image.Image:
    full_query = f"{prompt} | avoid: {negative_prompt}"
    encoded = urllib.parse.quote(full_query[:450])
    req_h = int(height * 1.08)
    domains = ("https://pollinations.ai", "https://pollinations.ai")
    models = ("flux", "turbo")

    for attempt in range(5):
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
        time.sleep(2 + attempt * 2)

    raise RuntimeError(
        f"Scene {scene_num} image server timed out and Colab GPU URL was unreachable or returned an error. Check your Colab tab output!"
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

def _render_colab_gpu_clip(
    scene: dict,
    characters: dict,
    global_style: str,
    width: int,
    height: int,
    output_clip: str,
    colab_url: str,
) -> bool:
    endpoint = colab_url.rstrip("/") + "/generate_scene_video"
    subject = scene.get("on_screen_subject") or scene.get("active_speaker", "Narrator")
    if subject.lower() == "narrator" and characters:
        subject = next(iter(characters.keys()))
    char_desc = characters.get(subject, "")

    camera_angle = scene.get("camera_angle", "medium_closeup")
    pos_env, neg_env = _build_strict_env_constraints(scene)
    visual_anchors = scene.get("visual_anchors", "")
    is_speaking = scene.get("active_speaker", "Narrator").lower() != "narrator"

    for attempt in range(2):
        try:
            with open(scene["audio_path"], "rb") as f:
                files = {"audio": ("voice.mp3", f, "audio/mpeg")}
                data = {
                    "prompt": f"{global_style}. {camera_angle} of {subject} ({char_desc}), {pos_env}, {visual_anchors}, {scene.get('video_motion_prompt', '')}",
                    "character_prompt": f"{global_style}. {camera_angle} portrait of {subject} ({char_desc}), {pos_env}, {visual_anchors}",
                    "negative_prompt": neg_env,
                    "speaker": subject,
                    "character_desc": char_desc,
                    "style_bible": global_style,
                    "shot_type": "dialogue_closeup" if is_speaking else "action_wide",
                    "duration": str(scene.get("duration", 3.0)),
                    "width": str(width),
                    "height": str(height),
                }
                resp = requests.post(endpoint, data=data, files=files, timeout=300)
                if resp.status_code == 200 and len(resp.content) > 30000:
                    with open(output_clip, "wb") as out:
                        out.write(resp.content)
                    if _validate_video_file(output_clip):
                        return True
        except Exception:
            time.sleep(2)
    return False

def _render_unified_fullframe_clip(
    scene: dict, characters: dict, global_style: str, width: int, height: int, output_clip: str, locked_seed: int
):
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
        f"{global_style}. {camera_angle} shot featuring {subject} ({char_desc}) clearly visible in frame. "
        f"{pos_env}. {visual_anchors}. {scene.get('video_motion_prompt', '')}, "
        "single unified scene, natural lighting integration, sharp focus"
    )

    canvas_w = int(width * 1.16)
    canvas_h = int(height * 1.12)
    base_img = _fetch_verified_ai_frame(unified_prompt, neg_env, canvas_w, canvas_h, seed=locked_seed, scene_num=scene_num)

    speech_env = _extract_audio_envelope(scene["audio_path"], fps, total_frames)
    setting = (scene.get("setting_type") or "OUTDOOR_EXTERIOR").upper()
    env_fx = (scene.get("environment_fx") or "none").lower()
    if setting == "INDOOR_INTERIOR" and env_fx in ("storm_rain", "ocean_spray"):
        env_fx = "none"

    rng = random.Random(locked_seed + scene_num)
    particles = list()
    if env_fx != "none":
        count = 45 if env_fx == "storm_rain" else 20
        for _ in range(count):
            if env_fx == "storm_rain":
                particles.append({"x": rng.uniform(0, width), "y": rng.uniform(0, height), "vx": -4.5, "vy": 14.0, "len": rng.randint(12, 22), "alpha": rng.randint(95, 165)})
            elif env_fx == "fire_embers":
                particles.append({"x": rng.uniform(0, width), "y": rng.uniform(0, height), "vx": rng.uniform(-1.2, 1.2), "vy": rng.uniform(-3.0, -1.0), "r": rng.randint(2, 4), "alpha": rng.randint(120, 210)})

    ffmpeg_cmd = [
        "ffmpeg", "-y", "-f", "rawvideo", "-vcodec", "rawvideo",
        "-s", f"{width}x{height}", "-pix_fmt", "rgb24", "-r", str(fps),
        "-i", "-", "-i", scene["audio_path"],
        "-c:v", "libx264", "-preset", "fast", "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-b:a", "192k", "-shortest", output_clip,
    ]
    proc = subprocess.Popen(ffmpeg_cmd, stdin=subprocess.PIPE, stderr=subprocess.DEVNULL)

    max_shift_x = canvas_w - width
    max_shift_y = canvas_h - height
    direction = 1 if scene_num % 2 == 1 else -1

    for f_idx in range(total_frames):
        t = f_idx / max(1, total_frames - 1)
        sec = f_idx / fps
        voice_amp = float(speech_env[f_idx])

        prog = t if direction == 1 else (1.0 - t)
        cx = int(prog * max_shift_x)
        cy = int((max_shift_y * 0.5) + math.sin(sec * 1.5) * (max_shift_y * 0.25) - (voice_amp * 4))
        cy = max(0, min(max_shift_y, cy))

        frame = base_img.crop((cx, cy, cx + width, cy + height)).copy()

        if particles:
            fx_layer = Image.new("RGBA", (width, height), (0, 0, 0, 0))
            fx_draw = ImageDraw.Draw(fx_layer)
            for p in particles:
                p["x"] = (p["x"] + p["vx"]) % width
                p["y"] = (p["y"] + p["vy"]) % height
                px, py = int(p["x"]), int(p["y"])
                if env_fx == "storm_rain":
                    fx_draw.line([(px, py), (px - 5, py + p["len"])], fill=(200, 220, 245, p["alpha"]), width=1)
                elif env_fx == "fire_embers":
                    pr = p["r"]
                    fx_draw.ellipse([px - pr, py - pr, px + pr, py + pr], fill=(255, 145, 50, p["alpha"]))
            frame = Image.alpha_composite(frame, fx_layer)

        proc.stdin.write(frame.convert("RGB").tobytes())

    proc.stdin.close()
    proc.wait()

def generate_scene_videos(script_data: dict, output_dir: str, colab_gpu_url: str = "", api_key: str = "", progress_callback=None) -> dict:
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
            progress_callback(idx, len(scenes), f"Rendering unified scene {scene_num}/{len(scenes)}...")

        rendered_on_gpu = False
        if colab_gpu_url and colab_gpu_url.strip():
            rendered_on_gpu = _render_colab_gpu_clip(scene, characters, global_style, width, height, clip_path, colab_gpu_url.strip())

        if not rendered_on_gpu:
            _render_unified_fullframe_clip(scene, characters, global_style, width, height, clip_path, locked_seed)

        if not _validate_video_file(clip_path):
            raise RuntimeError(f"Asset validation failed for Scene {scene_num}: invalid video output.")

        scene["video_clip_path"] = clip_path
        scene["render_mode"] = "Colab AI Acting + Motion GPU" if rendered_on_gpu else "Unified Full-Frame Cinema"

    return script_data
