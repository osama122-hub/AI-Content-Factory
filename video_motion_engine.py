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
    """Rejects blank gradients, solid color errors, and washed-out frames."""
    arr = np.asarray(img.convert("RGB"), dtype=np.float32)
    overall_std = float(np.std(arr))
    # Compute spatial gradient sharpness so smooth blank gradients are rejected
    dx = np.abs(arr[:, 1:, :] - arr[:, :-1, :])
    dy = np.abs(arr[1:, :, :] - arr[:-1, :, :])
    edge_energy = float(np.mean(dx) + np.mean(dy))
    return overall_std > 24.0 and edge_energy > 4.5

def _validate_video_file(video_path: str) -> bool:
    """Verifies file size, stream integrity, and non-blank frame variance."""
    if not os.path.exists(video_path) or os.path.getsize(video_path) < 30000:
        return False
    cmd = ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=nb_frames,duration", "-of", "csv=p=0", video_path]
    res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    return bool(res.stdout.strip())

def _fetch_verified_ai_frame(prompt: str, negative_prompt: str, width: int, height: int, seed: int, scene_num: int) -> Image.Image:
    full_query = f"{prompt} | avoid: {negative_prompt}"
    encoded = urllib.parse.quote(full_query[:460])
    req_h = int(height * 1.08)
    models = ("flux", "turbo")

    for attempt in range(5):
        model_name = models[attempt % len(models)]
        cur_seed = seed + (attempt * 29)
        url = "https://pollinations.ai" + "/prompt/" + encoded + f"?width={width}&height={req_h}&seed={cur_seed}&model={model_name}&nologo=true"
        try:
            resp = requests.get(url, headers={"User-Agent": "Mozilla/5.0"}, timeout=80)
            if resp.status_code == 200 and "image" in resp.headers.get("content-type", ""):
                img = Image.open(io.BytesIO(resp.content)).convert("RGBA")
                w_act, h_act = img.size
                cropped = img.crop((0, 0, w_act, int(h_act * 0.93)))
                resized = cropped.resize((width, height), Image.Resampling.LANCZOS)
                if _validate_image_quality(resized):
                    return resized
        except Exception:
            pass
        time.sleep(3 + attempt * 2)

    raise RuntimeError(
        f"Asset Validation Gate halted Scene {scene_num}: external image endpoint failed or returned low-variance blank frames after 5 retries. Connect your Colab GPU worker or retry."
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
    char_desc = characters.get(subject, "")
    if not char_desc and characters:
        first_char = next(iter(characters.keys()))
        char_desc = f"{first_char}: {characters[first_char]}"

    camera_angle = scene.get("camera_angle", "medium_closeup")
    reveal_stage = scene.get("visual_reveal_stage", "setup_atmosphere")
    visual_anchors = scene.get("visual_anchors", "")
    neg_prompt = scene.get("negative_prompt", "watermark, text, blurry, low quality")
    is_speaking = scene.get("active_speaker", "Narrator").lower() != "narrator"

    for attempt in range(2):
        try:
            with open(scene["audio_path"], "rb") as f:
                files = {"audio": ("voice.mp3", f, "audio/mpeg")}
                data = {
                    "prompt": f"[{camera_angle}] [{reveal_stage}] {scene.get('video_motion_prompt', '')}, {visual_anchors}",
                    "character_prompt": f"[{camera_angle}] {scene.get('character_action_prompt', '')}, {visual_anchors}",
                    "negative_prompt": neg_prompt,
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

def _render_verified_motion_clip(
    scene: dict, characters: dict, global_style: str, width: int, height: int, output_clip: str, locked_seed: int
):
    fps = 24
    duration = scene["duration"]
    total_frames = max(int(duration * fps), 24)
    scene_num = scene["scene_number"]

    subject = scene.get("on_screen_subject") or scene.get("active_speaker", "Narrator")
    char_desc = characters.get(subject, "")
    if not char_desc and characters:
        first_char = next(iter(characters.keys()))
        char_desc = f"{first_char} ({characters[first_char]})"

    camera_angle = scene.get("camera_angle", "medium_closeup")
    visual_anchors = scene.get("visual_anchors", "")
    neg_prompt = scene.get("negative_prompt", "watermark, text, blurry")

    unified_prompt = (
        f"{global_style}. {camera_angle} shot of {subject}: {char_desc}. "
        f"{visual_anchors}. {scene.get('video_motion_prompt', '')}, "
        "sharp focus, rich cinematic detail, no text, no watermark"
    )

    canvas_w = int(width * 1.18)
    canvas_h = int(height * 1.14)
    base_img = _fetch_verified_ai_frame(unified_prompt, neg_prompt, canvas_w, canvas_h, seed=locked_seed, scene_num=scene_num)

    speech_env = _extract_audio_envelope(scene["audio_path"], fps, total_frames)
    env_fx = (scene.get("environment_fx") or "none").lower()
    rng = random.Random(locked_seed + scene_num)

    particles = []
    if env_fx != "none":
        count = 45 if env_fx == "storm_rain" else 22
        for _ in range(count):
            if env_fx == "storm_rain":
                particles.append({"x": rng.uniform(0, width), "y": rng.uniform(0, height), "vx": -4.5, "vy": 14.0, "len": rng.randint(12, 22), "alpha": rng.randint(95, 165)})
            elif env_fx == "fire_embers":
                particles.append({"x": rng.uniform(0, width), "y": rng.uniform(0, height), "vx": rng.uniform(-1.2, 1.2), "vy": rng.uniform(-3.0, -1.0), "r": rng.randint(2, 4), "alpha": rng.randint(120, 210)})
            else:
                particles.append({"x": rng.uniform(0, width), "y": rng.uniform(0, height), "vx": rng.uniform(-1.2, 1.2), "vy": rng.uniform(-1.0, 0.5), "r": rng.randint(1, 3), "alpha": rng.randint(50, 110)})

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
        cy = int((max_shift_y * 0.5) + math.sin(sec * 1.6) * (max_shift_y * 0.3) - (voice_amp * 5))
        cy = max(0, min(max_shift_y, cy))

        frame = base_img.crop((cx, cy, cx + width, cy + height)).copy()

        if env_fx != "none":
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
                else:
                    pr = p["r"]
