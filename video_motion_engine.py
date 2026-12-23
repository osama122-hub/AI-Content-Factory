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

def _is_valid_image(img: Image.Image) -> bool:
    """Checks pixel variance to ensure the image is real art and not a blank/corrupt solid frame."""
    arr = np.asarray(img.convert("RGB"), dtype=np.float32)
    return float(np.std(arr)) > 18.0

def _is_valid_video(video_path: str) -> bool:
    """Validates file existence, non-trivial size (>25KB), and actual video stream duration."""
    if not os.path.exists(video_path) or os.path.getsize(video_path) < 25000:
        return False
    cmd = ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=nb_frames,duration", "-of", "csv=p=0", video_path]
    res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    return bool(res.stdout.strip())

def _fetch_validated_ai_image(prompt: str, negative_prompt: str, width: int, height: int, seed: int) -> Image.Image:
    full_query = f"{prompt} | avoid: {negative_prompt}"
    encoded = urllib.parse.quote(full_query[:460])
    req_h = int(height * 1.08)
    models = ["flux", "turbo"]

    for attempt in range(4):
        model_choice = models[attempt % len(models)]
        cur_seed = seed + (attempt * 17)
        url = "https://pollinations.ai" + "/prompt/" + encoded + f"?width={width}&height={req_h}&seed={cur_seed}&model={model_choice}&nologo=true"
        try:
            resp = requests.get(url, headers={"User-Agent": "Mozilla/5.0"}, timeout=75)
            if resp.status_code == 200 and "image" in resp.headers.get("content-type", ""):
                img = Image.open(io.BytesIO(resp.content)).convert("RGBA")
                w_actual, h_actual = img.size
                cropped = img.crop((0, 0, w_actual, int(h_actual * 0.93)))
                resized = cropped.resize((width, height), Image.Resampling.LANCZOS)
                if _is_valid_image(resized):
                    return resized
        except Exception:
            pass
        time.sleep(3 + attempt * 2)

    # Rich atmospheric emergency backdrop if all external servers are down
    img = Image.new("RGBA", (width, height), (14, 22, 38, 255))
    draw = ImageDraw.Draw(img)
    for y in range(height):
        ratio = y / max(1, height)
        draw.line([(0, y), (width, y)], fill=(int(14 + ratio * 30), int(22 + ratio * 45), int(44 + ratio * 70), 255))
    return img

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
    style_prefix: str,
    width: int,
    height: int,
    output_clip: str,
    colab_url: str,
) -> bool:
    endpoint = colab_url.rstrip("/") + "/generate_scene_video"
    speaker = scene.get("speaker", "Narrator")
    char_desc = characters.get(speaker, "")
    if not char_desc and characters:
        first_char = next(iter(characters.keys()))
        char_desc = f"{first_char}: {characters[first_char]}"

    visual_anchors = scene.get("visual_anchors", "")
    neg_prompt = scene.get("negative_prompt", "watermark, text, blurry, low quality")

    for attempt in range(2):
        try:
            with open(scene["audio_path"], "rb") as f:
                files = {"audio": ("voice.mp3", f, "audio/mpeg")}
                data = {
                    "prompt": f"{scene.get('video_motion_prompt', '')}, {visual_anchors}",
                    "character_prompt": f"{scene.get('character_action_prompt', '')}, {visual_anchors}",
                    "negative_prompt": neg_prompt,
                    "speaker": speaker,
                    "character_desc": char_desc,
                    "style_bible": style_prefix,
                    "shot_type": scene.get("shot_type", "dialogue_closeup"),
                    "duration": str(scene.get("duration", 3.0)),
                    "width": str(width),
                    "height": str(height),
                }
                resp = requests.post(endpoint, data=data, files=files, timeout=300)
                if resp.status_code == 200 and len(resp.content) > 25000:
                    with open(output_clip, "wb") as out:
                        out.write(resp.content)
                    if _is_valid_video(output_clip):
                        return True
        except Exception:
            time.sleep(2)
    return False

def _render_unified_cinema_motion_clip(
    scene: dict, characters: dict, style_prefix: str, width: int, height: int, output_clip: str, locked_seed: int
):
    fps = 24
    duration = scene["duration"]
    total_frames = max(int(duration * fps), 24)

    speaker = scene.get("speaker", "Narrator")
    char_desc = characters.get(speaker, "")
    if not char_desc and characters:
        first_char = next(iter(characters.keys()))
        char_desc = f"{first_char} ({characters[first_char]})"

    visual_anchors = scene.get("visual_anchors", "")
    neg_prompt = scene.get("negative_prompt", "watermark, text, blurry, sunny sky")

    # Lock master style prefix at the very front of every single prompt
    unified_prompt = (
        f"{style_prefix}. {visual_anchors}. {scene.get('video_motion_prompt', '')}, {char_desc}, "
        "active physical movement, cinematic composition, sharp focus, no text, no watermark"
    )

    canvas_w = int(width * 1.18)
    canvas_h = int(height * 1.14)
    base_img = _fetch_validated_ai_image(unified_prompt, neg_prompt, canvas_w, canvas_h, seed=locked_seed)

    speech_env = _extract_audio_envelope(scene["audio_path"], fps, total_frames)
    env_fx = (scene.get("environment_fx") or "none").lower()
    rng = random.Random(locked_seed + scene["scene_number"])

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
    direction = 1 if scene["scene_number"] % 2 == 1 else -1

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
                    fx_draw.ellipse([px - pr, py - pr, px + pr, py + pr], fill=(235, 242, 255, p["alpha"]))
            frame = Image.alpha_composite(frame, fx_layer)

        proc.stdin.write(frame.convert("RGB").tobytes())

    proc.stdin.close()
    proc.wait()

def generate_scene_videos(script_data: dict, output_dir: str, colab_gpu_url: str = "", api_key: str = "", progress_callback=None) -> dict:
    os.makedirs(output_dir, exist_ok=True)
    width, height = get_resolution(script_data.get("aspect_ratio", "16:9"))
    style_prefix = script_data.get("master_style_prefix") or script_data.get("style_bible", "Cinematic 3D Animation")
    characters = script_data.get("characters", {})
    scenes = script_data.get("scenes", [])
    locked_seed = random.randint(10000, 89999)

    for idx, scene in enumerate(scenes):
        scene_num = scene["scene_number"]
        clip_path = os.path.join(output_dir, f"scene_{scene_num:02d}_clip.mp4")

        if progress_callback:
            progress_callback(idx, len(scenes), f"Rendering moving video for Scene {scene_num}/{len(scenes)}...")

        rendered_on_gpu = False
        if colab_gpu_url and colab_gpu_url.strip():
            rendered_on_gpu = _render_colab_gpu_clip(scene, characters, style_prefix, width, height, clip_path, colab_gpu_url.strip())

        if not rendered_on_gpu:
            _render_unified_cinema_motion_clip(scene, characters, style_prefix, width, height, clip_path, locked_seed)

        if not _is_valid_video(clip_path):
            raise RuntimeError(f"Asset validation failed for Scene {scene_num}: invalid or empty video output.")

        scene["video_clip_path"] = clip_path
        scene["render_mode"] = "Colab AI Acting + Motion GPU" if rendered_on_gpu else "Unified Cinema Motion"

    return script_data
