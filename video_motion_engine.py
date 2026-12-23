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

def _fetch_ai_image(prompt: str, width: int, height: int, seed: int) -> Image.Image:
    encoded = urllib.parse.quote(prompt[:440])
    # Request slightly taller image and crop bottom 6% to eliminate any bottom-corner watermark cleanly
    req_h = int(height * 1.08)
    url = "https://pollinations.ai" + "/prompt/" + encoded + f"?width={width}&height={req_h}&seed={seed}&model=flux&nologo=true"
    for attempt in range(4):
        try:
            resp = requests.get(url, headers={"User-Agent": "Mozilla/5.0"}, timeout=75)
            if resp.status_code == 200 and "image" in resp.headers.get("content-type", ""):
                img = Image.open(io.BytesIO(resp.content)).convert("RGBA")
                w_actual, h_actual = img.size
                cropped = img.crop((0, 0, w_actual, int(h_actual * 0.93)))
                return cropped.resize((width, height), Image.Resampling.LANCZOS)
        except Exception:
            pass
        time.sleep(3 + attempt * 2)

    img = Image.new("RGBA", (width, height), (16, 24, 42, 255))
    draw = ImageDraw.Draw(img)
    for y in range(height):
        ratio = y / max(1, height)
        draw.line([(0, y), (width, y)], fill=(int(16 + ratio * 35), int(24 + ratio * 50), int(48 + ratio * 75), 255))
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
    style_bible: str,
    width: int,
    height: int,
    output_clip: str,
    colab_url: str,
) -> bool:
    try:
        endpoint = colab_url.rstrip("/") + "/generate_scene_video"
        speaker = scene.get("speaker", "Narrator")
        char_desc = characters.get(speaker, "")
        # If Narrator is speaking, pass the primary character description so visual consistency holds
        if not char_desc and characters:
            first_char = next(iter(characters.keys()))
            char_desc = f"{first_char}: {characters[first_char]}"

        with open(scene["audio_path"], "rb") as f:
            files = {"audio": ("voice.mp3", f, "audio/mpeg")}
            data = {
                "prompt": scene.get("video_motion_prompt", ""),
                "character_prompt": scene.get("character_action_prompt", ""),
                "speaker": speaker,
                "character_desc": char_desc,
                "style_bible": style_bible,
                "shot_type": scene.get("shot_type", "dialogue_closeup"),
                "duration": str(scene.get("duration", 3.0)),
                "width": str(width),
                "height": str(height),
            }
            resp = requests.post(endpoint, data=data, files=files, timeout=300)
            if resp.status_code == 200 and len(resp.content) > 10000:
                with open(output_clip, "wb") as out:
                    out.write(resp.content)
                return True
    except Exception:
        pass
    return False

def _render_unified_cinema_motion_clip(
    scene: dict, characters: dict, style_bible: str, width: int, height: int, output_clip: str, locked_seed: int
):
    """
    Renders a full-frame, watermark-free unified cinema shot with locked seed & character bible,
    dynamic camera tracking, audio-reactive speaking motion, and atmospheric particles.
    """
    fps = 24
    duration = scene["duration"]
    total_frames = max(int(duration * fps), 24)

    speaker = scene.get("speaker", "Narrator")
    char_desc = characters.get(speaker, "")
    if not char_desc and characters:
        first_char = next(iter(characters.keys()))
        char_desc = f"{first_char} ({characters[first_char]})"

    # Build unified full-frame prompt so character is INSIDE the scene (never floating on a blue box)
    unified_prompt = (
        f"{scene.get('video_motion_prompt', '')}, {char_desc}, {style_bible}, "
        "cinematic composition, sharp focus, rich detail, no text, no watermark"
    )

    canvas_w = int(width * 1.18)
    canvas_h = int(height * 1.14)
    base_img = _fetch_ai_image(unified_prompt, canvas_w, canvas_h, seed=locked_seed)

    speech_env = _extract_audio_envelope(scene["audio_path"], fps, total_frames)
    rng = random.Random(locked_seed + scene["scene_number"])
    particles = [
        {
            "x": rng.uniform(0, width),
            "y": rng.uniform(0, height),
            "vx": rng.uniform(-1.5, 1.5),
            "vy": rng.uniform(-1.8, -0.3),
            "r": rng.randint(1, 3),
            "alpha": rng.randint(55, 135),
        }
        for _ in range(24)
    ]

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

        fx_layer = Image.new("RGBA", (width, height), (0, 0, 0, 0))
        fx_draw = ImageDraw.Draw(fx_layer)
        for p in particles:
            p["x"] = (p["x"] + p["vx"]) % width
            p["y"] = (p["y"] + p["vy"]) % height
            px, py, pr = int(p["x"]), int(p["y"]), p["r"]
            fx_draw.ellipse([px - pr, py - pr, px + pr, py + pr], fill=(255, 242, 205, p["alpha"]))

        frame = Image.alpha_composite(frame, fx_layer)
        proc.stdin.write(frame.convert("RGB").tobytes())

    proc.stdin.close()
    proc.wait()

def generate_scene_videos(
    script_data: dict,
    output_dir: str,
    colab_gpu_url: str = "",
    api_key: str = "",
    progress_callback=None,
) -> dict:
    os.makedirs(output_dir, exist_ok=True)
    width, height = get_resolution(script_data.get("aspect_ratio", "16:9"))
    style_bible = script_data.get("style_bible", "Cinematic 3D Animation")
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
            rendered_on_gpu = _render_colab_gpu_clip(
                scene, characters, style_bible, width, height, clip_path, colab_gpu_url.strip()
            )

        if not rendered_on_gpu:
            _render_unified_cinema_motion_clip(
                scene, characters, style_bible, width, height, clip_path, locked_seed
            )

        scene["video_clip_path"] = clip_path
        scene["render_mode"] = "Colab AI Acting + Motion GPU" if rendered_on_gpu else "Unified Cinema Motion"

    return script_data
