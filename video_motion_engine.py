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
from PIL import Image, ImageDraw, ImageFilter

def get_resolution(aspect_ratio: str) -> tuple[int, int]:
    if aspect_ratio == "9:16":
        return (720, 1280)
    elif aspect_ratio == "1:1":
        return (1024, 1024)
    return (1280, 720)

def _fetch_ai_image(prompt: str, width: int, height: int, seed: int, api_key: str = "") -> Image.Image:
    encoded = urllib.parse.quote(prompt[:420])
    url = "https://pollinations.ai" + "/prompt/" + encoded + f"?width={width}&height={height}&seed={seed}&model=flux&nologo=true"
    for attempt in range(3):
        try:
            resp = requests.get(url, headers={"User-Agent": "Mozilla/5.0"}, timeout=75)
            if resp.status_code == 200 and "image" in resp.headers.get("content-type", ""):
                img = Image.open(io.BytesIO(resp.content)).convert("RGBA")
                return img.resize((width, height), Image.Resampling.LANCZOS)
        except Exception:
            pass
        time.sleep(3 + attempt * 2)

    if "solid bright green" in prompt.lower():
        return Image.new("RGBA", (width, height), (0, 255, 0, 255))

    img = Image.new("RGBA", (width, height), (18, 26, 48, 255))
    draw = ImageDraw.Draw(img)
    for y in range(height):
        ratio = y / max(1, height)
        draw.line([(0, y), (width, y)], fill=(int(18 + ratio * 45), int(28 + ratio * 65), int(62 + ratio * 85), 255))
    return img

def _extract_character_sprite(char_img: Image.Image) -> Image.Image:
    arr = np.array(char_img.convert("RGBA"), dtype=np.float32)
    h, w = arr.shape[:2]
    corners = np.array([arr[5, 5, :3], arr[5, -6, :3], arr[-6, 5, :3], arr[-6, -6, :3]])
    bg_color = np.median(corners, axis=0)
    corner_spread = np.max(np.std(corners, axis=0))

    if corner_spread < 25.0:
        dist = np.sqrt(np.sum((arr[:, :, :3] - bg_color) ** 2, axis=2))
        alpha = np.clip((dist - 28.0) * 6.0, 0, 255).astype(np.uint8)
        arr[:, :, 3] = alpha
        sprite = Image.fromarray(arr.astype(np.uint8), mode="RGBA")
        bbox = sprite.getbbox()
        return sprite.crop(bbox) if bbox else sprite

    y_grid, x_grid = np.ogrid[:h, :w]
    nx = (x_grid - w / 2.0) / (w * 0.44)
    ny = (y_grid - h / 2.0) / (h * 0.46)
    rad = np.sqrt(nx**2 + ny**2)
    mask = np.clip((1.05 - rad) * 4.5, 0.0, 1.0) * 255.0
    arr[:, :, 3] = mask.astype(np.uint8)
    return Image.fromarray(arr.astype(np.uint8), mode="RGBA")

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

def _render_multilayer_animated_clip(
    scene: dict, style_bible: str, width: int, height: int, output_clip: str, seed: int, api_key: str = ""
):
    fps = 24
    duration = scene["duration"]
    total_frames = max(int(duration * fps), 24)

    bg_w = int(width * 1.35)
    bg_h = int(height * 1.15)
    bg_prompt = f"{scene['background_prompt']}, {style_bible}, wide establishing shot, no people, empty scenery"
    bg_img = _fetch_ai_image(bg_prompt, bg_w, bg_h, seed=seed, api_key=api_key).resize((bg_w, bg_h), Image.Resampling.LANCZOS)

    char_size = min(width, height)
    char_prompt = f"{scene['character_action_prompt']}, {style_bible}, medium portrait isolated on a plain solid bright green studio background, centered"
    raw_char = _fetch_ai_image(char_prompt, char_size, char_size, seed=seed + 101, api_key=api_key)
    sprite = _extract_character_sprite(raw_char)
    has_character = sprite.getbbox() is not None and sprite.width > 40 and sprite.height > 40

    if has_character:
        target_char_h = int(height * 0.65)
        aspect = sprite.width / max(1, sprite.height)
        target_char_w = max(80, min(int(target_char_h * aspect), int(width * 0.72)))
        sprite = sprite.resize((target_char_w, target_char_h), Image.Resampling.LANCZOS)
    else:
        target_char_w, target_char_h = 100, 100

    speech_env = _extract_audio_envelope(scene["audio_path"], fps, total_frames)
    rng = random.Random(seed)
    particles = [{"x": rng.uniform(0, width), "y": rng.uniform(0, height), "vx": rng.uniform(-1.8, 1.8), "vy": rng.uniform(-2.2, -0.4), "r": rng.randint(2, 5), "alpha": rng.randint(70, 170)} for _ in range(30)]
    action = scene.get("action_type", "gesture_talk")

    ffmpeg_cmd = ["ffmpeg", "-y", "-f", "rawvideo", "-vcodec", "rawvideo", "-s", f"{width}x{height}", "-pix_fmt", "rgb24", "-r", str(fps), "-i", "-", "-i", scene["audio_path"], "-c:v", "libx264", "-preset", "fast", "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "192k", "-shortest", output_clip]
    proc = subprocess.Popen(ffmpeg_cmd, stdin=subprocess.PIPE, stderr=subprocess.DEVNULL)

    max_bg_shift_x = bg_w - width
    max_bg_shift_y = bg_h - height

    for f_idx in range(total_frames):
        t = f_idx / max(1, total_frames - 1)
        sec = f_idx / fps
        voice_amp = float(speech_env[f_idx])

        bg_x = int(t * max_bg_shift_x)
        bg_y = int((max_bg_shift_y * 0.5) + math.sin(sec * 1.8) * (max_bg_shift_y * 0.35))
        frame = bg_img.crop((bg_x, bg_y, bg_x + width, bg_y + height)).copy()

        if has_character:
            base_y = height - target_char_h - int(height * 0.03)
            tilt_deg = 0.0
            scale_y = 1.0 + (voice_amp * 0.035)

            if action == "walk_right":
                char_x = int(width * 0.12 + t * (width * 0.45))
                char_y = int(base_y - abs(math.sin(sec * 7.5)) * 18)
                tilt_deg = math.sin(sec * 7.5) * 3.0
            elif action == "walk_left":
                char_x = int(width * 0.58 - t * (width * 0.45))
                char_y = int(base_y - abs(math.sin(sec * 7.5)) * 18)
                tilt_deg = math.sin(sec * 7.5) * 3.0
            elif action == "run":
                char_x = int(width * 0.08 + t * (width * 0.55))
                char_y = int(base_y - abs(math.sin(sec * 13.0)) * 28)
                tilt_deg = -6.0 + math.sin(sec * 13.0) * 4.0
            elif action == "jump":
                char_x = int(width * 0.32 + t * (width * 0.15))
                char_y = int(base_y - abs(math.sin(sec * 3.2)) * (height * 0.16))
                tilt_deg = math.cos(sec * 3.2) * 5.0
            else:
                char_x = int((width - target_char_w) * 0.5 + math.sin(sec * 1.5) * 14)
                char_y = int(base_y - (voice_amp * 12 + abs(math.sin(sec * 3.0)) * 5))
                tilt_deg = math.sin(sec * 4.0) * (1.5 + voice_amp * 3.0)

            dyn_h = max(40, int(target_char_h * scale_y))
            dyn_sprite = sprite.resize((target_char_w, dyn_h), Image.Resampling.BILINEAR)
            if abs(tilt_deg) > 0.2:
                dyn_sprite = dyn_sprite.rotate(tilt_deg, resample=Image.Resampling.BILINEAR, expand=True)

            paste_y = char_y - (dyn_h - target_char_h)
            frame.paste(dyn_sprite, (char_x, paste_y), dyn_sprite)

        fx_layer = Image.new("RGBA", (width, height), (0, 0, 0, 0))
        fx_draw = ImageDraw.Draw(fx_layer)
        for p in particles:
            p["x"] = (p["x"] + p["vx"]) % width
            p["y"] = (p["y"] + p["vy"]) % height
            px, py, pr = int(p["x"]), int(p["y"]), p["r"]
            fx_draw.ellipse([px - pr, py - pr, px + pr, py + pr], fill=(255, 240, 190, p["alpha"]))

        frame = Image.alpha_composite(frame, fx_layer)
        proc.stdin.write(frame.convert("RGB").tobytes())

    proc.stdin.close()
    proc.wait()

def generate_scene_videos(script_data: dict, output_dir: str, colab_gpu_url: str = "", api_key: str = "", progress_callback=None) -> dict:
    os.makedirs(output_dir, exist_ok=True)
    width, height = get_resolution(script_data.get("aspect_ratio", "16:9"))
    style_bible = script_data.get("style_bible", "Cinematic 3D Animation")
    characters = script_data.get("characters", {})
    scenes = script_data.get("scenes", [])
    base_seed = random.randint(1000, 99999)

    for idx, scene in enumerate(scenes):
        scene_num = scene["scene_number"]
        clip_path = os.path.join(output_dir, f"scene_{scene_num:02d}_clip.mp4")

        if progress_callback:
            progress_callback(idx, len(scenes), f"Rendering moving video for Scene {scene_num}/{len(scenes)}...")

        rendered_on_gpu = False
        if colab_gpu_url and colab_gpu_url.strip():
            rendered_on_gpu = _render_colab_gpu_clip(scene, characters, style_bible, width, height, clip_path, colab_gpu_url.strip())

        if not rendered_on_gpu:
            _render_multilayer_animated_clip(scene, style_bible, width, height, clip_path, base_seed + scene_num, api_key=api_key)

        scene["video_clip_path"] = clip_path
        scene["render_mode"] = "Colab AI Acting + Motion GPU" if rendered_on_gpu else "2.5D Multi-Layer Animation"

    return script_data

