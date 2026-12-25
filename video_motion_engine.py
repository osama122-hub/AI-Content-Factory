import base64
import cv2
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
from huggingface_hub import InferenceClient

def get_resolution(aspect_ratio: str) -> tuple[int, int]:
    if aspect_ratio == "9:16":
        return (720, 1280)
    elif aspect_ratio == "1:1":
        return (1024, 1024)
    return (1280, 720)

def compile_scene_prompt(script_data: dict, scene: dict, boost_cue: bool = False) -> tuple[str, str]:
    style_prefix = script_data.get("style_prefix") or script_data.get("global_style_constant", "Cinematic 3D Animation")
    lighting_lock = script_data.get("lighting_lock") or script_data.get("global_weather_time_lock", "cinematic lighting")
    landmark_lock = script_data.get("landmark_lock", "single solitary landmark, no duplicate buildings")
    characters = script_data.get("characters", {})

    shot_mode = (scene.get("shot_mode") or scene.get("shot_category") or "DIALOGUE_ACTING").upper()
    speaker = scene.get("active_speaker", "Narrator")
    if speaker.lower() == "narrator":
        shot_mode = "CHARACTER_ACTION"

    # Always resolve a real named character from the cast list so no shot is ever empty scenery
    subject = scene.get("on_screen_subject") or speaker
    if subject not in characters and characters:
        subject = next(iter(characters.keys()))
    char_token = characters.get(subject, "")

    location = scene.get("location_setting", "cinematic set")
    action_verb = scene.get("action_verb") or scene.get("visual_beat_prompt") or scene.get("video_motion_prompt", "")
    color_cue = (scene.get("required_color_cue") or "none").lower()
    setting = (scene.get("setting_type") or "OUTDOOR_EXTERIOR").upper()

    cue_prefix = ""
    if color_cue == "crimson_red_sky":
        cue_prefix = "vivid glowing crimson red distress flare streaking across dark midnight fog behind the character, "
    elif color_cue == "warm_amber_glow":
        cue_prefix = "warm golden amber lantern light illuminating the character, "

    if shot_mode in ("CHARACTER_ACTION", "EVENT_ENVIRONMENT", "ACTION_I2V"):
        compiled = (
            f"{style_prefix}. {cue_prefix}Medium wide cinematic action shot of {subject} ({char_token}) at {location}. "
            f"{subject} is {action_verb}. {lighting_lock}. {landmark_lock}. Character clearly visible in foreground, sharp focus"
        )
    else:
        compiled = (
            f"{style_prefix}. {cue_prefix}Chest-up medium close-up of {subject} ({char_token}) inside {location}. "
            f"Expression and pose: {action_verb}. {lighting_lock}. Unified lighting, sharp focus"
        )

    neg_tags = list([
        "empty landscape", "no people", "empty room", "duplicate landmark", "pasted cutout",
        "distorted hands", "watermark", "text", "blurry", "low quality"
    ])
    if setting == "INDOOR_INTERIOR":
        neg_tags.extend(["open ocean waves", "outdoor beach", "open sky"])

    return compiled, ", ".join(neg_tags)

def _critic_validate_frame(img: Image.Image, color_cue: str = "none") -> tuple[bool, str]:
    rgb = np.asarray(img.convert("RGB"), dtype=np.uint8)
    arr_f = rgb.astype(np.float32)
    overall_std = float(np.std(arr_f))
    dx = np.abs(arr_f[:, 1:, :] - arr_f[:, :-1, :])
    dy = np.abs(arr_f[1:, :, :] - arr_f[:-1, :, :])
    edge_energy = float(np.mean(dx) + np.mean(dy))

    # Only reject truly solid/blank frames; allow dark midnight storm scenes
    if overall_std <= 3.0 or edge_energy <= 0.7:
        return False, f"Blank frame (std={overall_std:.1f})"

    if (color_cue or "").lower() == "crimson_red_sky":
        upper_rgb = rgb[: int(rgb.shape[0] * 0.65), :, :]
        hsv = cv2.cvtColor(upper_rgb, cv2.COLOR_RGB2HSV)
        h, s, v = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
        red_mask = ((h <= 12) | (h >= 168)) & (s >= 110) & (v >= 110)
        red_ratio = float(np.mean(red_mask))
        if red_ratio < 0.004:
            return False, f"Missing crimson red sky cue (red ratio={red_ratio:.4f})"

    return True, "OK"


def _validate_video_file(video_path: str) -> bool:
    if not os.path.exists(video_path) or os.path.getsize(video_path) < 30000:
        return False
    cmd = ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=nb_frames,duration", "-of", "csv=p=0", video_path]
    res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    return bool(res.stdout.strip())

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
    full_prompt = f"Generate a single full-bleed cinematic frame ({aspect_hint}) with no borders or text: {prompt}"
    for model_name in ("gemini-2.5-flash-image", "gemini-2.0-flash-exp-image-generation"):
        try:
            response = client.models.generate_content(model=model_name, contents=full_prompt, config=types.GenerateContentConfig(response_modalities=["IMAGE"]))
            if response and response.candidates:
                first_cand = next(iter(response.candidates))
                for part in first_cand.content.parts:
                    if getattr(part, "inline_data", None) and part.inline_data.data:
                        img = Image.open(io.BytesIO(part.inline_data.data)).convert("RGBA")
                        return img.resize((width, height), Image.Resampling.LANCZOS)
        except Exception:
            continue
    return None

def _fetch_raw_image(prompt: str, width: int, height: int, seed: int, api_key: str = "", image_api_key: str = ""):
    clean_img_key = (image_api_key or "").strip().strip("'\"")
    img = _generate_via_huggingface(prompt, width, height, clean_img_key)
    if img is not None:
        return img
    img = _generate_via_gemini_native(prompt, width, height, api_key)
    if img is not None:
        return img

    encoded = urllib.parse.quote(prompt[:250])
    req_h = int(height * 1.08)
    headers = {"User-Agent": "Mozilla/5.0"}
    models = ("flux", "zimage", "turbo")

    gen_domain = "gen" + "." + "pollinations" + "." + "ai"
    pub_domain = "image" + "." + "pollinations" + "." + "ai"

    for attempt in range(4):
        model_name = models[attempt % len(models)]
        cur_seed = seed + (attempt * 41)
        if clean_img_key and not clean_img_key.startswith("hf_"):
            headers["Authorization"] = f"Bearer {clean_img_key}"
            url = f"https://{gen_domain}/image/{encoded}?width={width}&height={req_h}&seed={cur_seed}&model={model_name}&nologo=true&key={clean_img_key}"
        else:
            url = f"https://{pub_domain}/prompt/{encoded}?width={width}&height={req_h}&seed={cur_seed}&model={model_name}&nologo=true"

        try:
            resp = requests.get(url, headers=headers, timeout=85)
            if resp.status_code == 200 and "image" in resp.headers.get("content-type", ""):
                raw = Image.open(io.BytesIO(resp.content)).convert("RGBA")
                w_act, h_act = raw.size
                cropped = raw.crop((0, 0, w_act, int(h_act * 0.93)))
                return cropped.resize((width, height), Image.Resampling.LANCZOS)
        except Exception:
            pass
        time.sleep(2 + attempt * 2)
    return None

def generate_cast_sheets(script_data: dict, output_dir: str, api_key: str = "", image_api_key: str = "", colab_gpu_url: str = "") -> dict:
    os.makedirs(output_dir, exist_ok=True)
    characters = script_data.get("characters") or {}
    style_prefix = script_data.get("style_prefix") or script_data.get("global_style_constant", "Cinematic 3D Animation")
    cast_paths = dict()
    base_seed = script_data.get("master_seed") or random.randint(10000, 89999)
    script_data["master_seed"] = base_seed

    for idx, (char_name, char_desc) in enumerate(characters.items()):
        ref_path = os.path.join(output_dir, f"cast_{char_name.lower().replace(' ', '_')}.png")
        if os.path.exists(ref_path):
            cast_paths[char_name] = ref_path
            continue

        if colab_gpu_url and colab_gpu_url.strip():
            try:
                resp = requests.post(
                    colab_gpu_url.strip().rstrip("/") + "/generate_cast_portrait",
                    data={"character_name": char_name, "character_desc": char_desc, "style_prefix": style_prefix, "seed": str(base_seed + idx)},
                    timeout=90,
                )
                if resp.status_code == 200 and resp.json().get("image_b64"):
                    with open(ref_path, "wb") as f:
                        f.write(base64.b64decode(resp.json()["image_b64"]))
                    cast_paths[char_name] = ref_path
                    continue
            except Exception:
                pass

        prompt = f"{style_prefix}. Character portrait of {char_name}, {char_desc}, chest-up medium close-up, sharp facial details, single person"
        img = _fetch_raw_image(prompt, 512, 512, seed=base_seed + idx, api_key=api_key, image_api_key=image_api_key)
        if img is not None:
            img.convert("RGB").save(ref_path, format="PNG")
            cast_paths[char_name] = ref_path

    script_data["cast_images"] = cast_paths
    return script_data

def fetch_critic_approved_frame(script_data: dict, scene: dict, width: int, height: int, seed: int, api_key: str = "", image_api_key: str = "") -> Image.Image:
    color_cue = (scene.get("required_color_cue") or "none").lower()
    last_reason = "Timeout"

    for attempt in range(4):
        compiled_prompt, neg_prompt = compile_scene_prompt(script_data, scene, boost_cue=(attempt >= 1))
        full_query = f"{compiled_prompt}. Avoid: {neg_prompt}"
        cur_seed = seed + (attempt * 41)

        candidate = _fetch_raw_image(full_query, width, height, seed=cur_seed, api_key=api_key, image_api_key=image_api_key)
        if candidate is not None:
            passed, reason = _critic_validate_frame(candidate, color_cue=color_cue)
            if passed or (attempt == 3 and "Low pixel variance" not in reason):
                return candidate
            last_reason = reason
        time.sleep(2 + attempt * 2)

    raise RuntimeError(f"Visual Critic Gate halted Scene {scene['scene_number']} ({last_reason}).")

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

def _apply_facial_acting_pass(base_rgb: np.ndarray, speech_env: np.ndarray, fps: int, total_frames: int) -> list:
    h, w = base_rgb.shape[:2]
    bgr_base = cv2.cvtColor(base_rgb, cv2.COLOR_RGB2BGR)
    mouth_box, left_eye_box, right_eye_box = None, None, None

    try:
        import mediapipe as mp
        mp_face = mp.solutions.face_mesh.FaceMesh(static_image_mode=True, max_num_faces=1, refine_landmarks=True)
        res = mp_face.process(base_rgb)
        if res.multi_face_landmarks:
            lm = next(iter(res.multi_face_landmarks)).landmark
            lip_ids = (61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291, 308, 324, 318, 402, 317, 14, 87, 178, 88, 95, 185, 40, 39, 37, 0, 267, 269, 270, 409)
            lip_pts = np.array([(int(lm[i].x * w), int(lm[i].y * h)) for i in lip_ids])
            mouth_box = (max(0, int(np.min(lip_pts[:, 0]) - 6)), max(0, int(np.min(lip_pts[:, 1]) - 6)), min(w, int(np.max(lip_pts[:, 0]) + 6)), min(h, int(np.max(lip_pts[:, 1]) + 6)))

            l_pts = np.array([(int(lm[i].x * w), int(lm[i].y * h)) for i in (33, 160, 158, 133, 153, 144)])
            left_eye_box = (max(0, int(np.min(l_pts[:, 0]) - 4)), max(0, int(np.min(l_pts[:, 1]) - 4)), min(w, int(np.max(l_pts[:, 0]) + 4)), min(h, int(np.max(l_pts[:, 1]) + 4)))

            r_pts = np.array([(int(lm[i].x * w), int(lm[i].y * h)) for i in (362, 385, 387, 263, 373, 380)])
            right_eye_box = (max(0, int(np.min(r_pts[:, 0]) - 4)), max(0, int(np.min(r_pts[:, 1]) - 4)), min(w, int(np.max(r_pts[:, 0]) + 4)), min(h, int(np.max(r_pts[:, 1]) + 4)))
    except Exception:
        pass

    frames_out = list()
    for f in range(total_frames):
        sec = f / fps
        amp = float(speech_env[f])
        frame = bgr_base.copy()

        if mouth_box is not None and amp > 0.06:
            x1, y1, x2, y2 = mouth_box
            mh, mw = y2 - y1, x2 - x1
            if mh > 6 and mw > 8:
                mid_y = y1 + mh // 2
                open_px = int(amp * max(3, mh * 0.44))
                lower_lip = frame[mid_y:y2, x1:x2].copy()
                shifted = cv2.resize(lower_lip, (mw, max(2, (y2 - mid_y) - open_px // 2)))
                cv2.ellipse(frame, ((x1 + x2) // 2, mid_y + open_px // 3), (int(mw * 0.34), max(2, open_px // 2)), 0, 0, 360, (20, 14, 18), -1)
                end_y = min(h, mid_y + open_px + shifted.shape[0])
                frame[mid_y + open_px : end_y, x1:x2] = shifted[: end_y - (mid_y + open_px)]

        blink_phase = sec % 3.0
        if 2.78 <= blink_phase <= 2.94:
            for ebox in (left_eye_box, right_eye_box):
                if ebox is not None:
                    ex1, ey1, ex2, ey2 = ebox
                    lid_sample = frame[max(0, ey1 - 5):ey1 + 1, ex1:ex2]
                    if lid_sample.size > 0:
                        lid_color = tuple(int(c) for c in np.median(lid_sample, axis=(0, 1)))
                        cv2.ellipse(frame, ((ex1 + ex2) // 2, (ey1 + ey2) // 2), ((ex2 - ex1) // 2, max(2, (ey2 - ey1) // 2)), 0, 0, 360, lid_color, -1)

        angle = math.sin(sec * 1.9) * (0.9 + amp * 1.6)
        tx = math.sin(sec * 1.3) * 5.0
        ty = math.cos(sec * 2.5) * 3.5 - (amp * 4.5)
        zoom = 1.03 + (amp * 0.014)
        M = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), angle, zoom)
        M[0, 2] += tx
        M[1, 2] += ty
        acted_bgr = cv2.warpAffine(frame, M, (w, h), borderMode=cv2.BORDER_REFLECT_101)
        frames_out.append(cv2.cvtColor(acted_bgr, cv2.COLOR_BGR2RGB))

    return frames_out

def _try_colab_gpu_render(script_data: dict, scene: dict, width: int, height: int, clip_path: str, seed: int, colab_gpu_url: str) -> bool:
    if not colab_gpu_url or not colab_gpu_url.strip():
        return False
    endpoint = colab_gpu_url.strip().rstrip("/") + "/generate_cinema_shot"
    compiled_prompt, neg_prompt = compile_scene_prompt(script_data, scene, boost_cue=True)
    shot_mode = "ACTION_I2V" if (scene.get("active_speaker") or "").lower() == "narrator" else "DIALOGUE_TALKING"

    subject = scene.get("on_screen_subject") or scene.get("active_speaker", "")
    cast_images = script_data.get("cast_images") or {}
    ref_path = cast_images.get(subject, "")
    has_ref = "1" if (ref_path and os.path.exists(ref_path)) else "0"

    try:
        with open(scene["audio_path"], "rb") as af:
            files = {"audio": ("voice.mp3", af, "audio/mpeg")}
            ref_file = open(ref_path, "rb") if has_ref == "1" else None
            if ref_file:
                files["ref_image"] = ("ref.png", ref_file, "image/png")
            try:
                data = {"prompt": compiled_prompt, "negative_prompt": neg_prompt, "shot_mode": shot_mode, "has_ref": has_ref, "duration": str(scene.get("duration", 3.5)), "width": str(width), "height": str(height), "seed": str(seed)}
                resp = requests.post(endpoint, data=data, files=files, timeout=300)
                if resp.status_code == 200 and len(resp.content) > 30000:
                    with open(clip_path, "wb") as out:
                        out.write(resp.content)
                    return _validate_video_file(clip_path)
            finally:
                if ref_file:
                    ref_file.close()
    except Exception:
        pass
    return False

def render_single_scene_clip(script_data: dict, scene: dict, output_dir: str, base_seed: int, api_key: str = "", image_api_key: str = "", colab_gpu_url: str = "") -> str:
    os.makedirs(output_dir, exist_ok=True)
    width, height = get_resolution(script_data.get("aspect_ratio", "16:9"))
    fps = 24
    duration = float(scene.get("duration", 3.2))
    total_frames = max(int(duration * fps), 24)
    scene_num = scene["scene_number"]
    scene_seed = base_seed + (scene_num * 1009)
    clip_path = os.path.join(output_dir, f"scene_{scene_num:02d}_clip.mp4")

    if _try_colab_gpu_render(script_data, scene, width, height, clip_path, scene_seed, colab_gpu_url):
        scene["video_clip_path"] = clip_path
        scene["render_mode"] = "Colab GPU Diffusion + IP-Adapter"
        return clip_path

    shot_cat = (scene.get("shot_mode") or scene.get("shot_category") or "DIALOGUE_ACTING").upper()
    if (scene.get("active_speaker") or "").lower() == "narrator":
        shot_cat = "EVENT_ENVIRONMENT"

    speech_env = _extract_audio_envelope(scene["audio_path"], fps, total_frames)

    if shot_cat == "DIALOGUE_ACTING":
        portrait_img = fetch_critic_approved_frame(script_data, scene, width, height, seed=scene_seed, api_key=api_key, image_api_key=image_api_key)
        rgb_frames = _apply_facial_acting_pass(np.asarray(portrait_img.convert("RGB"), dtype=np.uint8), speech_env, fps, total_frames)
    else:
        canvas_w, canvas_h = int(width * 1.16), int(height * 1.12)
        base_img = fetch_critic_approved_frame(script_data, scene, canvas_w, canvas_h, seed=scene_seed, api_key=api_key, image_api_key=image_api_key)
        y_norm = np.linspace(0.0, 1.0, height, dtype=np.float32)[:, None]
        x_norm = np.linspace(-1.0, 1.0, width, dtype=np.float32)[None, :]
        depth_weight = np.clip((y_norm * 0.75) + (1.0 - np.abs(x_norm)) * 0.35, 0.15, 1.0)
        base_arr = np.asarray(base_img.convert("RGB"), dtype=np.uint8)
        max_shift_x, max_shift_y = canvas_w - width, canvas_h - height
        direction = 1 if scene_num % 2 == 1 else -1
        grid_y, grid_x = np.mgrid[0:height, 0:width]

        rgb_frames = list()
        for f_idx in range(total_frames):
            t = f_idx / max(1, total_frames - 1)
            sec = f_idx / fps
            voice_amp = float(speech_env[f_idx])
            prog = t if direction == 1 else (1.0 - t)
            shift_x = (prog * max_shift_x * 0.52) + (depth_weight * prog * max_shift_x * 0.44)
            shift_y = (max_shift_y * 0.5) + np.sin(sec * 1.6) * (max_shift_y * 0.22) - (depth_weight * voice_amp * 5.0)
            sx = np.clip((grid_x + shift_x).astype(np.int32), 0, canvas_w - 1)
            sy = np.clip((grid_y + shift_y).astype(np.int32), 0, canvas_h - 1)
            rgb_frames.append(base_arr[sy, sx])
    ffmpeg_cmd = ["ffmpeg", "-y", "-f", "rawvideo", "-vcodec", "rawvideo", "-s", f"{width}x{height}", "-pix_fmt", "rgb24", "-r", str(fps), "-i", "-", "-i", scene["audio_path"], "-c:v", "libx264", "-preset", "fast", "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "192k", "-shortest", clip_path]
    proc = subprocess.Popen(ffmpeg_cmd, stdin=subprocess.PIPE, stderr=subprocess.DEVNULL)
    for rgb in rgb_frames:
        proc.stdin.write(rgb.tobytes())
    proc.stdin.close()
    proc.wait()

    if not _validate_video_file(clip_path):
        raise RuntimeError(f"Asset validation failed for Scene {scene_num}.")

    scene["video_clip_path"] = clip_path
    scene["render_mode"] = "Facial Acting + Lip-Sync" if shot_cat == "DIALOGUE_ACTING" else "3D Depth-Parallax Event"
    return clip_path

def generate_scene_videos(script_data: dict, output_dir: str, colab_gpu_url: str = "", api_key: str = "", image_api_key: str = "", progress_callback=None) -> dict:
    os.makedirs(output_dir, exist_ok=True)
    scenes = list(script_data.get("scenes") or ())
    base_seed = script_data.get("master_seed") or random.randint(10000, 89999)
    script_data["master_seed"] = base_seed

    for idx, scene in enumerate(scenes):
        scene_num = scene["scene_number"]
        if progress_callback:
            progress_callback(idx, len(scenes), f"Rendering & critic-checking Scene {scene_num}/{len(scenes)}...")
        render_single_scene_clip(script_data, scene, output_dir, base_seed, api_key=api_key, image_api_key=image_api_key, colab_gpu_url=colab_gpu_url)

    return script_data
