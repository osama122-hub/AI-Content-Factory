import os
import re
import subprocess
import wave
import zipfile
import numpy as np

MOOD_CHORDS = {
    "emotional": (220.00, 261.63, 329.63, 392.00),
    "tense": (146.83, 174.61, 207.65, 293.66),
    "playful": (261.63, 329.63, 392.00, 493.88),
    "uplifting": (196.00, 246.94, 293.66, 392.00),
    "corporate": (174.61, 220.00, 261.63, 329.63),
    "calm": (164.81, 246.94, 293.66, 369.99),
}

def _prepare_scene_music(mood: str, duration: float, out_wav: str):
    clean_mood = (mood or "calm").lower().strip()
    custom_dir = os.path.join("assets", "music")
    for ext in ("mp3", "wav", "ogg"):
        custom_track = os.path.join(custom_dir, f"{clean_mood}.{ext}")
        if os.path.exists(custom_track):
            subprocess.run(
                (
                    "ffmpeg", "-y", "-stream_loop", "-1", "-i", custom_track,
                    "-t", f"{duration:.3f}", "-ar", "44100", "-ac", "2", out_wav,
                ),
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            if os.path.exists(out_wav) and os.path.getsize(out_wav) > 1000:
                return

    sr = 22050
    t = np.linspace(0, duration, int(sr * duration), endpoint=False, dtype=np.float32)
    freqs = MOOD_CHORDS.get(clean_mood, MOOD_CHORDS["calm"])

    pad = np.zeros_like(t)
    for idx, f in enumerate(freqs):
        lfo = 0.72 + 0.28 * np.sin(2 * np.pi * (0.22 + idx * 0.06) * t)
        pad += np.sin(2 * np.pi * f * t) * lfo * (0.24 / len(freqs))
        pad += np.sin(2 * np.pi * (f * 0.5) * t) * (0.16 / len(freqs))

    if clean_mood in ("playful", "corporate", "uplifting"):
        pulse = 0.85 + 0.15 * np.sin(2 * np.pi * 2.0 * t)
        pad *= pulse

    fade_samples = min(int(sr * 0.35), len(pad) // 4)
    if fade_samples > 0:
        env = np.ones_like(pad)
        env[:fade_samples] = np.linspace(0.0, 1.0, fade_samples)
        env[-fade_samples:] = np.linspace(1.0, 0.0, fade_samples)
        pad *= env

    pcm = np.clip(pad * 32767.0, -32767, 32767).astype(np.int16)
    with wave.open(out_wav, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())

def verify_master_production(video_path: str) -> dict:
    """Quality Gate 4: Confirms final MP4 has both video and non-silent stereo audio streams."""
    if not os.path.exists(video_path) or os.path.getsize(video_path) < 10000:
        return {"passed": False, "has_video": False, "has_audio": False, "mean_db": -91.0, "duration": 0.0}

    probe = subprocess.run(
        ("ffprobe", "-v", "error", "-show_entries", "stream=codec_type:format=duration", "-of", "json", video_path),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    has_video = '"codec_type": "video"' in probe.stdout
    has_audio = '"codec_type": "audio"' in probe.stdout
    dur_match = re.search(r'"duration":\s*"([\d.]+)"', probe.stdout)
    duration = round(float(dur_match.group(1)), 2) if dur_match else 0.0

    vol = subprocess.run(
        ("ffmpeg", "-i", video_path, "-af", "volumedetect", "-f", "null", "-"),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    db_match = re.search(r"mean_volume:\s*([-\d.]+)\s*dB", vol.stderr)
    mean_db = float(db_match.group(1)) if db_match else -91.0

    return {
        "passed": has_video and has_audio and (mean_db > -55.0) and (duration > 1.0),
        "has_video": has_video,
        "has_audio": has_audio,
        "mean_db": mean_db,
        "duration": duration,
    }

def package_linkedin_carousel(script_data: dict, output_dir: str) -> str:
    zip_path = os.path.join(output_dir, "linkedin_visual_carousel.zip")
    slides = [p for p in (script_data.get("slide_paths") or ()) if os.path.exists(p)]
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
        for idx, img_path in enumerate(slides, start=1):
            zf.write(img_path, arcname=f"slide_{idx:02d}.png")
    script_data["master_qa"] = {
        "passed": len(slides) > 0,
        "has_video": False,
        "has_audio": False,
        "mean_db": 0.0,
        "duration": 0.0,
        "slides_packaged": len(slides),
    }
    return zip_path

def assemble_final_movie(
    script_data: dict,
    output_dir: str,
    add_music: bool = True,
    progress_callback=None,
) -> str:
    os.makedirs(output_dir, exist_ok=True)
    if script_data.get("is_static"):
        return package_linkedin_carousel(script_data, output_dir)

    scenes = [s for s in (script_data.get("scenes") or ()) if isinstance(s, dict)]
    if not scenes:
        raise ValueError("No scenes found to assemble.")

    concat_entries = list()

    for idx, scene in enumerate(scenes):
        scene_num = scene["scene_number"]
        raw_clip = scene["video_clip_path"]
        duration = float(scene.get("duration", 3.2))
        post_pause = float(scene.get("post_pause", 0.30))
        is_last = idx == (len(scenes) - 1)
        norm_clip = os.path.join(output_dir, f"norm_{scene_num:04d}.mp4")

        if progress_callback and idx % 2 == 0:
            progress_callback(idx, len(scenes), f"Mastering voice + sidechain score ({scene_num}/{len(scenes)})...")

        extra_hold = (post_pause + 0.8) if is_last else post_pause
        total_dur = duration + extra_hold

        vf_filters = ["fps=24", "eq=contrast=1.04:saturation=1.06", "format=yuv420p", f"tpad=stop_mode=clone:stop_duration={extra_hold}"]
        if is_last:
            vf_filters.append(f"fade=t=out:st={max(0.4, total_dur - 0.8):.2f}:d=0.8")
        vf_chain = ",".join(vf_filters)
        af_fade = f",afade=t=out:st={max(0.4, total_dur - 0.8):.2f}:d=0.8" if is_last else ""

        if add_music:
            bgm_wav = os.path.join(output_dir, f"bgm_{scene_num:04d}.wav")
            _prepare_scene_music(scene.get("sfx_mood", "calm"), total_dur, bgm_wav)
            # Clear voice priority + sidechain ducking on background score
            fc = (
                f"[0:a]aresample=44100,aformat=channel_layouts=stereo,apad=pad_dur={extra_hold},volume=1.35,asplit=2[vox_mix][vox_sc];"
                f"[1:a]aresample=44100,aformat=channel_layouts=stereo,volume=0.22[bgm_raw];"
                f"[bgm_raw][vox_sc]sidechaincompress=threshold=0.02:ratio=6:attack=35:release=320[bgm_ducked];"
                f"[vox_mix][bgm_ducked]amix=inputs=2:duration=first:weights=1 0.35:normalize=0{af_fade}[aout]"
            )
            cmd = (
                "ffmpeg", "-y", "-threads", "2",
                "-i", raw_clip, "-i", bgm_wav,
                "-filter_complex", fc,
                "-vf", vf_chain,
                "-map", "0:v", "-map", "[aout]",
                "-t", str(total_dur),
                "-c:v", "libx264", "-preset", "ultrafast", "-crf", "23",
                "-c:a", "aac", "-ar", "44100", "-ac", "2", "-b:a", "192k",
                norm_clip,
            )
        else:
            cmd = (
                "ffmpeg", "-y", "-threads", "2",
                "-i", raw_clip,
                "-vf", vf_chain,
                "-af", f"aresample=44100,aformat=channel_layouts=stereo,apad=pad_dur={extra_hold},volume=1.35{af_fade}",
                "-t", str(total_dur),
                "-c:v", "libx264", "-preset", "ultrafast", "-crf", "23",
                "-c:a", "aac", "-ar", "44100", "-ac", "2", "-b:a", "192k",
                norm_clip,
            )

        subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)
        concat_entries.append(os.path.abspath(norm_clip).replace("\\", "/"))

    list_path = os.path.join(output_dir, "concat_master.txt")
    with open(list_path, "w", encoding="utf-8") as f:
        for p in concat_entries:
            f.write(f"file '{p}'\n")

    final_video_path = os.path.join(output_dir, "final_production.mp4")
    subprocess.run(
        ("ffmpeg", "-y", "-f", "concat", "-safe", "0", "-i", list_path, "-c", "copy", final_video_path),
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        check=True,
    )

    script_data["master_qa"] = verify_master_production(final_video_path)
    return final_video_path
