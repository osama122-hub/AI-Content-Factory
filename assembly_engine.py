import os
import subprocess
import wave
import zipfile
import numpy as np

MOOD_CHORDS = {
    "emotional": [220.00, 261.63, 329.63, 392.00],  # Am7 warm cinematic
    "tense": [146.83, 174.61, 207.65, 293.66],      # Dm diminished tension
    "playful": [261.63, 329.63, 392.00, 493.88],    # Cmaj7 bright
    "uplifting": [196.00, 246.94, 293.66, 392.00],  # G major inspiring
    "corporate": [174.61, 220.00, 261.63, 329.63],  # Fmaj7 clean modern
    "calm": [164.81, 246.94, 293.66, 369.99],       # Em9 ambient pad
}


def _prepare_scene_music(mood: str, duration: float, out_wav: str):
    """Uses local royalty-free loop in assets/music/<mood>.mp3 if present, otherwise synthesizes a warm harmonic score."""
    clean_mood = (mood or "calm").lower().strip()
    custom_dir = os.path.join("assets", "music")
    for ext in ("mp3", "wav", "ogg"):
        custom_track = os.path.join(custom_dir, f"{clean_mood}.{ext}")
        if os.path.exists(custom_track):
            subprocess.run(
                [
                    "ffmpeg", "-y", "-stream_loop", "-1", "-i", custom_track,
                    "-t", f"{duration:.3f}", "-ar", "44100", "-ac", "2", out_wav,
                ],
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
        pad += np.sin(2 * np.pi * f * t) * lfo * (0.26 / len(freqs))
        pad += np.sin(2 * np.pi * (f * 0.5) * t) * (0.18 / len(freqs))

    # Subtle rhythmic pulse for playful/corporate/uplifting moods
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


def package_linkedin_carousel(script_data: dict, output_dir: str) -> str:
    zip_path = os.path.join(output_dir, "linkedin_visual_carousel.zip")
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
        for idx, img_path in enumerate(script_data.get("slide_paths") or [], start=1):
            if os.path.exists(img_path):
                zf.write(img_path, arcname=f"slide_{idx:02d}.png")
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

    scenes = list(script_data.get("scenes") or [])
    if not scenes:
        raise ValueError("No scenes found to assemble.")

    concat_entries = []

    for idx, scene in enumerate(scenes):
        scene_num = scene["scene_number"]
        raw_clip = scene["video_clip_path"]
        duration = float(scene.get("duration", 3.2))
        post_pause = float(scene.get("post_pause", 0.35))
        is_last = idx == (len(scenes) - 1)
        norm_clip = os.path.join(output_dir, f"norm_{scene_num:04d}.mp4")

        if progress_callback and idx % 2 == 0:
            progress_callback(idx, len(scenes), f"Mastering sidechain audio & stitching scene {scene_num}/{len(scenes)}...")

        extra_hold = (post_pause + 0.9) if is_last else post_pause
        total_dur = duration + extra_hold

        vf_filters = ["fps=24", "eq=contrast=1.04:saturation=1.05", "format=yuv420p", f"tpad=stop_mode=clone:stop_duration={extra_hold}"]
        if is_last:
            vf_filters.append(f"fade=t=out:st={max(0.4, total_dur - 0.8):.2f}:d=0.8")
        vf_chain = ",".join(vf_filters)

        af_fade = f",afade=t=out:st={max(0.4, total_dur - 0.8):.2f}:d=0.8" if is_last else ""

        if add_music:
            bgm_wav = os.path.join(output_dir, f"bgm_{scene_num:04d}.wav")
            _prepare_scene_music(scene.get("sfx_mood", "calm"), total_dur, bgm_wav)
            # True sidechain ducking: music automatically dips when voice speaks and swells during pauses
            fc = (
                f"[0:a]aresample=44100,aformat=channel_layouts=stereo,apad=pad_dur={extra_hold},volume=1.18,asplit=2[vox_mix][vox_sc];"
                f"[1:a]aresample=44100,aformat=channel_layouts=stereo,volume=0.34[bgm_raw];"
                f"[bgm_raw][vox_sc]sidechaincompress=threshold=0.02:ratio=6:attack=40:release=350[bgm_ducked];"
                f"[vox_mix][bgm_ducked]amix=inputs=2:duration=first:dropout_transition=0{af_fade}[aout]"
            )
            cmd = [
                "ffmpeg", "-y", "-threads", "2",
                "-i", raw_clip, "-i", bgm_wav,
                "-filter_complex", fc,
                "-vf", vf_chain,
                "-map", "0:v", "-map", "[aout]",
                "-t", str(total_dur),
                "-c:v", "libx264", "-preset", "ultrafast", "-crf", "23",
                "-c:a", "aac", "-ar", "44100", "-ac", "2", "-b:a", "160k",
                norm_clip,
            ]
        else:
            cmd = [
                "ffmpeg", "-y", "-threads", "2",
                "-i", raw_clip,
                "-vf", vf_chain,
                "-af", f"aresample=44100,apad=pad_dur={extra_hold}{af_fade}",
                "-t", str(total_dur),
                "-c:v", "libx264", "-preset", "ultrafast", "-crf", "23",
                "-c:a", "aac", "-ar", "44100", "-ac", "2", "-b:a", "160k",
                norm_clip,
            ]

        subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)
        concat_entries.append(os.path.abspath(norm_clip).replace("\\", "/"))

    list_path = os.path.join(output_dir, "concat_master.txt")
    with open(list_path, "w", encoding="utf-8") as f:
        for p in concat_entries:
            f.write(f"file '{p}'\n")

    final_video_path = os.path.join(output_dir, "final_production.mp4")
    subprocess.run(
        ["ffmpeg", "-y", "-f", "concat", "-safe", "0", "-i", list_path, "-c", "copy", final_video_path],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        check=True,
    )
    return final_video_path
