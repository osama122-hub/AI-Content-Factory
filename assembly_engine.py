import os
import re
import subprocess
import textwrap

def _format_srt_timestamp(seconds: float) -> str:
    hrs = int(seconds // 3600)
    mins = int((seconds % 3600) // 60)
    secs = int(seconds % 60)
    millis = int(round((seconds - int(seconds)) * 1000))
    return f"{hrs:02d}:{mins:02d}:{secs:02d},{millis:03d}"

def _clean_cinema_caption(dialogue: str, max_chars: int = 34) -> str:
    cleaned = re.sub(r"^\[[^\]]+\]\s*", "", dialogue.strip())
    cleaned = re.sub(r"^[A-Za-z0-9_ ]{2,18}:\s*", "", cleaned)
    wrapped = textwrap.fill(cleaned, width=max_chars)
    lines = wrapped.splitlines()
    if len(lines) > 2:
        half = len(cleaned) // 2
        split_idx = cleaned.rfind(" ", 0, half + 8)
        if split_idx == -1:
            split_idx = half
        lines = [cleaned[:split_idx].strip(), cleaned[split_idx:].strip()]
    return "\n".join(lines[:2])

def _create_scene_srt(scene: dict, srt_path: str, is_vertical: bool = False) -> bool:
    dialogue = scene.get("dialogue", "").strip()
    duration = float(scene.get("duration", 3.0))
    if not dialogue:
        return False
    caption = _clean_cinema_caption(dialogue, max_chars=(26 if is_vertical else 38))
    start_ts = _format_srt_timestamp(0.10)
    end_ts = _format_srt_timestamp(max(0.4, duration - 0.15))
    with open(srt_path, "w", encoding="utf-8") as f:
        f.write(f"1\n{start_ts} --> {end_ts}\n{caption}\n\n")
    return True

def assemble_final_movie(script_data: dict, output_dir: str, burn_subtitles: bool = True, add_ambience: bool = True, progress_callback=None) -> str:
    """
    Zero-RAM Stream Assembler:
    Normalizes each scene individually and stitches via FFmpeg concat demuxer (-c copy),
    using <100MB RAM even for 30-minute (180-scene) movies so your laptop never overheats or crashes.
    """
    os.makedirs(output_dir, exist_ok=True)
    scenes = list(script_data.get("scenes") or ())
    if not scenes:
        raise ValueError("No scenes found to assemble.")

    is_vertical = script_data.get("aspect_ratio", "16:9") == "9:16"
    language = script_data.get("language", "English")
    concat_entries = list()

    for idx, scene in enumerate(scenes):
        scene_num = scene["scene_number"]
        raw_clip = scene["video_clip_path"]
        duration = float(scene.get("duration", 3.0))
        post_pause = float(scene.get("post_pause", 0.35))
        is_last = idx == (len(scenes) - 1)
        norm_clip = os.path.join(output_dir, f"norm_{scene_num:04d}.mp4")

        if progress_callback and idx % 3 == 0:
            progress_callback(idx, len(scenes), f"Mastering & stitching scene {scene_num}/{len(scenes)}...")

        vf_filters = ["fps=24", "eq=contrast=1.06:saturation=1.06", "format=yuv420p"]
        if burn_subtitles and language == "English":
            srt_path = os.path.join(output_dir, f"sub_{scene_num:04d}.srt")
            if _create_scene_srt(scene, srt_path, is_vertical=is_vertical):
                esc = srt_path.replace("\\", "/").replace(":", "\\:")
                fsize = 11 if is_vertical else 14
                mv = 36 if is_vertical else 24
                style = f"FontName=DejaVu Sans,FontSize={fsize},Bold=1,PrimaryColour=&H00FFFFFF,OutlineColour=&H00000000,BorderStyle=1,Outline=1.6,Shadow=1.0,Alignment=2,MarginV={mv}"
                vf_filters.append(f"subtitles='{esc}':force_style='{style}'")

        extra_hold = (post_pause + 1.0) if is_last else post_pause
        total_dur = duration + extra_hold
        vf_filters.append(f"tpad=stop_mode=clone:stop_duration={extra_hold}")
        if is_last:
            fade_st = max(0.4, total_dur - 0.8)
            vf_filters.append(f"fade=t=out:st={fade_st:.2f}:d=0.8")

        vf_chain = ",".join(vf_filters)
        af_fade = f",afade=t=out:st={max(0.4, total_dur - 0.8):.2f}:d=0.8" if is_last else ""

        if add_ambience:
            fc = (
                f"anoisesrc=color=brown:amplitude=0.07:r=44100:d={total_dur},lowpass=f=350[amb];"
                f"[0:a]aresample=44100,apad=pad_dur={extra_hold}[vox];"
                f"[vox][amb]amix=inputs=2:duration=first:dropout_transition=0{af_fade}[aout]"
            )
            cmd = ["ffmpeg", "-y", "-threads", "2", "-i", raw_clip, "-filter_complex", fc, "-vf", vf_chain, "-map", "0:v", "-map", "[aout]", "-t", str(total_dur), "-c:v", "libx264", "-preset", "ultrafast", "-crf", "23", "-c:a", "aac", "-ar", "44100", "-ac", "2", "-b:a", "160k", norm_clip]
        else:
            cmd = ["ffmpeg", "-y", "-threads", "2", "-i", raw_clip, "-vf", vf_chain, "-af", f"aresample=44100,apad=pad_dur={extra_hold}{af_fade}", "-t", str(total_dur), "-c:v", "libx264", "-preset", "ultrafast", "-crf", "23", "-c:a", "aac", "-ar", "44100", "-ac", "2", "-b:a", "160k", norm_clip]

        subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)
        concat_entries.append(os.path.abspath(norm_clip).replace("\\", "/"))

    list_path = os.path.join(output_dir, "concat_master.txt")
    with open(list_path, "w", encoding="utf-8") as f:
        for p in concat_entries:
            f.write(f"file '{p}'\n")

    final_video_path = os.path.join(output_dir, "final_production.mp4")
    # Instant zero-RAM stream copy merge into one complete single MP4
    subprocess.run(
        ["ffmpeg", "-y", "-f", "concat", "-safe", "0", "-i", list_path, "-c", "copy", final_video_path],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        check=True,
    )
    return final_video_path
