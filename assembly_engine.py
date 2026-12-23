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

def _clean_cinema_caption(dialogue: str, max_chars_per_line: int = 34) -> str:
    # Strip raw [Speaker] brackets or leading Name: prefixes
    cleaned = re.sub(r"^\[[^\]]+\]\s*", "", dialogue.strip())
    cleaned = re.sub(r"^[A-Za-z0-9_ ]{2,18}:\s*", "", cleaned)
    wrapped = textwrap.fill(cleaned, width=max_chars_per_line)
    lines = wrapped.splitlines()
    if len(lines) > 2:
        lines = [lines[0], " ".join(lines[1:])]
    return "\n".join(lines)

def _create_scene_srt(scene: dict, srt_path: str, is_vertical: bool = False) -> bool:
    dialogue = scene.get("dialogue", "").strip()
    duration = float(scene.get("duration", 3.0))

    if not dialogue:
        with open(srt_path, "w", encoding="utf-8") as f:
            f.write("")
        return False

    wrap_width = 28 if is_vertical else 42
    caption = _clean_cinema_caption(dialogue, max_chars_per_line=wrap_width)
    start_ts = _format_srt_timestamp(0.08)
    end_ts = _format_srt_timestamp(max(0.4, duration - 0.08))

    with open(srt_path, "w", encoding="utf-8") as f:
        f.write(f"1\n{start_ts} --> {end_ts}\n{caption}\n\n")
    return True

def _build_sfx_filter(sfx_mood: str, duration: float) -> str:
    """Synthesizes rich environmental SFX beds in FFmpeg without external audio files."""
    mood = (sfx_mood or "calm_breeze").lower()
    if mood == "storm_ocean":
        # Low rolling surf + rhythmic wave swells + high wind hiss
        return (
            f"anoisesrc=color=brown:amplitude=0.18:r=44100:d={duration},"
            "lowpass=f=420,tremolo=f=0.22:d=0.65[sfx]"
        )
    elif mood == "wind_howl":
        return (
            f"anoisesrc=color=pink:amplitude=0.14:r=44100:d={duration},"
            "bandpass=f=520:w=280,tremolo=f=0.35:d=0.55[sfx]"
        )
    elif mood == "fire_crackle":
        return (
            f"anoisesrc=color=white:amplitude=0.06:r=44100:d={duration},"
            "highpass=f=1400,tremolo=f=7.5:d=0.85[sfx]"
        )
    elif mood == "city_traffic":
        return (
            f"anoisesrc=color=brown:amplitude=0.15:r=44100:d={duration},"
            "lowpass=f=260[sfx]"
        )
    elif mood == "suspense_drone":
        return (
            f"sine=frequency=55:sample_rate=44100:duration={duration},"
            "volume=0.09,lowpass=f=180[sfx]"
        )
    else:
        return (
            f"anoisesrc=color=pink:amplitude=0.06:r=44100:d={duration},"
            "lowpass=f=350,tremolo=f=0.18:d=0.4[sfx]"
        )

def assemble_final_movie(
    script_data: dict,
    output_dir: str,
    burn_subtitles: bool = True,
    add_ambience: bool = True,
) -> str:
    os.makedirs(output_dir, exist_ok=True)
    scenes = script_data.get("scenes", [])
    if not scenes:
        raise ValueError("No scenes found in script_data to assemble.")

    is_vertical = script_data.get("aspect_ratio", "16:9") == "9:16"
    processed_clips = []

    for scene in scenes:
        scene_num = scene["scene_number"]
        raw_clip = scene["video_clip_path"]
        duration = float(scene.get("duration", 3.0))
        sfx_mood = scene.get("sfx_mood", "calm_breeze")
        norm_clip = os.path.join(output_dir, f"norm_{scene_num:02d}.mp4")

        vf_filters = ["fps=24", "format=yuv420p"]

        if burn_subtitles:
            srt_path = os.path.join(output_dir, f"sub_{scene_num:02d}.srt")
            has_subs = _create_scene_srt(scene, srt_path, is_vertical=is_vertical)
            if has_subs:
                escaped_srt = srt_path.replace("\\", "/").replace(":", "\\:")
                font_size = 11 if is_vertical else 14
                margin_v = 36 if is_vertical else 24
                style_str = (
                    f"FontName=DejaVu Sans,FontSize={font_size},Bold=1,"
                    "PrimaryColour=&H00FFFFFF,OutlineColour=&H00000000,"
                    "BorderStyle=1,Outline=1.6,Shadow=1.0,"
                    f"Alignment=2,MarginV={margin_v}"
                )
                vf_filters.append(f"subtitles='{escaped_srt}':force_style='{style_str}'")

        vf_chain = ",".join(vf_filters)

        if add_ambience:
            sfx_gen = _build_sfx_filter(sfx_mood, duration)
            # Sidechain ducking: SFX lowers automatically when voice speaks, swells in pauses
            filter_complex = (
                f"{sfx_gen};"
                "[0:a]aresample=44100,asplit=2[voice][sc];"
                "[sfx][sc]sidechaincompress=threshold=0.03:ratio=6:attack=40:release=350[ducked_sfx];"
                "[voice][ducked_sfx]amix=inputs=2:duration=first:dropout_transition=0[aout]"
            )
            cmd = [
                "ffmpeg", "-y",
                "-i", raw_clip,
                "-filter_complex", filter_complex,
                "-vf", vf_chain,
                "-map", "0:v",
                "-map", "[aout]",
                "-c:v", "libx264", "-preset", "fast",
                "-c:a", "aac", "-ar", "44100", "-ac", "2", "-b:a", "192k",
                norm_clip,
            ]
        else:
            cmd = [
                "ffmpeg", "-y",
                "-i", raw_clip,
                "-vf", vf_chain,
                "-c:v", "libx264", "-preset", "fast",
                "-c:a", "aac", "-ar", "44100", "-ac", "2", "-b:a", "192k",
                norm_clip,
            ]

        subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)
        processed_clips.append(norm_clip)

    concat_list_path = os.path.join(output_dir, "concat_list.txt")
    with open(concat_list_path, "w", encoding="utf-8") as f:
        for clip in processed_clips:
            abs_clip = os.path.abspath(clip).replace("\\", "/")
            f.write(f"file '{abs_clip}'\n")

    final_video_path = os.path.join(output_dir, "final_production.mp4")
    concat_cmd = [
        "ffmpeg", "-y",
        "-f", "concat",
        "-safe", "0",
        "-i", concat_list_path,
        "-c", "copy",
        final_video_path,
    ]
    subprocess.run(concat_cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)

    return final_video_path
