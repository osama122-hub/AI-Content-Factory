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
    cleaned = re.sub(r"^\[[^\]]+\]\s*", "", dialogue.strip())
    cleaned = re.sub(r"^[A-Za-z0-9_ ]{2,18}:\s*", "", cleaned)
    wrapped = textwrap.fill(cleaned, width=max_chars_per_line)
    lines = wrapped.splitlines()
    if len(lines) > 2:
        first_line = next(iter(lines))
        rest = " ".join(lines[1:])
        lines = [first_line, rest]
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
    start_ts = _format_srt_timestamp(0.12)
    end_ts = _format_srt_timestamp(max(0.4, duration - 0.25))

    with open(srt_path, "w", encoding="utf-8") as f:
        f.write(f"1\n{start_ts} --> {end_ts}\n{caption}\n\n")
    return True

def _get_color_grade_filter(color_grade: str) -> str:
    grade = (color_grade or "teal_amber_cinema").lower()
    if grade == "cold_midnight_storm":
        return "eq=contrast=1.08:brightness=-0.03:saturation=0.92,colorbalance=bs=0.08:bm=0.05:rs=-0.04"
    elif grade == "warm_golden_drama":
        return "eq=contrast=1.06:saturation=1.08,colorbalance=rs=0.07:gs=0.02:bs=-0.05"
    elif grade == "vibrant_pixar":
        return "eq=contrast=1.07:saturation=1.16:brightness=0.02"
    return "eq=contrast=1.06:saturation=1.05,colorbalance=bs=0.04:rs=0.03"

def _build_sfx_and_beat_filter(sfx_mood: str, beat_sfx: str, duration: float) -> str:
    mood = (sfx_mood or "calm_breeze").lower()
    beat = (beat_sfx or "none").lower()

    if mood == "storm_ocean":
        base_sfx = f"anoisesrc=color=brown:amplitude=0.18:r=44100:d={duration},lowpass=f=420,tremolo=f=0.22:d=0.65[base_sfx]"
    elif mood == "wind_howl":
        base_sfx = f"anoisesrc=color=pink:amplitude=0.14:r=44100:d={duration},bandpass=f=520:w=280,tremolo=f=0.35:d=0.55[base_sfx]"
    elif mood == "fire_crackle":
        base_sfx = f"anoisesrc=color=white:amplitude=0.06:r=44100:d={duration},highpass=f=1400,tremolo=f=7.5:d=0.85[base_sfx]"
    elif mood == "footsteps_stairs":
        base_sfx = f"anoisesrc=color=brown:amplitude=0.16:r=44100:d={duration},bandpass=f=220:w=140,tremolo=f=2.1:d=0.85[base_sfx]"
    elif mood == "suspense_drone":
        base_sfx = f"sine=frequency=55:sample_rate=44100:duration={duration},volume=0.09,lowpass=f=180[base_sfx]"
    else:
        base_sfx = f"anoisesrc=color=pink:amplitude=0.06:r=44100:d={duration},lowpass=f=350,tremolo=f=0.18:d=0.4[base_sfx]"

    if beat == "thunderclap":
        one_shot = f"anoisesrc=color=brown:amplitude=0.45:r=44100:d={duration},lowpass=f=240,afade=t=out:st=0.15:d=1.6[beat]"
    elif beat == "ship_horn":
        one_shot = f"sine=frequency=110:sample_rate=44100:duration={duration},volume=0.22,lowpass=f=320,afade=t=in:st=0.2:d=0.3,afade=t=out:st=1.2:d=1.2[beat]"
    elif beat == "door_creak":
        one_shot = f"sine=frequency=290:sample_rate=44100:duration={duration},volume=0.14,bandpass=f=340:w=120,afade=t=out:st=0.1:d=0.8[beat]"
    elif beat == "flare_whoosh":
        one_shot = f"anoisesrc=color=white:amplitude=0.25:r=44100:d={duration},bandpass=f=900:w=500,afade=t=out:st=0.05:d=0.9[beat]"
    else:
        return base_sfx.replace("[base_sfx]", "[sfx]")

    return f"{base_sfx};{one_shot};[base_sfx][beat]amix=inputs=2:duration=first:dropout_transition=0[sfx]"

def assemble_final_movie(
    script_data: dict,
    output_dir: str,
    burn_subtitles: bool = True,
    add_ambience: bool = True,
) -> str:
    os.makedirs(output_dir, exist_ok=True)
    scenes = list(script_data.get("scenes") or ())
    if not scenes:
        raise ValueError("No scenes found in script_data to assemble.")

    is_vertical = script_data.get("aspect_ratio", "16:9") == "9:16"
    color_grade = script_data.get("color_grade", "teal_amber_cinema")
    grade_filter = _get_color_grade_filter(color_grade)
    processed_clips = list()
    clip_durations = list()

    for idx, scene in enumerate(scenes):
        scene_num = scene["scene_number"]
        raw_clip = scene["video_clip_path"]
        duration = float(scene.get("duration", 3.0))
        post_pause = float(scene.get("post_pause", 0.45))
        sfx_mood = scene.get("sfx_mood", "calm_breeze")
        beat_sfx = scene.get("beat_sfx", "none")
        is_last_scene = idx == (len(scenes) - 1)
        norm_clip = os.path.join(output_dir, f"norm_{scene_num:02d}.mp4")

        vf_filters = ["fps=24", grade_filter, "format=yuv420p"]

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

        # Add extra buffer so cross-dissolves and ending fade never clip spoken dialogue
        extra_hold = (post_pause + 1.2) if is_last_scene else (post_pause + 0.45)
        total_out_dur = duration + extra_hold
        vf_filters.append(f"tpad=stop_mode=clone:stop_duration={extra_hold}")
        if is_last_scene:
            fade_start = max(0.5, total_out_dur - 0.9)
            vf_filters.append(f"fade=t=out:st={fade_start}:d=0.9")

        vf_chain = ",".join(vf_filters)

        if add_ambience:
            sfx_gen = _build_sfx_and_beat_filter(sfx_mood, beat_sfx, total_out_dur)
            af_tail = f",afade=t=out:st={max(0.5, total_out_dur - 0.9)}:d=0.9" if is_last_scene else ""
            filter_complex = (
                f"{sfx_gen};"
                f"[0:a]aresample=44100,apad=pad_dur={extra_hold},asplit=2[voice][sc];"
                "[sfx][sc]sidechaincompress=threshold=0.03:ratio=6:attack=40:release=350[ducked_sfx];"
                f"[voice][ducked_sfx]amix=inputs=2:duration=first:dropout_transition=0{af_tail}[aout]"
            )
            cmd = [
                "ffmpeg", "-y", "-i", raw_clip,
                "-filter_complex", filter_complex,
                "-vf", vf_chain,
                "-map", "0:v", "-map", "[aout]",
                "-t", str(total_out_dur),
                "-c:v", "libx264", "-preset", "fast",
                "-c:a", "aac", "-ar", "44100", "-ac", "2", "-b:a", "192k",
                norm_clip,
            ]
        else:
            cmd = [
                "ffmpeg", "-y", "-i", raw_clip,
                "-vf", vf_chain,
                "-t", str(total_out_dur),
                "-c:v", "libx264", "-preset", "fast",
                "-c:a", "aac", "-ar", "44100", "-ac", "2", "-b:a", "192k",
                norm_clip,
            ]

        subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)
        processed_clips.append(norm_clip)
        clip_durations.append(total_out_dur)

    final_video_path = os.path.join(output_dir, "final_production.mp4")

    if len(processed_clips) == 1:
        os.replace(processed_clips[0], final_video_path)
        return final_video_path

    # Chain smooth 0.4s cinema cross-dissolves (xfade) and L-cut audio bridges (acrossfade)
    fade_dur = 0.4
    inputs = list()
    for clip in processed_clips:
        inputs.extend(["-i", clip])

    filter_parts = list()
    cur_v = "[0:v]"
    cur_a = "[0:a]"
    cumulative_offset = clip_durations[0] - fade_dur

    for i in range(1, len(processed_clips)):
        next_v = f"[{i}:v]"
        next_a = f"[{i}:a]"
        out_v = f"[v{i}]" if i < len(processed_clips) - 1 else "[vout]"
        out_a = f"[a{i}]" if i < len(processed_clips) - 1 else "[aout]"

        filter_parts.append(f"{cur_v}{next_v}xfade=transition=fade:duration={fade_dur}:offset={cumulative_offset:.3f}{out_v}")
        filter_parts.append(f"{cur_a}{next_a}acrossfade=d={fade_dur}:c1=tri:c2=tri{out_a}")

        cur_v = out_v
        cur_a = out_a
        cumulative_offset += clip_durations[i] - fade_dur

    xfade_cmd = [
        "ffmpeg", "-y",
        *inputs,
        "-filter_complex", ";".join(filter_parts),
        "-map", "[vout]", "-map", "[aout]",
        "-c:v", "libx264", "-preset", "fast", "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-ar", "44100", "-ac", "2", "-b:a", "192k",
        final_video_path,
    ]
    subprocess.run(xfade_cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)

    return final_video_path

total_vid_dur = sum(clip_durations) - fade_dur * (len(processed_clips) - 1)
hold_dur = 1.0
fade_dur_out = 0.8
fade_start = max(0.5, (total_vid_dur + hold_dur) - fade_dur_out)
outro_cmd = [
    "ffmpeg", "-y", "-i", pre_outro_path,
    "-vf", f"tpad=stop_mode=clone:stop_duration={hold_dur},fade=t=out:st={fade_start:.3f}:d={fade_dur_out}",
    "-af", f"apad=pad_dur={hold_dur},afade=t=out:st={fade_start:.3f}:d={fade_dur_out}",
    "-c:v", "libx264", "-preset", "fast", "-pix_fmt", "yuv420p",
    "-c:a", "aac", "-ar", "44100", "-ac", "2", "-b:a", "192k",
    final_video_path,
]
subprocess.run(outro_cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)

