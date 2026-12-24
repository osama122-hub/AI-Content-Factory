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

def _clean_cinema_caption(dialogue: str, max_chars_per_line: int = 32) -> str:
    cleaned = re.sub(r"^\[[^\]]+\]\s*", "", dialogue.strip())
    cleaned = re.sub(r"^[A-Za-z0-9_ ]{2,18}:\s*", "", cleaned)
    wrapped = textwrap.fill(cleaned, width=max_chars_per_line)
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
        with open(srt_path, "w", encoding="utf-8") as f:
            f.write("")
        return False
    wrap_width = 26 if is_vertical else 38
    caption = _clean_cinema_caption(dialogue, max_chars_per_line=wrap_width)
    start_ts = _format_srt_timestamp(0.10)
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
    elif mood == "city_traffic":
        base_sfx = f"anoisesrc=color=brown:amplitude=0.15:r=44100:d={duration},lowpass=f=260[base_sfx]"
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
    elif beat == "heartbeat_thump":
        one_shot = f"sine=frequency=65:sample_rate=44100:duration={duration},volume=0.28,tremolo=f=1.6:d=0.95[beat]"
    else:
        return base_sfx.replace("[base_sfx]", "[sfx]")

    return f"{base_sfx};{one_shot};[base_sfx][beat]amix=inputs=2:duration=first:dropout_transition=0[sfx]"

def assemble_final_movie(script_data: dict, output_dir: str, burn_subtitles: bool = True, add_ambience: bool = True) -> str:
    os.makedirs(output_dir, exist_ok=True)
    scenes = list(script_data.get("scenes") or ())
    if not scenes:
        raise ValueError("No scenes found in script_data to assemble.")

    is_vertical = script_data.get("aspect_ratio", "16:9") == "9:16"
    language = script_data.get("language", "English")
    grade_filter = _get_color_grade_filter(script_data.get("color_grade", "teal_amber_cinema"))
    processed_clips = list()
    clip_durations = list()

    for scene in scenes:
        scene_num = scene["scene_number"]
        raw_clip = scene["video_clip_path"]
        duration = float(scene.get("duration", 3.0))
        post_pause = float(scene.get("post_pause", 0.35))
        norm_clip = os.path.join(output_dir, f"norm_{scene_num:02d}.mp4")

        vf_filters = ["fps=24", grade_filter, "format=yuv420p"]
        if burn_subtitles and language == "English":
            srt_path = os.path.join(output_dir, f"sub_{scene_num:02d}.srt")
            if _create_scene_srt(scene, srt_path, is_vertical=is_vertical):
                escaped_srt = srt_path.replace("\\", "/").replace(":", "\\:")
                font_size = 11 if is_vertical else 14
                margin_v = 36 if is_vertical else 24
                style_str = f"FontName=DejaVu Sans,FontSize={font_size},Bold=1,PrimaryColour=&H00FFFFFF,OutlineColour=&H00000000,BorderStyle=1,Outline=1.6,Shadow=1.0,Alignment=2,MarginV={margin_v}"
                vf_filters.append(f"subtitles='{escaped_srt}':force_style='{style_str}'")

        extra_hold = post_pause + 0.45
        total_out_dur = duration + extra_hold
        vf_filters.append(f"tpad=stop_mode=clone:stop_duration={extra_hold}")
        vf_chain = ",".join(vf_filters)

        if add_ambience:
            sfx_gen = _build_sfx_and_beat_filter(scene.get("sfx_mood", "calm_breeze"), scene.get("beat_sfx", "none"), total_out_dur)
            filter_complex = f"{sfx_gen};[0:a]aresample=44100,apad=pad_dur={extra_hold},asplit=2[voice][sc];[sfx][sc]sidechaincompress=threshold=0.03:ratio=6:attack=40:release=350[ducked_sfx];[voice][ducked_sfx]amix=inputs=2:duration=first:dropout_transition=0[aout]"
            cmd = ["ffmpeg", "-y", "-i", raw_clip, "-filter_complex", filter_complex, "-vf", vf_chain, "-map", "0:v", "-map", "[aout]", "-t", str(total_out_dur), "-c:v", "libx264", "-preset", "fast", "-c:a", "aac", "-ar", "44100", "-ac", "2", "-b:a", "192k", norm_clip]
        else:
            cmd = ["ffmpeg", "-y", "-i", raw_clip, "-vf", vf_chain, "-t", str(total_out_dur), "-c:v", "libx264", "-preset", "fast", "-c:a", "aac", "-ar", "44100", "-ac", "2", "-b:a", "192k", norm_clip]

        subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)
        processed_clips.append(norm_clip)
        clip_durations.append(total_out_dur)

    pre_outro_path = os.path.join(output_dir, "pre_outro.mp4")
    final_video_path = os.path.join(output_dir, "final_production.mp4")

    if len(processed_clips) == 1:
        os.replace(processed_clips[0], pre_outro_path)
        total_vid_dur = clip_durations[0]
    else:
        # Progressive 2-clip merging keeps RAM tiny (<250MB) even on 16-scene HD movies
        fade_dur = 0.4
        current_vid = processed_clips[0]
        current_dur = clip_durations[0]

        for i in range(1, len(processed_clips)):
            next_vid = processed_clips[i]
            next_dur = clip_durations[i]
            step_out = pre_outro_path if i == len(processed_clips) - 1 else os.path.join(output_dir, f"merge_step_{i:02d}.mp4")
            offset = max(0.2, current_dur - fade_dur)

            fc = (
                f"[0:v][1:v]xfade=transition=fade:duration={fade_dur}:offset={offset:.3f}[vout];"
                f"[0:a][1:a]acrossfade=d={fade_dur}:c1=tri:c2=tri[aout]"
            )
            subprocess.run(
                [
                    "ffmpeg", "-y", "-i", current_vid, "-i", next_vid,
                    "-filter_complex", fc,
                    "-map", "[vout]", "-map", "[aout]",
                    "-c:v", "libx264", "-preset", "ultrafast", "-crf", "22", "-pix_fmt", "yuv420p",
                    "-c:a", "aac", "-ar", "44100", "-ac", "2", "-b:a", "192k",
                    step_out,
                ],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                check=True,
            )
            if current_vid != processed_clips[0] and os.path.exists(current_vid):
                os.remove(current_vid)
            current_vid = step_out
            current_dur = offset + next_dur

        total_vid_dur = current_dur

    hold_dur, fade_dur_out = 1.0, 0.8
    fade_start = max(0.5, (total_vid_dur + hold_dur) - fade_dur_out)
    subprocess.run(
        [
            "ffmpeg", "-y", "-i", pre_outro_path,
            "-vf", f"tpad=stop_mode=clone:stop_duration={hold_dur},fade=t=out:st={fade_start:.3f}:d={fade_dur_out}",
            "-af", f"apad=pad_dur={hold_dur},afade=t=out:st={fade_start:.3f}:d={fade_dur_out}",
            "-c:v", "libx264", "-preset", "ultrafast", "-crf", "22", "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-ar", "44100", "-ac", "2", "-b:a", "192k",
            final_video_path,
        ],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        check=True,
    )
    if os.path.exists(pre_outro_path):
        os.remove(pre_outro_path)
    return final_video_path
