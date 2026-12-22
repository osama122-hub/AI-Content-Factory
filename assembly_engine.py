import os
import subprocess


def _format_srt_timestamp(seconds: float) -> str:
    hrs = int(seconds // 3600)
    mins = int((seconds % 3600) // 60)
    secs = int(seconds % 60)
    millis = int(round((seconds - int(seconds)) * 1000))
    return f"{hrs:02d}:{mins:02d}:{secs:02d},{millis:03d}"


def _create_scene_srt(scene: dict, srt_path: str):
    speaker = scene.get("speaker", "")
    dialogue = scene.get("dialogue", "").strip()
    duration = float(scene.get("duration", 3.0))

    if not dialogue:
        with open(srt_path, "w", encoding="utf-8") as f:
            f.write("")
        return False

    caption = f"[{speaker}] {dialogue}" if speaker and speaker.lower() != "narrator" else dialogue
    start_ts = _format_srt_timestamp(0.1)
    end_ts = _format_srt_timestamp(max(0.5, duration - 0.1))

    with open(srt_path, "w", encoding="utf-8") as f:
        f.write(f"1\n{start_ts} --> {end_ts}\n{caption}\n\n")
    return True


def assemble_final_movie(
    script_data: dict,
    output_dir: str,
    burn_subtitles: bool = True,
    add_ambience: bool = True,
) -> str:
    """
    Normalizes all moving scene clips, burns cinema subtitles, mixes subtle ambient soundscape,
    and exports the final complete MP4 movie.
    """
    os.makedirs(output_dir, exist_ok=True)
    scenes = script_data.get("scenes", [])
    if not scenes:
        raise ValueError("No scenes found in script_data to assemble.")

    processed_clips = []

    for scene in scenes:
        scene_num = scene["scene_number"]
        raw_clip = scene["video_clip_path"]
        duration = float(scene.get("duration", 3.0))
        norm_clip = os.path.join(output_dir, f"norm_{scene_num:02d}.mp4")

        vf_filters = ["fps=24", "format=yuv420p"]

        if burn_subtitles:
            srt_path = os.path.join(output_dir, f"sub_{scene_num:02d}.srt")
            has_subs = _create_scene_srt(scene, srt_path)
            if has_subs:
                # Escape path characters for FFmpeg subtitles filter
                escaped_srt = srt_path.replace("\\", "/").replace(":", "\\:")
                style_str = (
                    "FontName=DejaVu Sans,FontSize=20,PrimaryColour=&H00FFFFFF,"
                    "OutlineColour=&H00000000,BackColour=&H80000000,BorderStyle=3,"
                    "Outline=2,Shadow=1,MarginV=28"
                )
                vf_filters.append(f"subtitles='{escaped_srt}':force_style='{style_str}'")

        vf_chain = ",".join(vf_filters)

        if add_ambience:
            # Mix clean dialogue with low-volume cinematic warm ambience
            cmd = [
                "ffmpeg", "-y",
                "-i", raw_clip,
                "-f", "lavfi", "-t", str(duration), "-i", "anoisesrc=color=pink:amplitude=0.012:r=44100",
                "-filter_complex", "[0:a][1:a]amix=inputs=2:duration=first:dropout_transition=0[aout]",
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

    # Concatenate all normalized scene clips into final master MP4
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
