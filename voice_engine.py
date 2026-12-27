import asyncio
import os
import re
import subprocess
import time
import wave
import edge_tts
from gtts import gTTS
from mutagen.mp3 import MP3
import numpy as np

CAST_VOICE_POOLS = {
    "English": {
        "Global (Multilingual)": {
            "male": (
                "en-US-AndrewMultilingualNeural",
                "en-US-BrianMultilingualNeural",
                "en-US-ChristopherNeural",
                "en-US-GuyNeural",
                "en-GB-RyanNeural",
            ),
            "female": (
                "en-US-AvaMultilingualNeural",
                "en-US-EmmaMultilingualNeural",
                "en-US-AriaNeural",
                "en-US-JennyNeural",
                "en-GB-SoniaNeural",
            ),
        },
        "South Asian / Desi English": {
            "male": ("en-IN-PrabhatNeural", "en-GB-RyanNeural", "en-US-AndrewMultilingualNeural"),
            "female": ("en-IN-NeerjaNeural", "en-GB-SoniaNeural", "en-US-AvaMultilingualNeural"),
        },
        "British Cinematic": {
            "male": ("en-GB-RyanNeural", "en-GB-ThomasNeural", "en-US-BrianMultilingualNeural"),
            "female": ("en-GB-SoniaNeural", "en-GB-LibbyNeural", "en-US-EmmaMultilingualNeural"),
        },
    },
    "Urdu": {
        "default": {
            "male": ("ur-PK-AsadNeural", "ur-IN-SalmanNeural"),
            "female": ("ur-PK-UzmaNeural", "ur-IN-GulNeural"),
        }
    },
    "Hindi": {
        "default": {
            "male": ("hi-IN-MadhurNeural", "hi-IN-ArjunNeural"),
            "female": ("hi-IN-SwaraNeural", "hi-IN-AnanyaNeural"),
        }
    },
}

EMOTION_PROFILES = {
    "laughing": {"rate": "+14%", "pitch": "+6Hz", "volume": "+8%", "pause_ms": 130, "pitch_mult": 1.07, "tempo_mult": 1.10},
    "giggling": {"rate": "+16%", "pitch": "+8Hz", "volume": "+4%", "pause_ms": 110, "pitch_mult": 1.09, "tempo_mult": 1.12},
    "crying": {"rate": "-15%", "pitch": "-5Hz", "volume": "-4%", "pause_ms": 360, "pitch_mult": 0.94, "tempo_mult": 0.88},
    "heartbroken": {"rate": "-17%", "pitch": "-6Hz", "volume": "-6%", "pause_ms": 400, "pitch_mult": 0.93, "tempo_mult": 0.86},
    "excited": {"rate": "+14%", "pitch": "+5Hz", "volume": "+10%", "pause_ms": 140, "pitch_mult": 1.06, "tempo_mult": 1.12},
    "angry": {"rate": "+11%", "pitch": "+3Hz", "volume": "+12%", "pause_ms": 150, "pitch_mult": 1.03, "tempo_mult": 1.08},
    "dramatic": {"rate": "-7%", "pitch": "-3Hz", "volume": "+5%", "pause_ms": 280, "pitch_mult": 0.96, "tempo_mult": 0.94},
    "urgent": {"rate": "+17%", "pitch": "+4Hz", "volume": "+10%", "pause_ms": 110, "pitch_mult": 1.05, "tempo_mult": 1.14},
    "cheerful": {"rate": "+8%", "pitch": "+3Hz", "volume": "+5%", "pause_ms": 170, "pitch_mult": 1.04, "tempo_mult": 1.05},
    "calm": {"rate": "-5%", "pitch": "-1Hz", "volume": "+0%", "pause_ms": 240, "pitch_mult": 0.99, "tempo_mult": 0.96},
    "whisper": {"rate": "-12%", "pitch": "-4Hz", "volume": "-10%", "pause_ms": 300, "pitch_mult": 0.95, "tempo_mult": 0.90},
    "default": {"rate": "+0%", "pitch": "+0Hz", "volume": "+0%", "pause_ms": 200, "pitch_mult": 1.00, "tempo_mult": 1.00},
}

FEMALE_NAMES = {
    "clara", "sarah", "sara", "anna", "emma", "maya", "elena", "ayesha",
    "fatima", "zara", "maria", "sophia", "lily", "hina", "sana", "nadia",
    "amna", "rabia", "kiran", "priya", "ananya", "neha", "pooja", "meera",
}

def get_audio_duration(file_path: str) -> float:
    try:
        audio = MP3(file_path)
        if audio.info.length > 0:
            return round(float(audio.info.length), 3)
    except Exception:
        pass
    cmd = (
        "ffprobe", "-v", "error",
        "-show_entries", "format=duration",
        "-of", "default=noprint_wrappers=1:nokey=1",
        file_path,
    )
    res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    try:
        return round(float(res.stdout.strip()), 3)
    except ValueError:
        return 3.0

def verify_audio_quality(file_path: str) -> tuple:
    """Quality Gate: Returns (is_valid_speech, mean_volume_db, duration_sec)."""
    if not os.path.exists(file_path) or os.path.getsize(file_path) < 1000:
        return (False, -91.0, 0.0)
    dur = get_audio_duration(file_path)
    if dur < 0.4:
        return (False, -91.0, dur)
    res = subprocess.run(
        ("ffmpeg", "-i", file_path, "-af", "volumedetect", "-f", "null", "-"),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    match = re.search(r"mean_volume:\s*([-\d.]+)\s*dB", res.stderr)
    mean_db = float(match.group(1)) if match else -91.0
    is_valid = mean_db > -55.0
    return (is_valid, mean_db, dur)

def _extract_speech_envelope(mp3_path: str, steps_per_sec: int = 10) -> list:
    """Extracts normalized 0.0-1.0 amplitude envelope so character portraits animate in sync with speech."""
    wav_tmp = mp3_path + ".env.wav"
    try:
        subprocess.run(
            ("ffmpeg", "-y", "-i", mp3_path, "-ac", "1", "-ar", "8000", wav_tmp),
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=True,
        )
        with wave.open(wav_tmp, "rb") as wf:
            frames = wf.readframes(wf.getnframes())
            samples = np.frombuffer(frames, dtype=np.int16).astype(np.float32) / 32768.0
        if len(samples) == 0:
            return [0.5]
        chunk_size = max(1, 8000 // steps_per_sec)
        num_chunks = max(1, len(samples) // chunk_size)
        rms_vals = list()
        for i in range(num_chunks):
            seg = samples[i * chunk_size : (i + 1) * chunk_size]
            rms = float(np.sqrt(np.mean(seg ** 2))) if len(seg) > 0 else 0.0
            rms_vals.append(rms)
        peak = max(rms_vals) if rms_vals else 1.0
        if peak < 1e-5:
            return [0.0 for _ in rms_vals]
        return [round(min(1.0, v / peak), 3) for v in rms_vals]
    except Exception:
        return [0.5, 0.8, 0.3, 0.7]
    finally:
        if os.path.exists(wav_tmp):
            try:
                os.remove(wav_tmp)
            except OSError:
                pass

def _shape_emotional_performance(raw_text: str, emotion: str, language: str) -> list:
    text = re.sub(r"\[[^\]]+\]", " ", str(raw_text or "")).strip()
    if not text:
        return list()

    tag_replacements = {
        r"\(\s*(?:laughs?|laughing|chuckles?|giggles?)\s*\)": " Ha-ha-ha! ",
        r"\(\s*(?:cries?|crying|sobs?|sobbing|weeps?)\s*\)": " ... h-hh... ",
        r"\(\s*(?:sighs?|sighing)\s*\)": " Hhh... ",
        r"\(\s*(?:gasps?|gasping)\s*\)": " Ah—! ",
    }
    for pattern, repl in tag_replacements.items():
        text = re.sub(pattern, repl, text, flags=re.IGNORECASE)

    if language == "English":
        if emotion in ("laughing", "giggling") and not any(k in text.lower() for k in ("ha-ha", "haha", "hehe")):
            text = f"Ha-ha! {text}"
        elif emotion in ("crying", "heartbroken"):
            text = re.sub(r",\s*", "... ", text)

    raw_chunks = [c.strip() for c in re.split(r"(?<=[!?…—])\s+|(?<=\.\.\.)\s+", text) if c.strip()]
    if not raw_chunks:
        raw_chunks = [text]

    shaped_segments = list()
    for chunk in raw_chunks:
        clean_chunk = re.sub(r"\*[^*]+\*", "", chunk).strip()
        if not clean_chunk or not re.search(r"[a-zA-Z0-9\u0600-\u06FF\u0900-\u097F]", clean_chunk):
            continue
        seg_emo = emotion
        if any(w in clean_chunk.lower() for w in ("ha-ha", "haha", "hehe")):
            seg_emo = "laughing"
        elif clean_chunk.endswith("!") and emotion not in ("crying", "whisper", "calm"):
            seg_emo = "excited" if emotion == "default" else emotion
        shaped_segments.append((clean_chunk, seg_emo))

    return shaped_segments or [(re.sub(r"\*[^*]+\*", "", text).strip(), emotion)]

async def _edge_tts_to_file(text: str, voice: str, rate: str, pitch: str, volume: str, out_path: str):
    comm = edge_tts.Communicate(text=text, voice=voice, rate=rate, pitch=pitch, volume=volume)
    await comm.save(out_path)

def _synthesize_segment_resilient(
    text: str,
    primary_voice: str,
    backup_voice: str,
    gender: str,
    language: str,
    emotion: str,
    out_path: str,
) -> str:
    prof = EMOTION_PROFILES.get(emotion, EMOTION_PROFILES["default"])
    for attempt, v_name in enumerate((primary_voice, backup_voice)):
        try:
            loop = asyncio.new_event_loop()
            asyncio.set_event_loop(loop)
            loop.run_until_complete(
                _edge_tts_to_file(
                    text=text,
                    voice=v_name,
                    rate=prof["rate"],
                    pitch=prof["pitch"],
                    volume=prof["volume"],
                    out_path=out_path,
                )
            )
            loop.close()
            ok, _, _ = verify_audio_quality(out_path)
            if ok:
                return "Edge-TTS Neural"
        except Exception:
            time.sleep(0.35 + attempt * 0.35)

    # Cloud-safe gTTS fallback with FFmpeg pitch & tempo emotion shaping
    if not re.search(r"[a-zA-Z0-9\u0600-\u06FF\u0900-\u097F]", text or ""):
        subprocess.run(
            ("ffmpeg", "-y", "-f", "lavfi", "-i", "anullsrc=r=44100:cl=mono", "-t", "0.5", "-c:a", "libmp3lame", out_path),
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        return "Pause Segment"

    raw_gtts = out_path + ".gtts.mp3"
    gtts_lang = "ur" if language == "Urdu" else ("hi" if language == "Hindi" else "en")
    gtts_tld = "co.in" if language == "Hindi" else ("co.uk" if gender == "male" else "com")
    tts = gTTS(text=text, lang=gtts_lang, tld=gtts_tld, slow=(emotion in ("crying", "heartbroken", "whisper")))
    tts.save(raw_gtts)

    base_pitch = 0.92 if (gender == "male" and language == "English") else 1.0
    p_mult = round(base_pitch * prof["pitch_mult"], 3)
    t_mult = round(prof["tempo_mult"] / p_mult, 3)
    t_mult = max(0.75, min(1.35, t_mult))
    af = f"asetrate=24000*{p_mult},aresample=44100,atempo={t_mult}"
    res = subprocess.run(
        ("ffmpeg", "-y", "-i", raw_gtts, "-af", af, "-c:a", "libmp3lame", "-b:a", "192k", out_path),
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
    )
    if res.returncode != 0 or not verify_audio_quality(out_path)[0]:
        os.replace(raw_gtts, out_path)
    elif os.path.exists(raw_gtts):
        os.remove(raw_gtts)
    return "gTTS Pitch-Shaped"

def _master_voice_clip(raw_mp3: str, final_mp3: str):
    af = (
        "highpass=f=85,"
        "acompressor=threshold=-18dB:ratio=2.5:attack=15:release=120,"
        "loudnorm=I=-16:TP=-1.5:LRA=11"
    )
    cmd = (
        "ffmpeg", "-y", "-i", raw_mp3,
        "-af", af,
        "-c:a", "libmp3lame", "-ar", "44100", "-b:a", "192k",
        final_mp3,
    )
    res = subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    if res.returncode != 0 or not verify_audio_quality(final_mp3)[0]:
        os.replace(raw_mp3, final_mp3)
    elif os.path.exists(raw_mp3):
        os.remove(raw_mp3)

def generate_scene_voices(script_data: dict, output_dir: str, voice_accent: str = "Global (Multilingual)") -> dict:
    os.makedirs(output_dir, exist_ok=True)
    if script_data.get("is_static"):
        script_data["audio_qa"] = {"passed": True, "verified_clips": 0, "silent_clips": 0, "engine": "Static Visual Mode"}
        return script_data

    language = script_data.get("language", "English")
    if language not in CAST_VOICE_POOLS:
        language = "English"

    raw_genders = script_data.get("character_genders")
    char_genders = {k.lower(): str(v).lower() for k, v in raw_genders.items()} if isinstance(raw_genders, dict) else {}
    speaker_assigned_voice = {}
    gender_counters = {"male": 0, "female": 0}

    verified_count = 0
    silent_count = 0
    engines_seen = set()

    for scene in script_data.get("scenes") or ():
        if not isinstance(scene, dict):
            continue
        scene_num = scene["scene_number"]
        speaker = (scene.get("active_speaker") or "Narrator").strip()
        sp_low = speaker.lower()

        if sp_low in char_genders and char_genders[sp_low] in ("male", "female"):
            gender = char_genders[sp_low]
        elif sp_low in FEMALE_NAMES:
            gender = "female"
        else:
            gender = str(scene.get("gender", "male")).lower()
            if gender not in ("male", "female"):
                gender = "male"

        if sp_low not in speaker_assigned_voice:
            if language == "English":
                pool = CAST_VOICE_POOLS["English"].get(voice_accent, CAST_VOICE_POOLS["English"]["Global (Multilingual)"])[gender]
            else:
                pool = CAST_VOICE_POOLS[language]["default"][gender]
            idx = gender_counters[gender] % len(pool)
            gender_counters[gender] += 1
            speaker_assigned_voice[sp_low] = (pool[idx], pool[0])

        primary_voice, backup_voice = speaker_assigned_voice[sp_low]
        emotion = str(scene.get("emotion", "default")).lower()
        raw_dialogue = str(scene.get("dialogue", "")).strip()

        final_audio_path = os.path.join(output_dir, f"scene_{scene_num:03d}_voice.mp3")
        segments = _shape_emotional_performance(raw_dialogue, emotion, language)

        if segments:
            part_files = list()
            engine_used = "Edge-TTS Neural"
            for seg_idx, (seg_text, seg_emo) in enumerate(segments):
                seg_path = os.path.join(output_dir, f"tmp_s{scene_num:03d}_p{seg_idx}.mp3")
                engine_used = _synthesize_segment_resilient(
                    text=seg_text,
                    primary_voice=primary_voice,
                    backup_voice=backup_voice,
                    gender=gender,
                    language=language,
                    emotion=seg_emo,
                    out_path=seg_path,
                )
                part_files.append((seg_path, EMOTION_PROFILES.get(seg_emo, EMOTION_PROFILES["default"])["pause_ms"]))

            raw_merged = os.path.join(output_dir, f"tmp_s{scene_num:03d}_merged.mp3")
            if len(part_files) == 1:
                os.replace(part_files[0][0], raw_merged)
            else:
                concat_list = os.path.join(output_dir, f"tmp_s{scene_num:03d}_list.txt")
                with open(concat_list, "w", encoding="utf-8") as cf:
                    for p_idx, (p_file, pause_ms) in enumerate(part_files):
                        cf.write(f"file '{os.path.abspath(p_file).replace(chr(92), '/')}'\n")
                        if p_idx < len(part_files) - 1:
                            sil_file = os.path.join(output_dir, f"tmp_s{scene_num:03d}_sil{p_idx}.mp3")
                            subprocess.run(
                                (
                                    "ffmpeg", "-y", "-f", "lavfi", "-i", "anullsrc=r=44100:cl=mono",
                                    "-t", f"{pause_ms / 1000.0:.3f}", "-c:a", "libmp3lame", "-b:a", "192k", sil_file,
                                ),
                                stdout=subprocess.DEVNULL,
                                stderr=subprocess.DEVNULL,
                            )
                            cf.write(f"file '{os.path.abspath(sil_file).replace(chr(92), '/')}'\n")

                subprocess.run(
                    ("ffmpeg", "-y", "-f", "concat", "-safe", "0", "-i", concat_list, "-c", "copy", raw_merged),
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )
                for f_name in os.listdir(output_dir):
                    if f_name.startswith(f"tmp_s{scene_num:03d}_p") or f_name.startswith(f"tmp_s{scene_num:03d}_sil") or f_name.endswith("_list.txt"):
                        try:
                            os.remove(os.path.join(output_dir, f_name))
                        except OSError:
                            pass

            _master_voice_clip(raw_merged, final_audio_path)
            ok, mean_db, dur = verify_audio_quality(final_audio_path)
            if not ok:
                # Emergency direct gTTS guarantee if mastered merge failed
                tts = gTTS(text=re.sub(r"\([^)]+\)", "", raw_dialogue) or "Next scene.", lang="en")
                tts.save(final_audio_path)
                ok, mean_db, dur = verify_audio_quality(final_audio_path)

            duration = max(dur, 2.3)
