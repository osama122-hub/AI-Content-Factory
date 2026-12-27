import asyncio
import os
import re
import subprocess
import time
import edge_tts
from gtts import gTTS
from mutagen.mp3 import MP3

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
    "laughing": {"rate": "+14%", "pitch": "+6Hz", "volume": "+8%", "pause_ms": 140},
    "giggling": {"rate": "+16%", "pitch": "+8Hz", "volume": "+4%", "pause_ms": 120},
    "crying": {"rate": "-16%", "pitch": "-5Hz", "volume": "-6%", "pause_ms": 380},
    "heartbroken": {"rate": "-18%", "pitch": "-6Hz", "volume": "-8%", "pause_ms": 420},
    "excited": {"rate": "+15%", "pitch": "+5Hz", "volume": "+10%", "pause_ms": 150},
    "angry": {"rate": "+11%", "pitch": "+3Hz", "volume": "+14%", "pause_ms": 160},
    "dramatic": {"rate": "-7%", "pitch": "-3Hz", "volume": "+5%", "pause_ms": 300},
    "urgent": {"rate": "+18%", "pitch": "+4Hz", "volume": "+10%", "pause_ms": 110},
    "cheerful": {"rate": "+8%", "pitch": "+3Hz", "volume": "+5%", "pause_ms": 180},
    "calm": {"rate": "-5%", "pitch": "-1Hz", "volume": "+0%", "pause_ms": 260},
    "whisper": {"rate": "-13%", "pitch": "-5Hz", "volume": "-16%", "pause_ms": 320},
    "default": {"rate": "+0%", "pitch": "+0Hz", "volume": "+0%", "pause_ms": 220},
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

def _has_real_audio(file_path: str) -> bool:
    """Verifies the MP3 file exists, is >800 bytes, and is not pure silence."""
    if not os.path.exists(file_path) or os.path.getsize(file_path) < 800:
        return False
    res = subprocess.run(
        ("ffmpeg", "-i", file_path, "-af", "volumedetect", "-f", "null", "-"),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    return "max_volume: -91.0 dB" not in res.stderr

def _shape_emotional_performance(raw_text: str, emotion: str, language: str) -> list:
    text = re.sub(r"\[[^\]]+\]", " ", raw_text).strip()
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
        if not clean_chunk:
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
            if _has_real_audio(out_path):
                return "Edge-TTS Neural"
        except Exception:
            time.sleep(0.4 + attempt * 0.4)

    # Guaranteed fallback via Google TTS
    gtts_lang = "ur" if language == "Urdu" else ("hi" if language == "Hindi" else "en")
    gtts_tld = "co.in" if language == "Hindi" else ("co.uk" if gender == "male" else "com")
    tts = gTTS(text=text, lang=gtts_lang, tld=gtts_tld, slow=(emotion in ("crying", "dramatic", "whisper")))
    tts.save(out_path)
    return "gTTS Expressive"

def _master_voice_clip(raw_mp3: str, final_mp3: str):
    af = (
        "highpass=f=85,"
        "acompressor=threshold=-18dB:ratio=2.5:attack=15:release=120,"
        "dynaudnorm=f=150:g=11"
    )
    cmd = (
        "ffmpeg", "-y", "-i", raw_mp3,
        "-af", af,
        "-c:a", "libmp3lame", "-ar", "44100", "-b:a", "192k",
        final_mp3,
    )
    res = subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    if res.returncode != 0 or not _has_real_audio(final_mp3):
        os.replace(raw_mp3, final_mp3)
    elif os.path.exists(raw_mp3):
        os.remove(raw_mp3)

def generate_scene_voices(script_data: dict, output_dir: str, voice_accent: str = "Global (Multilingual)") -> dict:
    os.makedirs(output_dir, exist_ok=True)
    if script_data.get("is_static"):
        return script_data

    language = script_data.get("language", "English")
    if language not in CAST_VOICE_POOLS:
        language = "English"

    raw_genders = script_data.get("character_genders")
    char_genders = {k.lower(): str(v).lower() for k, v in raw_genders.items()} if isinstance(raw_genders, dict) else {}
    speaker_assigned_voice = {}
    gender_counters = {"male": 0, "female": 0}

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
