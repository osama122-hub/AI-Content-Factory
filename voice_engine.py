import asyncio
import os
import re
import subprocess
import time
import edge_tts
from gtts import gTTS
from mutagen.mp3 import MP3

# Distinct neural voice pools so multiple characters in one story sound genuinely different
CAST_VOICE_POOLS = {
    "English": {
        "Global (Multilingual)": {
            "male": [
                "en-US-AndrewMultilingualNeural",
                "en-US-BrianMultilingualNeural",
                "en-US-ChristopherNeural",
                "en-US-GuyNeural",
                "en-GB-RyanNeural",
            ],
            "female": [
                "en-US-AvaMultilingualNeural",
                "en-US-EmmaMultilingualNeural",
                "en-US-AriaNeural",
                "en-US-JennyNeural",
                "en-GB-SoniaNeural",
            ],
        },
        "South Asian / Desi English": {
            "male": ["en-IN-PrabhatNeural", "en-GB-RyanNeural", "en-US-AndrewMultilingualNeural"],
            "female": ["en-IN-NeerjaNeural", "en-GB-SoniaNeural", "en-US-AvaMultilingualNeural"],
        },
        "British Cinematic": {
            "male": ["en-GB-RyanNeural", "en-GB-ThomasNeural", "en-US-BrianMultilingualNeural"],
            "female": ["en-GB-SoniaNeural", "en-GB-LibbyNeural", "en-US-EmmaMultilingualNeural"],
        },
    },
    "Urdu": {
        "default": {
            "male": ["ur-PK-AsadNeural", "ur-IN-SalmanNeural"],
            "female": ["ur-PK-UzmaNeural", "ur-IN-GulNeural"],
        }
    },
    "Hindi": {
        "default": {
            "male": ["hi-IN-MadhurNeural", "hi-IN-ArjunNeural"],
            "female": ["hi-IN-SwaraNeural", "hi-IN-AnanyaNeural"],
        }
    },
}

# Deep prosody curves: rate, pitch, volume, and breath pause behavior per emotion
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
    cmd = [
        "ffprobe", "-v", "error",
        "-show_entries", "format=duration",
        "-of", "default=noprint_wrappers=1:nokey=1",
        file_path,
    ]
    res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    try:
        return round(float(res.stdout.strip()), 3)
    except ValueError:
        return 3.0


def _shape_emotional_performance(raw_text: str, emotion: str, language: str) -> list[tuple[str, str]]:
    """
    Breaks a line into expressive micro-phrases with targeted emotion overrides so
    laughs, sobs, gasps, and dramatic pauses sound genuinely human.
    Returns list of (phrase_text, phrase_emotion).
    """
    text = raw_text.strip()
    if not text:
        return []

    # Convert inline stage tags like [laughs], *cries*, (sighs) into natural vocalizations
    tag_replacements = {
        r"[\[\*\(]\s*(?:laughs?|laughing|chuckles?|giggles?)\s*[\]\*\)]": " Ha-ha-ha! ",
        r"[\[\*\(]\s*(?:cries?|crying|sobs?|sobbing|weeps?)\s*[\]\*\)]": " ... *sob* ... ",
        r"[\[\*\(]\s*(?:sighs?|sighing)\s*[\]\*\)]": " Hhh... ",
        r"[\[\*\(]\s*(?:gasps?|gasping)\s*[\]\*\)]": " Ah—! ",
    }
    for pattern, repl in tag_replacements.items():
        text = re.sub(pattern, repl, text, flags=re.IGNORECASE)

    # Inject natural vocalized emotion markers if the scene emotion demands it
    if language == "English":
        if emotion in ("laughing", "giggling") and not any(k in text.lower() for k in ("ha-ha", "haha", "hehe")):
            text = f"Ha-ha! {text}"
        elif emotion in ("crying", "heartbroken"):
            # Add trembling breath breaks on commas and periods
            text = re.sub(r",\s*", "... ", text)
            text = text.replace("*sob*", "h-hh...")
    else:
        if emotion in ("crying", "heartbroken"):
            text = text.replace("،", "... ").replace("*sob*", "...")

    # Split into natural clauses while keeping punctuation attached
    raw_chunks = [c.strip() for c in re.split(r"(?<=[!?…—])\s+|(?<=\.\.\.)\s+", text) if c.strip()]
    if not raw_chunks:
        raw_chunks = [text]

    shaped_segments = []
    for chunk in raw_chunks:
        clean_chunk = re.sub(r"\*[^*]+\*", "", chunk).strip()
        if not clean_chunk:
            continue
        seg_emo = emotion
        if any(w in clean_chunk.lower() for w in ("ha-ha", "haha", "hehe")):
            seg_emo = "laughing"
        elif "..." in clean_chunk and emotion in ("crying", "heartbroken", "dramatic", "whisper"):
            seg_emo = emotion
        elif clean_chunk.endswith("!") and emotion not in ("crying", "whisper", "calm"):
            seg_emo = "excited" if emotion == "default" else emotion
        shaped_segments.append((clean_chunk, seg_emo))

    return shaped_segments or [(re.sub(r"\*[^*]+\*", "", text).strip(), emotion)]


async def _edge_tts_to_file(text: str, voice: str, rate: str, pitch: str, volume: str, out_path: str):
    comm = edge_tts.Communicate(text=text, voice=voice, rate=rate, pitch=pitch, volume=volume)
    await comm.save(out_path)


def _master_voice_clip(raw_mp3: str, final_mp3: str):
    """Trims dead air and applies warm broadcast vocal leveling so whispers & laughs balance cleanly."""
    af = (
        "silenceremove=start_periods=1:start_duration=0.05:start_threshold=-48dB,"
        "areverse,silenceremove=start_periods=1:start_duration=0.05:start_threshold=-48dB,areverse,"
        "highpass=f=85,acompressor=threshold=-18dB:ratio=2.5:attack=15:release=120,"
        "dynaudnorm=f=150:g=11"
    )
    cmd = [
        "ffmpeg", "-y", "-i", raw_mp3,
        "-af", af,
        "-c:a", "libmp3lame", "-ar", "44100", "-b:a", "192k",
        final_mp3,
    ]
    res = subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    if res.returncode != 0 or not os.path.exists(final_mp3) or os.path.getsize(final_mp3) < 400:
        os.replace(raw_mp3, final_mp3)
    elif os.path.exists(raw_mp3):
        os.remove(raw_mp3)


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
            asyncio.run(
                _edge_tts_to_file(
                    text=text,
                    voice=v_name,
                    rate=prof["rate"],
                    pitch=prof["pitch"],
                    volume=prof["volume"],
                    out_path=out_path,
                )
            )
            if os.path.exists(out_path) and os.path.getsize(out_path) > 400:
                return "Edge-TTS Emotional Neural"
        except Exception:
            time.sleep(0.6 + attempt * 0.6)

    gtts_lang = "ur" if language == "Urdu" else ("hi" if language == "Hindi" else "en")
    gtts_tld = "co.in" if language == "Hindi" else ("co.uk" if gender == "male" else "com")
    tts = gTTS(text=text, lang=gtts_lang, tld=gtts_tld, slow=(emotion in ("crying", "dramatic", "whisper")))
    tts.save(out_path)
    return "gTTS Fallback"


def generate_scene_voices(script_data: dict, output_dir: str, voice_accent: str = "Global (Multilingual)") -> dict:
    os.makedirs(output_dir, exist_ok=True)
    if script_data.get("is_static"):
        return script_data

    language = script_data.get("language", "English")
    if language not in CAST_VOICE_POOLS:
        language = "English"

    char_genders = {k.lower(): v.lower() for k, v in (script_data.get("character_genders") or {}).items()}
    speaker_assigned_voice = {}
    gender_counters = {"male": 0, "female": 0}

    for scene in script_data.get("scenes", []):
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

        # Assign a distinct, consistent neural voice per character
        if sp_low not in speaker_assigned_voice:
            if language == "English":
                pool = CAST_VOICE_POOLS["English"].get(voice_accent, CAST_VOICE_POOLS["English"]["Global (Multilingual)"])[gender]
            else:
                pool = CAST_VOICE_POOLS[language]["default"][gender]
            idx = gender_counters[gender] % len(pool)
            gender_counters[gender] += 1
