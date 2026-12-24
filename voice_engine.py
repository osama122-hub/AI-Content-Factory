import asyncio
import os
import subprocess
import time
import edge_tts
from gtts import gTTS

VOICE_BANK = {
    "English": {
        "Global (Multilingual)": {
            "male": {
                "default": "en-US-ChristopherNeural",
                "dramatic": "en-US-ChristopherNeural",
                "excited": "en-US-GuyNeural",
                "urgent": "en-US-GuyNeural",
                "cheerful": "en-US-AndrewMultilingualNeural",
                "calm": "en-GB-RyanNeural",
                "whisper": "en-US-ChristopherNeural",
            },
            "female": {
                "default": "en-US-JennyNeural",
                "dramatic": "en-GB-SoniaNeural",
                "excited": "en-US-AriaNeural",
                "urgent": "en-US-JennyNeural",
                "cheerful": "en-US-AriaNeural",
                "calm": "en-US-AvaMultilingualNeural",
                "whisper": "en-US-JennyNeural",
            },
        },
        "South Asian / Desi English": {
            "male": {"default": "en-IN-PrabhatNeural"},
            "female": {"default": "en-IN-NeerjaNeural"},
        },
        "British Cinematic": {
            "male": {"default": "en-GB-RyanNeural"},
            "female": {"default": "en-GB-SoniaNeural"},
        },
    },
    "Urdu": {
        "default": {
            "male": {"default": "ur-PK-AsadNeural"},
            "female": {"default": "ur-PK-UzmaNeural"},
        }
    },
    "Hindi": {
        "default": {
            "male": {"default": "hi-IN-MadhurNeural"},
            "female": {"default": "hi-IN-SwaraNeural"},
        }
    },
}

EMOTION_PROSODY = {
    "excited": {"rate": "+10%", "pitch": "+3Hz"},
    "dramatic": {"rate": "-5%", "pitch": "-2Hz"},
    "urgent": {"rate": "+14%", "pitch": "+2Hz"},
    "cheerful": {"rate": "+5%", "pitch": "+2Hz"},
    "calm": {"rate": "-4%", "pitch": "-1Hz"},
    "whisper": {"rate": "-8%", "pitch": "-3Hz"},
    "default": {"rate": "+0%", "pitch": "+0Hz"},
}

FEMALE_NAMES = {
    "clara", "sarah", "sara", "anna", "emma", "maya", "elena", "ayesha",
    "fatima", "zara", "maria", "sophia", "lily", "hina", "sana", "nadia",
    "amna", "rabia", "kiran", "priya", "ananya", "neha", "pooja"
}

def get_audio_duration(file_path: str) -> float:
    cmd = [
        "ffprobe", "-v", "error",
        "-show_entries", "format=duration",
        "-of", "default=noprint_wrappers=1:nokey=1",
        file_path,
    ]
    result = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    try:
        return round(float(result.stdout.strip()), 3)
    except ValueError:
        return 3.2

async def _synthesize_edge(text: str, voice: str, rate: str, pitch: str, output_path: str):
    communicate = edge_tts.Communicate(text=text, voice=voice, rate=rate, pitch=pitch)
    await communicate.save(output_path)

def _synthesize_resilient(text: str, primary_voice: str, gender: str, language: str, rate: str, pitch: str, output_path: str):
    if language == "Urdu":
        backup_voice = "ur-PK-AsadNeural" if gender == "male" else "ur-PK-UzmaNeural"
        gtts_lang, gtts_tld = "ur", "com"
    elif language == "Hindi":
        backup_voice = "hi-IN-MadhurNeural" if gender == "male" else "hi-IN-SwaraNeural"
        gtts_lang, gtts_tld = "hi", "co.in"
    else:
        backup_voice = "en-US-ChristopherNeural" if gender == "male" else "en-US-JennyNeural"
        gtts_lang, gtts_tld = "en", ("co.uk" if gender == "male" else "com")

    candidates = (primary_voice, backup_voice)
    for attempt, voice_name in enumerate(candidates):
        try:
            asyncio.run(_synthesize_edge(text=text, voice=voice_name, rate=rate, pitch=pitch, output_path=output_path))
            if os.path.exists(output_path) and os.path.getsize(output_path) > 500:
                return "Edge-TTS Neural"
        except Exception:
            time.sleep(1.0 + attempt)

    tts = gTTS(text=text, lang=gtts_lang, tld=gtts_tld, slow=False)
    tts.save(output_path)
    return "gTTS Fallback"

def generate_scene_voices(script_data: dict, output_dir: str, voice_accent: str = "Global (Multilingual)") -> dict:
    os.makedirs(output_dir, exist_ok=True)
    language = script_data.get("language", "English")
    if language not in VOICE_BANK:
        language = "English"

    char_genders = {k.lower(): v.lower() for k, v in (script_data.get("character_genders") or {}).items()}
    speaker_voice_cache = {}

    for scene in script_data.get("scenes", ()):
        scene_num = scene["scene_number"]
        speaker = (scene.get("active_speaker") or scene.get("speaker") or "Narrator").strip()
        sp_low = speaker.lower()

        if sp_low in char_genders and char_genders[sp_low] in ("male", "female"):
            gender = char_genders[sp_low]
        elif sp_low in FEMALE_NAMES:
            gender = "female"
        else:
            gender = str(scene.get("gender", "male")).lower()
            if gender not in ("male", "female"):
                gender = "male"

        emotion = str(scene.get("emotion", "default")).lower()
        dialogue = str(scene.get("dialogue", "")).strip()

        if sp_low not in speaker_voice_cache:
            if language == "English":
                accent_map = VOICE_BANK["English"].get(voice_accent, VOICE_BANK["English"]["Global (Multilingual)"])
                gender_map = accent_map.get(gender, accent_map["male"])
                speaker_voice_cache[sp_low] = gender_map.get(emotion, gender_map["default"])
            else:
                gender_map = VOICE_BANK[language]["default"][gender]
                speaker_voice_cache[sp_low] = gender_map["default"]

        voice = speaker_voice_cache[sp_low]
        prosody = EMOTION_PROSODY.get(emotion, EMOTION_PROSODY["default"])
        audio_path = os.path.join(output_dir, f"scene_{scene_num:02d}_voice.mp3")

        if dialogue:
            engine_used = _synthesize_resilient(
                text=dialogue,
                primary_voice=voice,
                gender=gender,
                language=language,
                rate=prosody["rate"],
                pitch=prosody["pitch"],
                output_path=audio_path,
            )
            duration = max(get_audio_duration(audio_path), 2.2)
        else:
            engine_used = "Silent Bed"
            duration = 3.0
            subprocess.run(
                [
                    "ffmpeg", "-y", "-f", "lavfi", "-i", "anullsrc=r=44100:cl=mono",
                    "-t", str(duration), "-q:a", "9", "-acodec", "libmp3lame", audio_path
                ],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )

        scene["audio_path"] = audio_path
        scene["duration"] = duration
        scene["voice_used"] = voice
        scene["voice_engine"] = engine_used
        time.sleep(0.25)

    return script_data
