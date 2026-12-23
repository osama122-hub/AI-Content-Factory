import asyncio
import os
import subprocess
import time
import edge_tts
from gtts import gTTS

VOICE_PROFILES = {
    "male": {
        "default": "en-US-GuyNeural",
        "excited": "en-US-GuyNeural",
        "dramatic": "en-US-ChristopherNeural",
        "urgent": "en-US-GuyNeural",
        "cheerful": "en-US-AndrewMultilingualNeural",
        "calm": "en-GB-RyanNeural",
        "whisper": "en-US-ChristopherNeural",
    },
    "female": {
        "default": "en-US-JennyNeural",
        "excited": "en-US-AriaNeural",
        "dramatic": "en-GB-SoniaNeural",
        "urgent": "en-US-JennyNeural",
        "cheerful": "en-US-AriaNeural",
        "calm": "en-US-AvaMultilingualNeural",
        "whisper": "en-US-JennyNeural",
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

def get_audio_duration(file_path: str) -> float:
    cmd = [
        "ffprobe",
        "-v", "error",
        "-show_entries", "format=duration",
        "-of", "default=noprint_wrappers=1:nokey=1",
        file_path,
    ]
    result = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    try:
        return round(float(result.stdout.strip()), 3)
    except ValueError:
        return 3.5

async def _synthesize_edge(text: str, voice: str, rate: str, pitch: str, output_path: str):
    communicate = edge_tts.Communicate(text=text, voice=voice, rate=rate, pitch=pitch)
    await communicate.save(output_path)

def _synthesize_with_fallback(text: str, primary_voice: str, gender: str, rate: str, pitch: str, output_path: str):
    backup_voice = "en-US-GuyNeural" if gender == "male" else "en-US-JennyNeural"
    voices_to_try = [primary_voice, backup_voice, "en-US-AriaNeural"]

    for attempt, v in enumerate(voices_to_try):
        try:
            asyncio.run(_synthesize_edge(text=text, voice=v, rate=rate, pitch=pitch, output_path=output_path))
            if os.path.exists(output_path) and os.path.getsize(output_path) > 500:
                return
        except Exception:
            time.sleep(1.5 + attempt)

    # Automatic gTTS fallback if Edge-TTS temporarily blocks the cloud IP
    tld = "co.uk" if gender == "male" else "com"
    tts = gTTS(text=text, lang="en", tld=tld, slow=False)
    tts.save(output_path)

def generate_scene_voices(script_data: dict, output_dir: str, voice_accent: str = "Global (Multilingual)") -> dict:
    os.makedirs(output_dir, exist_ok=True)
    speaker_voice_cache = {}

    for scene in script_data.get("scenes", []):
        scene_num = scene["scene_number"]
        speaker = scene.get("speaker", "Narrator")
        gender = scene.get("gender", "male").lower()
        if gender not in ("male", "female"):
            gender = "male"

        emotion = scene.get("emotion", "default").lower()
        dialogue = scene.get("dialogue", "").strip()

            char_genders = {k.lower(): v.lower() for k, v in (script_data.get("character_genders") or {}).items()}
    female_names = {"clara", "sarah", "sara", "anna", "emma", "maya", "elena", "ayesha", "fatima", "zara", "maria", "sophia", "lily"}

    for scene in script_data.get("scenes", ()):
        scene_num = scene["scene_number"]
        speaker = (scene.get("active_speaker") or scene.get("speaker") or "Narrator").strip()
        sp_low = speaker.lower()

        # 1. Resolve gender strictly from character_genders dict first, then scene tag, then name heuristic
        if sp_low in char_genders and char_genders[sp_low] in ("male", "female"):
            gender = char_genders[sp_low]
        elif sp_low in female_names:
            gender = "female"
        else:
            gender = str(scene.get("gender", "male")).lower()
            if gender not in ("male", "female"):
                gender = "male"


        if speaker not in speaker_voice_cache:
            if voice_accent == "South Asian / Desi English":
                speaker_voice_cache[speaker] = "en-IN-PrabhatNeural" if gender == "male" else "en-IN-NeerjaNeural"
            elif voice_accent == "British Cinematic":
                speaker_voice_cache[speaker] = "en-GB-RyanNeural" if gender == "male" else "en-GB-SoniaNeural"
            else:
                speaker_voice_cache[speaker] = VOICE_PROFILES[gender].get(
                    emotion, VOICE_PROFILES[gender]["default"]
                )

        voice = speaker_voice_cache[speaker]
        prosody = EMOTION_PROSODY.get(emotion, EMOTION_PROSODY["default"])
        audio_path = os.path.join(output_dir, f"scene_{scene_num:02d}_voice.mp3")

        if dialogue:
            _synthesize_with_fallback(
                text=dialogue,
                primary_voice=voice,
                gender=gender,
                rate=prosody["rate"],
                pitch=prosody["pitch"],
                output_path=audio_path,
            )
            duration = max(get_audio_duration(audio_path), 2.2)
        else:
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
        time.sleep(0.4)

    return script_data
