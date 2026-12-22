import asyncio
import os
import subprocess
import edge_tts


# Map character gender + emotion to neural voice profiles & prosody
VOICE_PROFILES = {
    "male": {
        "default": "en-US-AndrewMultilingualNeural",
        "excited": "en-US-BrianMultilingualNeural",
        "dramatic": "en-US-ChristopherNeural",
        "urgent": "en-US-GuyNeural",
        "cheerful": "en-US-AndrewMultilingualNeural",
        "calm": "en-GB-RyanNeural",
        "whisper": "en-US-SteffanNeural",
    },
    "female": {
        "default": "en-US-AvaMultilingualNeural",
        "excited": "en-US-EmmaMultilingualNeural",
        "dramatic": "en-GB-SoniaNeural",
        "urgent": "en-US-JennyNeural",
        "cheerful": "en-US-AriaNeural",
        "calm": "en-US-AvaMultilingualNeural",
        "whisper": "en-US-MichelleNeural",
    },
}

EMOTION_PROSODY = {
    "excited": {"rate": "+12%", "pitch": "+4Hz"},
    "dramatic": {"rate": "-6%", "pitch": "-3Hz"},
    "urgent": {"rate": "+16%", "pitch": "+2Hz"},
    "cheerful": {"rate": "+6%", "pitch": "+3Hz"},
    "calm": {"rate": "-5%", "pitch": "-1Hz"},
    "whisper": {"rate": "-10%", "pitch": "-4Hz"},
    "default": {"rate": "+0%", "pitch": "+0Hz"},
}


def get_audio_duration(file_path: str) -> float:
    """Returns exact audio duration in seconds using ffprobe."""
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


async def _synthesize_line(text: str, voice: str, rate: str, pitch: str, output_path: str):
    communicate = edge_tts.Communicate(text=text, voice=voice, rate=rate, pitch=pitch)
    await communicate.save(output_path)


def generate_scene_voices(script_data: dict, output_dir: str, voice_accent: str = "Global (Multilingual)") -> dict:
    """
    Generates MP3 voiceovers for every scene in script_data,
    measures exact durations, and updates each scene dictionary.
    """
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

        # Keep each character's base voice consistent across scenes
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
            asyncio.run(
                _synthesize_line(
                    text=dialogue,
                    voice=voice,
                    rate=prosody["rate"],
                    pitch=prosody["pitch"],
                    output_path=audio_path,
                )
            )
            duration = max(get_audio_duration(audio_path), 2.0)
        else:
            # Silent 3-second audio track if a scene has no spoken dialogue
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

    return script_data
