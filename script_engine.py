import json
import os
import re
import time
from google import genai
from google.genai import types

def generate_production_script(
    idea: str,
    style: str = "Cinematic 3D Animation",
    aspect_ratio: str = "16:9",
    num_scenes: int = 5,
    api_key: str = None,
) -> dict:
    key = api_key or os.environ.get("GEMINI_API_KEY")
    if not key:
        raise ValueError("Missing Gemini API Key. Provide it in the sidebar.")

    client = genai.Client(api_key=key)

    system_instruction = f"""
You are an elite Film Director and AI Video Production Architect.
Turn the user's short idea into a COMPLETE {num_scenes}-scene story with a beginning, middle, climax, and emotional ending in strict JSON format.

CRITICAL PRODUCTION RULES:
1. COMPLETE NARRATIVE ARC: Scene 1 = Atmospheric Hook; Middle Scenes = Conflict & Dialogue; Second-to-Last Scene = Climax/Turning Point; FINAL Scene ({num_scenes}) = Full Emotional Resolution & Payoff (never cut off before the ending).
2. STRICT STYLE, WEATHER & ERA LOCK: Define 'style_bible' (exact art style, lighting, weather, time of day, color grade) and 'characters' dictionary (exact age, face, hair, and fixed outfit). Every scene's 'background_prompt', 'character_action_prompt', and 'video_motion_prompt' MUST repeat the exact same art style, weather/time-of-day, and character clothing so zero shots shift style or lighting.
3. CHARACTER-FIRST FRAMING: Whenever 'speaker' is a named character (not Narrator), set 'shot_type' to 'dialogue_closeup' and frame that exact character clearly in the foreground speaking with emotion—never an empty room.
4. CLEAN DIALOGUE & AUDIO SFX: Write concise dialogue (max 15 words, no speaker brackets) with 'emotion' ('excited', 'dramatic', 'whisper', 'cheerful', 'urgent', 'calm'), 'gender' ('male' or 'female'), and 'sfx_mood' ('storm_ocean', 'wind_howl', 'fire_crackle', 'city_traffic', 'suspense_drone', 'calm_breeze').

Return ONLY valid JSON matching this exact schema:
{{
  "title": "Catchy project title",
  "style_bible": "Exact art medium, lighting, weather, time of day, and color palette ({style})",
  "aspect_ratio": "{aspect_ratio}",
  "characters": {{
    "CharacterName": "Exact age, facial features, hair, and fixed outfit description"
  }},
  "scenes": [
    {{
      "scene_number": 1,
      "shot_type": "dialogue_closeup | action_wide",
      "speaker": "CharacterName or Narrator",
      "gender": "male",
      "emotion": "dramatic",
      "sfx_mood": "storm_ocean",
      "dialogue": "Short spoken line without brackets.",
      "background_prompt": "Full-frame environment prompt matching style_bible, weather, and time of day, no people",
      "character_action_prompt": "Medium close-up of CharacterName with exact age, face, and outfit from characters dict, matching style_bible",
      "video_motion_prompt": "Character-first scene prompt repeating exact art style, weather/lighting, character outfit, and physical movement",
      "action_type": "gesture_talk | walk_right | walk_left | run | jump | camera_pan"
    }}
  ]
}}
"""

    prompt = f"Create a complete {num_scenes}-scene production script in '{style}' style ({aspect_ratio}) with a full beginning, climax, and ending based on this idea:\n\n{idea}"

    models_to_try = ["gemini-3.5-flash-lite", "gemini-2.5-flash-lite", "gemini-3.5-flash"]
    response = None
    last_error = None

    for model_name in models_to_try:
        for _ in range(2):
            try:
                response = client.models.generate_content(
                    model=model_name,
                    contents=prompt,
                    config=types.GenerateContentConfig(
                        system_instruction=system_instruction,
                        temperature=0.6,
                        response_mime_type="application/json",
                    ),
                )
                if response and response.text:
                    break
            except Exception as e:
                last_error = e
                time.sleep(2)
        if response and response.text:
            break

    if not response or not response.text:
        raise RuntimeError(f"All free Gemini models are temporarily busy. Last error: {last_error}")

    raw_text = response.text.strip()
    raw_text = re.sub(r"^```json\s*|\s*```$", "", raw_text, flags=re.MULTILINE).strip()

    script_data = json.loads(raw_text)
    if not isinstance(script_data, dict):
        raise ValueError("AI returned unexpected format instead of a JSON object.")

    return script_data
