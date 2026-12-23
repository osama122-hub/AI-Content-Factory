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
Turn the user's short idea into a complete {num_scenes}-scene video production blueprint in strict JSON format.

CRITICAL PRODUCTION RULES:
1. VISUAL & ERA CONSISTENCY: Define a strict 'style_bible' (exact era, lighting, lens, color grade) and 'characters' dictionary first (exact age, facial features, hair, and fixed outfit). Every scene's prompts MUST explicitly repeat the exact character clothing, age, and era details so nothing shifts between shots.
2. CHARACTER-FIRST REAL MOTION: Whenever 'speaker' is a named character (not Narrator), 'shot_type' MUST be 'dialogue_closeup' and 'video_motion_prompt' MUST begin with a clear medium close-up or waist-up framing of that exact character in the foreground looking toward camera/scene partner, actively speaking with expressive facial emotion, blinking, and gesturing—never an empty landscape or distant silhouette.
3. ACTION & ESTABLISHING SHOTS: When 'speaker' is 'Narrator' or a wide movement beat is needed, set 'shot_type' to 'action_wide' and describe the named character physically moving through the environment (walking, climbing, running, turning).
4. NATURAL DIALOGUE & AUDIO SFX: Write concise, punchy dialogue (1-2 short sentences, max 16 words) with 'emotion' ('excited', 'dramatic', 'whisper', 'cheerful', 'urgent', 'calm'), 'gender' ('male' or 'female'), and 'sfx_mood' ('storm_ocean', 'wind_howl', 'fire_crackle', 'city_traffic', 'suspense_drone', 'calm_breeze').

Return ONLY valid JSON matching this exact schema:
{{
  "title": "Catchy project title",
  "style_bible": "Detailed art style, exact historical/modern era, lighting, color palette ({style})",
  "aspect_ratio": "{aspect_ratio}",
  "characters": {{
    "CharacterName": "Exact age, face, hair, and fixed outfit description"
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
      "background_prompt": "Environment-only prompt matching style_bible and exact era, no people",
      "character_action_prompt": "Medium close-up portrait of CharacterName with exact face, age, and outfit from characters dict, matching style_bible",
      "video_motion_prompt": "Character-first prompt with exact age, outfit, facial expression, physical movement, and setting",
      "action_type": "gesture_talk | walk_right | walk_left | run | jump | camera_pan"
    }}
  ]
}}
"""

    prompt = f"Create a {num_scenes}-scene production script in '{style}' style ({aspect_ratio}) based on this idea:\n\n{idea}"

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
                        temperature=0.65,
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
