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
You are a Master Film Director and Technical Showrunner.
Convert the user's idea into a COMPLETE {num_scenes}-scene production JSON with strict visual-to-audio binding.

MANDATORY RULES:
1. IMMUTABLE GLOBAL STYLE: Define 'global_style_constant' (one exact rendering medium, lens, lighting, weather, and color palette for {style}) and 'characters' (exact age, face, hair, and fixed outfit).
2. HARD SPEAKER-TO-VISUAL BINDING: Every scene MUST explicitly specify:
   - 'active_speaker': exact character name or 'Narrator'
   - 'on_screen_subject': who is visibly in the frame (if active_speaker is a character, on_screen_subject MUST be that exact character)
   - 'camera_angle': 'medium_closeup' | 'waist_up_two_shot' | 'wide_establishing' | 'over_shoulder'
   - 'visual_reveal_stage': 'setup_atmosphere' | 'rising_tension' | 'climax_reveal' | 'emotional_resolution' (NEVER show the climax object/arrival before 'climax_reveal')
3. VARIABLE PACING & SOUND DESIGN: Specify 'pre_pause' (0.15 to 0.5s), 'post_pause' (0.25 to 0.9s), 'sfx_mood' ('storm_ocean' | 'wind_howl' | 'fire_crackle' | 'city_traffic' | 'suspense_drone' | 'calm_breeze'), 'beat_sfx' ('thunderclap' | 'ship_horn' | 'flare_whoosh' | 'heartbeat_thump' | 'none'), and 'environment_fx' ('storm_rain' | 'ocean_spray' | 'fire_embers' | 'none').
4. NO SPOILERS & NO BRACKETS: Dialogue must be clean spoken text without [Speaker] brackets.

Return ONLY valid JSON:
{{
  "title": "Project Title",
  "global_style_constant": "Locked art medium, lighting, weather, lens, palette ({style})",
  "color_grade": "cold_midnight_storm | warm_golden_drama | vibrant_pixar | teal_amber_cinema",
  "aspect_ratio": "{aspect_ratio}",
  "characters": {{
    "CharacterName": "Exact age, face, hair, and fixed outfit"
  }},
  "scenes": [
    {{
      "scene_number": 1,
      "active_speaker": "CharacterName or Narrator",
      "on_screen_subject": "CharacterName",
      "camera_angle": "medium_closeup",
      "visual_reveal_stage": "setup_atmosphere",
      "gender": "male",
      "emotion": "dramatic",
      "pre_pause": 0.25,
      "post_pause": 0.45,
      "sfx_mood": "storm_ocean",
      "beat_sfx": "thunderclap",
      "environment_fx": "storm_rain",
      "dialogue": "Clean spoken line.",
      "visual_anchors": "Exact colors, weather, lighting, and props visible right now",
      "negative_prompt": "Conflicting weather, wrong era, premature spoiler elements, watermark, text, blurry",
      "character_action_prompt": "Exact camera_angle shot of on_screen_subject performing active physical gesture",
      "video_motion_prompt": "Active physical character movement + visual_anchors + exact outfit"
    }}
  ]
}}
"""

    prompt = f"Create a complete {num_scenes}-scene production script in '{style}' style ({aspect_ratio}) with a full arc from setup to emotional resolution:\n\n{idea}"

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
                        temperature=0.5,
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
        raise RuntimeError(f"All free Gemini models are busy. Last error: {last_error}")

    raw_text = re.sub(r"^```json\s*|\s*```$", "", response.text.strip(), flags=re.MULTILINE).strip()
    script_data = json.loads(raw_text)
    if not isinstance(script_data, dict):
        raise ValueError("Invalid JSON structure returned by script engine.")
    return script_data
