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
You are a Master Film Director and Visual Continuity Supervisor.
Convert the user's idea into a COMPLETE {num_scenes}-scene production JSON with strict scene-by-scene visual accuracy.

MANDATORY PRODUCTION RULES:
1. IMMUTABLE ART STYLE & ANATOMY LOCK:
   - Define 'global_style_constant' with ONE locked rendering style, lens, and color palette ({style}).
   - Define 'characters' with exact age, facial structure, EXACT FIXED HAIR LENGTH/STYLE (e.g., "short cropped white hair", "chin-length dark hair tucked inside a burgundy beret"), and fixed outfit. Never let hair length or clothing change.
2. STRICT NARRATOR vs. CHARACTER SHOT ROUTING:
   - If 'active_speaker' == "Narrator": set 'shot_category' to "EVENT_ENVIRONMENT". Describe the exact physical event, landmark, weather, and action happening in the world (e.g., a bright crimson flare piercing thick midnight fog over dark waves)—DO NOT generate a smiling close-up portrait.
   - If 'active_speaker' is a named character: set 'shot_category' to "DIALOGUE_ACTING". Frame them in a consistent 'chest-up medium close-up' inside their specific indoor/outdoor location, speaking with authentic emotion (never smiling during a crisis).
3. UNIQUE LOCATION PER SCENE:
   - Every scene MUST define a distinct 'location_setting' (e.g., "winding stone lighthouse staircase", "warm lantern-lit lighthouse watchroom", "rain-lashed coastal pier") so backgrounds never repeat.
4. COMPLETE STORY ARC: Setup -> Rising Tension -> Climax Event -> Full Emotional Resolution on Scene {num_scenes}.

Return ONLY valid JSON:
{{
  "title": "Project Title",
  "global_style_constant": "One locked rendering style, lighting, lens, and palette ({style})",
  "color_grade": "cold_midnight_storm | warm_golden_drama | vibrant_pixar | teal_amber_cinema",
  "aspect_ratio": "{aspect_ratio}",
  "characters": {{
    "CharacterName": "Exact age, face, FIXED HAIR LENGTH/CUT, and fixed outfit"
  }},
  "scenes": [
    {{
      "scene_number": 1,
      "shot_category": "EVENT_ENVIRONMENT | DIALOGUE_ACTING",
      "active_speaker": "CharacterName or Narrator",
      "on_screen_subject": "CharacterName or EventSubject",
      "location_setting": "Specific unique location for this beat",
      "setting_type": "INDOOR_INTERIOR | OUTDOOR_EXTERIOR",
      "weather_state": "THICK_MIDNIGHT_FOG | DRIVING_RAIN_STORM | WARM_LANTERN_INTERIOR",
      "gender": "male",
      "emotion": "dramatic",
      "post_pause": 0.4,
      "sfx_mood": "storm_ocean | wind_howl | fire_crackle | footsteps_stairs | suspense_drone",
      "beat_sfx": "thunderclap | ship_horn | door_creak | flare_whoosh | none",
      "environment_fx": "storm_rain | ocean_spray | fire_embers | none",
      "dialogue": "Clean spoken line without brackets.",
      "visual_anchors": "Exact colors, weather, lighting, and action matching the dialogue",
      "video_motion_prompt": "Full-frame unified scene description with exact location, lighting, and action"
    }}
  ]
}}
"""

    prompt = f"Create a complete {num_scenes}-scene production script in '{style}' style ({aspect_ratio}) with unique locations per scene, locked hair/anatomy, and strict narrator-event vs character-dialogue routing:\n\n{idea}"

    models_to_try = ("gemini-3.5-flash-lite", "gemini-2.5-flash-lite", "gemini-3.5-flash")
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
                        temperature=0.45,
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
