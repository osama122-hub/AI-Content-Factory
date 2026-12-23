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
Convert the user's idea into a COMPLETE {num_scenes}-scene production JSON with strict gender, weather, and timeline continuity.

MANDATORY PRODUCTION RULES:
1. IMMUTABLE GLOBAL STYLE & WEATHER/TIME LOCK:
   - Define 'global_style_constant' (one locked rendering style, lens, and palette for {style}).
   - Define 'global_weather_time_lock' (one locked time of day, weather, and sky lighting across the ENTIRE story, including the final scene—e.g., "dark rain-drenched midnight storm, pitch-black sky, cold blue stormlight and warm amber lantern glow"). NEVER switch from midnight storm to sunny daytime in the finale.
2. STRICT CHARACTER & GENDER LOCK:
   - Define 'characters' with exact age, facial features, FIXED HAIR LENGTH/CUT, and fixed outfit.
   - Define 'character_genders' mapping every character name strictly to "male" or "female".
   - Every scene's 'gender' MUST match 'character_genders[active_speaker]'.
3. STRICT NARRATOR vs. CHARACTER SHOT ROUTING:
   - If 'active_speaker' == "Narrator": set 'shot_category' to "EVENT_ENVIRONMENT" and describe the physical event/landmark in the world (no talking-head portrait).
   - If 'active_speaker' is a named character: set 'shot_category' to "DIALOGUE_ACTING", set 'on_screen_subject' to that exact speaking character, and frame them in a 'chest-up medium close-up' facing slightly toward camera so facial acting and lip-sync are clearly visible.
4. COMPLETE STORY ARC: Setup -> Rising Tension -> Climax Event -> Emotional Resolution (still inside 'global_weather_time_lock') on Scene {num_scenes}.

Return ONLY valid JSON:
{{
  "title": "Project Title",
  "global_style_constant": "One locked rendering style, lens, and palette ({style})",
  "global_weather_time_lock": "Exact time of day, weather, and sky lighting locked across ALL scenes",
  "color_grade": "cold_midnight_storm | warm_golden_drama | vibrant_pixar | teal_amber_cinema",
  "aspect_ratio": "{aspect_ratio}",
  "characters": {{
    "CharacterName": "Exact age, face, FIXED HAIR LENGTH/CUT, and fixed outfit"
  }},
  "character_genders": {{
    "CharacterName": "male or female"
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

    prompt = f"Create a complete {num_scenes}-scene production script in '{style}' style ({aspect_ratio}) keeping the exact same time-of-day and weather from Scene 1 through Scene {num_scenes}:\n\n{idea}"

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
                        temperature=0.4,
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
