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
Convert the user's idea into a COMPLETE {num_scenes}-scene production JSON with strict continuity and zero visual contradictions.

MANDATORY PRODUCTION RULES:
1. IMMUTABLE ART STYLE & CHARACTER AGE LOCK:
   - Define 'global_style_constant' with ONE fixed medium, lens, lighting, and color grade ({style}). Never mix anime with live-action.
   - Define 'characters' with exact numeric age, facial features, hair, and fixed outfit (e.g., "62-year-old weathered man with white beard, deep wrinkles, wearing a dark navy wool fisherman sweater"). Ensure visual age matches voice gender/age.
2. ZERO INANIMATE OBJECT CUTAWAYS:
   - Every single scene MUST feature a named character ('on_screen_subject') visibly acting in the frame.
   - NEVER generate empty rooms, still-life objects (pitchers, tables, cups), or empty landscapes during dialogue or narration.
3. STRICT INDOOR vs. OUTDOOR & WEATHER LOCK:
   - Set 'setting_type' to either 'INDOOR_INTERIOR' or 'OUTDOOR_EXTERIOR'.
   - Set 'weather_state' to 'THICK_MIDNIGHT_FOG' | 'DRIVING_RAIN_STORM' | 'WARM_LANTERN_INTERIOR' | 'CLEAR_DAYLIGHT'.
   - If 'INDOOR_INTERIOR', the scene MUST take place inside walls/stairs/rooms (never ocean waves or open sky).
   - If 'THICK_MIDNIGHT_FOG', the sky/air MUST be dense pitch-black fog (never clear stars or golden sunset).
4. COMPLETE 4-BEAT STORY ARC: Setup -> Rising Tension -> Climax -> Full Emotional Resolution on Scene {num_scenes}.

Return ONLY valid JSON:
{{
  "title": "Project Title",
  "global_style_constant": "One locked medium, lens, lighting, and palette ({style})",
  "color_grade": "cold_midnight_storm | warm_golden_drama | vibrant_pixar | teal_amber_cinema",
  "aspect_ratio": "{aspect_ratio}",
  "characters": {{
    "CharacterName": "Exact numeric age, facial features, hair, and fixed outfit"
  }},
  "scenes": [
    {{
      "scene_number": 1,
      "active_speaker": "CharacterName or Narrator",
      "on_screen_subject": "CharacterName",
      "camera_angle": "medium_closeup | waist_up_shot | over_shoulder_reaction",
      "setting_type": "INDOOR_INTERIOR | OUTDOOR_EXTERIOR",
      "weather_state": "THICK_MIDNIGHT_FOG | DRIVING_RAIN_STORM | WARM_LANTERN_INTERIOR",
      "visual_reveal_stage": "setup_atmosphere | rising_tension | climax_reveal | emotional_resolution",
      "gender": "male",
      "emotion": "dramatic",
      "post_pause": 0.4,
      "sfx_mood": "storm_ocean | wind_howl | fire_crackle | footsteps_stairs | suspense_drone",
      "beat_sfx": "thunderclap | ship_horn | door_creak | flare_whoosh | none",
      "environment_fx": "storm_rain | ocean_spray | fire_embers | none",
      "dialogue": "Clean spoken line without brackets.",
      "visual_anchors": "Exact physical setting, action, and lighting matching setting_type and weather_state",
      "video_motion_prompt": "Active physical character acting in foreground + exact setting + exact outfit"
    }}
  ]
}}
"""

    prompt = f"Create a complete {num_scenes}-scene production script in '{style}' style ({aspect_ratio}) with strict character consistency, indoor/outdoor accuracy, and a complete emotional ending:\n\n{idea}"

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
