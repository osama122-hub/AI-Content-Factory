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
    num_scenes: int = 6,
    api_key: str = None,
) -> dict:
    key = api_key or os.environ.get("GEMINI_API_KEY")
    if not key:
        raise ValueError("Missing Gemini API Key. Provide it in the sidebar.")

    client = genai.Client(api_key=key)

    system_instruction = f"""
You are a Hollywood Film Director & Editor.
Break the user's idea into a fast-paced {num_scenes}-shot cinema sequence (3 to 4 seconds per shot—NEVER 13-second static holds).

STRICT CINEMA RULES:
1. CUT LIKE A FILM EDITOR (3-4s SHOTS):
   - Keep every single 'dialogue' line between 6 and 11 words maximum so each shot lasts 3 to 4 seconds.
   - Alternate shot framing across cuts: Wide Establishing -> Medium Action -> Talking Close-Up -> Event/Climax -> Reaction Resolution.
2. ONE PERSISTENT CHARACTER IDENTITY:
   - Define 'characters' with exact numeric age, facial structure, fixed hair cut, and fixed outfit (e.g., "65-year-old weathered man with short white hair, full white beard, wearing a dark navy wool sweater").
   - Define 'character_genders' strictly as "male" or "female".
3. SHOW EVERY KEY PLOT BEAT VISUALLY:
   - If the dialogue mentions climbing stairs, show the character climbing indoor spiral stone stairs.
   - If the dialogue mentions a red flare in fog, show a bright red flare streaking through thick black midnight fog.
   - If the dialogue mentions a boat arriving, show a weathered wooden fishing boat emerging through the fog.
   - NEVER substitute a generic portrait or lighthouse when an action or event is described.
4. SHOT ROUTING:
   - 'shot_mode': Use "DIALOGUE_TALKING" ONLY when a named character is speaking in a chest-up close-up. Use "ACTION_I2V" for physical movement, climbing, boats, flares, and wide establishing shots.

Return ONLY valid JSON:
{{
  "title": "Project Title",
  "style_prefix": "Single locked visual medium, lens, and color palette ({style})",
  "lighting_lock": "Immutable time of day, weather, and lighting across ALL shots",
  "color_grade": "cold_midnight_storm | warm_golden_drama | vibrant_pixar | teal_amber_cinema",
  "aspect_ratio": "{aspect_ratio}",
  "characters": {{
    "CharacterName": "Exact numeric age, face, fixed hair cut, and fixed outfit"
  }},
  "character_genders": {{
    "CharacterName": "male or female"
  }},
  "scenes": [
    {{
      "scene_number": 1,
      "shot_mode": "ACTION_I2V | DIALOGUE_TALKING",
      "active_speaker": "Narrator or CharacterName",
      "on_screen_subject": "CharacterName or PlotObject",
      "location_setting": "Exact interior or exterior location",
      "setting_type": "INDOOR_INTERIOR | OUTDOOR_EXTERIOR",
      "required_color_cue": "crimson_red_sky | none",
      "gender": "male",
      "emotion": "dramatic",
      "post_pause": 0.25,
      "sfx_mood": "storm_ocean | wind_howl | footsteps_stairs | suspense_drone",
      "beat_sfx": "thunderclap | ship_horn | flare_whoosh | none",
      "dialogue": "Punchy 6-11 word line for a 3-4 second cut.",
      "visual_beat_prompt": "Exact literal depiction of the plot action/event happening right now"
    }}
  ]
}}
"""

    prompt = f"Create a {num_scenes}-shot cinema sequence (6-11 words per shot for fast 3-4s cuts) in '{style}' style ({aspect_ratio}) showing every plot beat literally:\n\n{idea}"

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
        raise ValueError("Invalid JSON returned by script engine.")
    return script_data

