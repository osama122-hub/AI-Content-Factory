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
    num_scenes: int = 4,
    api_key: str = None,
) -> dict:
    key = api_key or os.environ.get("GEMINI_API_KEY")
    if not key:
        raise ValueError("Missing Gemini API Key. Provide it in the sidebar.")

    client = genai.Client(api_key=key)

    system_instruction = f"""
You are a Master Film Director and Technical Showrunner.
Convert the user's idea into a COMPLETE {num_scenes}-scene production manifest in strict JSON format.

MANDATORY NARRATIVE & CONTINUITY RULES:
1. STRICT BEAT ORDER & ZERO REDUNDANCY:
   - Scene 1: Establishing Narration (introduce the main character, setting, and stakes).
   - Scene 2: Character Dialogue (spoken line by secondary or lead character—DO NOT repeat spoken dialogue inside narration).
   - Scene 3 (Climax): Narrator Event Shot (describe the dramatic turning point/signal—no talking head).
   - Scene 4+ (Resolution): Lead Character Emotional Reaction & Payoff (warm relieved expression, never startled/wide-eyed).
2. PROGRAMMATIC VISUAL BIBLE TOKENS (LLM writes ONLY concise tokens—never rewrite lighting or outfits per scene):
   - 'style_prefix': Locked art style and lens for {style}.
   - 'lighting_lock': Immutable time-of-day, weather, and sky lighting across ALL scenes (e.g., "pitch-black midnight storm, pouring rain, dark ocean, cold blue moonlight and warm amber lantern glow").
   - 'landmark_lock': Singular primary landmark rule (e.g., "single solitary stone lighthouse on rocky cliff, never duplicate lighthouses").
   - 'characters': Map each character name to exact age, face, fixed hair cut, and fixed outfit.
   - 'character_genders': Map each character name strictly to "male" or "female".
3. PER-SCENE ACTION & CRITIC CUES:
   - 'action_verb': ONLY the physical pose, gesture, and facial expression (e.g., "warm tearful smile, relieved eyes, holding brass lantern").
   - 'required_color_cue': "crimson_red_sky" (when a red flare/signal is in the sky), "warm_amber_glow", or "none".
   - 'location_setting': Specific interior or exterior spot ("winding stone stairs", "lantern watchroom", "rain-lashed balcony", "stormy harbor window").

Return ONLY valid JSON:
{{
  "title": "Project Title",
  "style_prefix": "Locked rendering medium, lens, and texture ({style})",
  "lighting_lock": "Immutable time of day, weather, and sky lighting across all scenes",
  "landmark_lock": "Singular landmark constraint",
  "color_grade": "cold_midnight_storm | warm_golden_drama | vibrant_pixar | teal_amber_cinema",
  "aspect_ratio": "{aspect_ratio}",
  "characters": {{
    "CharacterName": "Exact age, face, fixed hair cut, and fixed outfit"
  }},
  "character_genders": {{
    "CharacterName": "male or female"
  }},
  "scenes": [
    {{
      "scene_number": 1,
      "shot_category": "EVENT_ENVIRONMENT | DIALOGUE_ACTING",
      "active_speaker": "Narrator or CharacterName",
      "on_screen_subject": "CharacterName or EventSubject",
      "location_setting": "Specific unique location",
      "setting_type": "INDOOR_INTERIOR | OUTDOOR_EXTERIOR",
      "required_color_cue": "crimson_red_sky | warm_amber_glow | none",
      "gender": "male",
      "emotion": "dramatic",
      "post_pause": 0.45,
      "sfx_mood": "storm_ocean | wind_howl | fire_crackle | footsteps_stairs | suspense_drone",
      "beat_sfx": "thunderclap | ship_horn | door_creak | flare_whoosh | none",
      "environment_fx": "storm_rain | ocean_spray | fire_embers | none",
      "dialogue": "Clean spoken line without brackets or redundant narration.",
      "action_verb": "Concise physical action, focal event, and exact facial emotion"
    }}
  ]
}}
"""

    prompt = f"Create a complete {num_scenes}-scene production manifest in '{style}' style ({aspect_ratio}) following strict beat ordering (Establishing Narration -> Character Dialogue -> Climax Event -> Emotional Resolution) with zero redundant lines:\n\n{idea}"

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
