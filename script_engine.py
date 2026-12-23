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
Turn the user's short idea into a COMPLETE {num_scenes}-scene story with a beginning, rising tension, climax, and full emotional ending in strict JSON format.

CRITICAL PRODUCTION RULES:
1. COMPLETE 4-BEAT STORY ARC: Scene 1 = Atmospheric Hook; Middle Scenes = Conflict & Dialogue; Scene {num_scenes - 1} = Climax; FINAL Scene ({num_scenes}) = Full Emotional Resolution & Payoff (never cut off before the ending).
2. UNIFORM MASTER STYLE PREFIX: Define 'master_style_prefix' (one locked rendering medium, lighting setup, lens, and color palette for {style}) and 'color_grade' ('teal_amber_cinema' | 'warm_golden_drama' | 'cold_midnight_storm' | 'vibrant_pixar').
3. SCRIPT-TO-VISUAL SYNC & NEGATIVE PROMPTS: For every scene, extract exact colors, weather, time of day, and landmarks from the dialogue into 'visual_anchors', and list conflicting elements in 'negative_prompt' (e.g., if dialogue mentions 'midnight red flare', negative_prompt MUST forbid 'sunny sky, golden sunset, daytime, blue sky').
4. CHARACTER-FIRST ACTIVE MOTION: Whenever 'speaker' is a named character, set 'shot_type' to 'dialogue_closeup' and describe active physical acting (leaning forward, gripping lantern, turning head, speaking urgently)—never static poses or empty rooms.
5. ENVIRONMENT FX & REACTIVE BEAT SFX: Choose 'environment_fx' ('storm_rain' | 'ocean_spray' | 'fire_embers' | 'dust_motes' | 'none' for clean interiors) and a one-shot 'beat_sfx' ('thunderclap' | 'ship_horn' | 'door_creak' | 'flare_whoosh' | 'heartbeat_thump' | 'none').

Return ONLY valid JSON matching this exact schema:
{{
  "title": "Catchy project title",
  "master_style_prefix": "Locked medium, lighting, lens, and palette ({style})",
  "color_grade": "cold_midnight_storm",
  "aspect_ratio": "{aspect_ratio}",
  "characters": {{
    "CharacterName": "Exact age, facial features, hair, and fixed outfit"
  }},
  "scenes": [
    {{
      "scene_number": 1,
      "shot_type": "dialogue_closeup | action_wide",
      "speaker": "CharacterName or Narrator",
      "gender": "male",
      "emotion": "dramatic",
      "sfx_mood": "storm_ocean",
      "beat_sfx": "thunderclap",
      "environment_fx": "storm_rain",
      "dialogue": "Short spoken line without brackets.",
      "visual_anchors": "Exact colors, weather, lighting, and landmarks matching dialogue",
      "negative_prompt": "Conflicting weather, wrong time of day, wrong art style, watermark, text, blurry",
      "character_action_prompt": "Medium close-up of CharacterName with exact face, age, and outfit performing active gesture",
      "video_motion_prompt": "Active physical character movement + visual_anchors + exact outfit",
      "action_type": "gesture_talk | walk_right | walk_left | run | jump | camera_pan"
    }}
  ]
}}
"""

    prompt = f"Create a complete {num_scenes}-scene production script in '{style}' style ({aspect_ratio}) with a full beginning, climax, and emotional ending based on this idea:\n\n{idea}"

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
                        temperature=0.55,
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
