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

CRITICAL RULES:
1. VISUAL CONSISTENCY: Define 'style_bible' and 'characters' first. Every scene's 'background_prompt' and 'video_motion_prompt' MUST include the exact visual style ({style}) and exact character clothing/appearance details.
2. REAL VIDEO MOTION ONLY: Never write static photo descriptions. Every scene MUST describe continuous physical movement—characters walking, running, gesturing, turning, hair/clothes moving, and dynamic camera tracking shots.
3. NATURAL DIALOGUE & EMOTION: Write natural, human-sounding dialogue or punchy narration (1-2 short sentences per scene, max 20 words) tagged with an emotion ('excited', 'dramatic', 'whisper', 'cheerful', 'urgent', 'calm') and gender ('male' or 'female').
4. LAYERED SEPARATION: Provide a 'background_prompt' (environment only, no people) AND a 'character_action_prompt' (the main subject performing the action).

Return ONLY valid JSON matching this exact schema:
{{
  "title": "Catchy project title",
  "style_bible": "Detailed art style, lighting, color palette ({style})",
  "aspect_ratio": "{aspect_ratio}",
  "characters": {{
    "CharacterName": "Exact age, face, hair, and outfit description"
  }},
  "scenes": [
    {{
      "scene_number": 1,
      "speaker": "CharacterName or Narrator",
      "gender": "male",
      "emotion": "excited",
      "dialogue": "Spoken line for this scene.",
      "background_prompt": "Environment-only prompt with no people, matching style_bible",
      "character_action_prompt": "Full character appearance + physical action pose, matching style_bible",
      "video_motion_prompt": "Full video generation prompt describing continuous movement, character action, and camera motion",
      "action_type": "walk_right | walk_left | jump | gesture_talk | run | camera_pan"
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
                        temperature=0.7,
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
