import json
import os
import re
from google import genai
from google.genai import types


def generate_production_script(
    idea: str,
    style: str = "Cinematic 3D Animation",
    aspect_ratio: str = "16:9",
    num_scenes: int = 5,
    api_key: str = None,
) -> dict:
    """
    Takes a short concept and produces a structured JSON movie/ad script
    with locked character/background descriptions and real action/motion prompts.
    """
    key = api_key or os.environ.get("GEMINI_API_KEY")
    if not key:
        raise ValueError("Missing Gemini API Key. Provide it in the UI or GEMINI_API_KEY environment variable.")

    client = genai.Client(api_key=key)

    system_instruction = f"""
You are an elite Hollywood/Bollywood Film Director and AI Video Production Architect.
Turn the user's short idea into a complete {num_scenes}-scene video production blueprint in strict JSON format.

CRITICAL PRODUCTION RULES:
1. VISUAL CONSISTENCY: Define a 'style_bible' and 'characters' dictionary first. Every scene's 'background_prompt' and 'video_motion_prompt' MUST explicitly include the exact visual style ({style}) and exact character clothing/appearance details so nothing changes between shots.
2. REAL VIDEO MOTION ONLY: Never write static photo descriptions. Every scene MUST describe continuous physical movement—characters walking, running, gesturing, turning, hair/clothes moving in wind, vehicles passing, particles flying, and dynamic camera tracking shots.
3. NATURAL DIALOGUE & EMOTION: Write natural, human-sounding dialogue or punchy narration (1-2 short sentences per scene, max 20 words) tagged with an emotion ('excited', 'dramatic', 'whisper', 'cheerful', 'urgent', 'calm') and gender ('male' or 'female').
4. LAYERED SEPARATION: Provide a 'background_prompt' (environment only, no people) AND a 'character_action_prompt' (the main subject performing the action) so both GPU video models and 2D multi-layer motion engines can render true movement.

Return ONLY valid JSON matching this exact schema:
{{
  "title": "Catchy project title",
  "style_bible": "Detailed art style, lighting, color palette, and lens look ({style})",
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
        for attempt in range(2):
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


if __name__ == "__main__":
    # Quick standalone test (set GEMINI_API_KEY in terminal before running)
    sample = generate_production_script(
        idea="A street food chef in Lahore invents a glowing spicy burger that makes people float in the air.",
        style="Vibrant 3D Pixar-style animation",
        num_scenes=3,
    )
    print(json.dumps(sample, indent=2))
