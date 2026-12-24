import json
import os
import re
import time
import requests
from google import genai
from google.genai import types

CONTENT_BLUEPRINTS = {
    "Brand Commercial / Product Ad": {
        "arc": "Scene 1: Scroll-stopping visual hook -> Scene 2: Relatable everyday problem -> Scene 3: Product/Brand hero entrance in action -> Final Scene: Satisfying result & clear brand payoff.",
        "pacing": "Fast, punchy commercial cuts (6-10 words per shot), energetic and persuasive.",
    },
    "AI Short Film / Cinema Drama": {
        "arc": "Scene 1: Atmospheric establishing shot -> Middle Scenes: Character tension & emotional dialogue -> Second-to-last Scene: Dramatic climax event -> Final Scene: Emotional resolution & payoff.",
        "pacing": "Cinematic dramatic pacing (7-12 words per shot), deep atmosphere and emotional subtext.",
    },
    "3D Pixar / Disney Style Animation": {
        "arc": "Scene 1: Charming character introduction -> Scene 2: Playful obstacle or discovery -> Scene 3: Heartwarming turning point -> Final Scene: Joyful or touching emotional ending.",
        "pacing": "Expressive animated storytelling (7-11 words per shot), rich facial expressions and physical comedy/warmth.",
    },
    "2D Cartoon / Anime Action": {
        "arc": "Scene 1: Dynamic hero pose & threat -> Scene 2: High-speed movement / clash -> Scene 3: Signature power / climax strike -> Final Scene: Victory stance & aftermath.",
        "pacing": "High-energy anime cuts (5-9 words per shot), dramatic camera angles and intense motion.",
    },
    "YouTube / Reels Viral Story": {
        "arc": "Scene 1: Shocking 3-second hook -> Scene 2: Escalating twist -> Scene 3: Peak reveal -> Final Scene: Memorable punchline or takeaway.",
        "pacing": "Ultra-tight social media pacing (6-10 words per shot), zero filler.",
    },
    "Corporate / Tech Explainer": {
        "arc": "Scene 1: Industry challenge -> Scene 2: How the solution works -> Scene 3: Real-world impact -> Final Scene: Confident future vision.",
        "pacing": "Clear, authoritative, and modern (8-12 words per shot).",
    },
}

def _build_director_prompt(idea: str, content_type: str, visual_style: str, language: str, aspect_ratio: str, num_scenes: int) -> tuple[str, str]:
    blueprint = CONTENT_BLUEPRINTS.get(content_type, CONTENT_BLUEPRINTS["AI Short Film / Cinema Drama"])

    system_instruction = f"""
You are a Master Film Director, Commercial Showrunner, and Animation Architect.
Convert the user's idea into a COMPLETE {num_scenes}-scene production manifest in strict JSON format.

CONTENT FORMAT: {content_type}
NARRATIVE ARC: {blueprint['arc']}
PACING RULE: {blueprint['pacing']}
SPOKEN LANGUAGE: {language} (Write 'dialogue' in natural {language}, while keeping all visual/technical prompt fields in clear English).

MANDATORY PRODUCTION RULES:
1. IMMUTABLE GLOBAL LOCKS:
   - 'style_prefix': One locked visual medium, rendering engine, lens, and palette ({visual_style}).
   - 'lighting_lock': Immutable time-of-day, weather, and lighting across ALL scenes so lighting never flips randomly.
   - 'landmark_lock': Singular primary landmark rule (never duplicate buildings or vehicles).
2. PERSISTENT CHARACTER IDENTITY & GENDER LOCK:
   - 'characters': Define each character with exact numeric age, facial features, FIXED HAIR LENGTH/STYLE, and fixed outfit.
   - 'character_genders': Map each character name strictly to "male" or "female".
3. STRICT SHOT ROUTING & VISUAL ACCURACY:
   - Use "DIALOGUE_ACTING" when a named character speaks in a chest-up close-up.
   - Use "EVENT_ENVIRONMENT" when 'Narrator' speaks or when showing wide action, products, vehicles, or plot events.
   - Every visual prompt MUST literally depict the plot action happening in that beat—never substitute generic portraits or repeat spoken lines inside narration.

Return ONLY valid JSON matching this exact schema:
{{
  "title": "Project Title",
  "content_type": "{content_type}",
  "language": "{language}",
  "style_prefix": "Locked rendering medium, lens, and texture ({visual_style})",
  "lighting_lock": "Immutable time of day, weather, and lighting across all scenes",
  "landmark_lock": "Singular landmark constraint",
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
      "shot_mode": "EVENT_ENVIRONMENT | DIALOGUE_ACTING",
      "active_speaker": "Narrator or CharacterName",
      "on_screen_subject": "CharacterName or EventSubject",
      "location_setting": "Specific unique location",
      "setting_type": "INDOOR_INTERIOR | OUTDOOR_EXTERIOR",
      "required_color_cue": "crimson_red_sky | warm_amber_glow | none",
      "gender": "male",
      "emotion": "dramatic | excited | cheerful | urgent | calm | whisper",
      "post_pause": 0.35,
      "sfx_mood": "storm_ocean | wind_howl | fire_crackle | city_traffic | footsteps_stairs | suspense_drone | calm_breeze",
      "beat_sfx": "thunderclap | ship_horn | door_creak | flare_whoosh | heartbeat_thump | none",
      "environment_fx": "storm_rain | ocean_spray | fire_embers | none",
      "dialogue": "Punchy spoken line in {language} without speaker brackets.",
      "action_verb": "Exact physical action, focal object/event, and facial emotion in English"
    }}
  ]
}}
"""
    user_prompt = f"Create a complete {num_scenes}-scene '{content_type}' script in '{visual_style}' style ({aspect_ratio}) in {language} based on this idea:\n\n{idea}"
    return system_instruction, user_prompt

def _clean_and_parse_json(raw_text: str) -> dict:
    cleaned = re.sub(r"^```json\s*|\s*```$", "", raw_text.strip(), flags=re.MULTILINE).strip()
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start != -1 and end != -1:
        cleaned = cleaned[start : end + 1]
    data = json.loads(cleaned)
    if not isinstance(data, dict) or not data.get("scenes"):
        raise ValueError("Returned JSON is missing valid 'scenes' list.")
    return data

def _try_gemini(system_instruction: str, user_prompt: str, api_key: str) -> dict | None:
    if not api_key:
        return None
    client = genai.Client(api_key=api_key)
    for model_name in ("gemini-2.5-flash", "gemini-2.5-flash-lite", "gemini-3.5-flash-lite"):
        for _ in range(2):
            try:
                resp = client.models.generate_content(
                    model=model_name,
                    contents=user_prompt,
                    config=types.GenerateContentConfig(
                        system_instruction=system_instruction,
                        temperature=0.45,
                        response_mime_type="application/json",
                    ),
                )
                if resp and resp.text:
                    return _clean_and_parse_json(resp.text)
            except Exception:
                time.sleep(1.5)
    return None

def _try_groq(system_instruction: str, user_prompt: str, groq_key: str) -> dict | None:
    if not groq_key:
        return None
    url = "https://groq.com"
    headers = {"Authorization": f"Bearer {groq_key}", "Content-Type": "application/json"}
    payload = {
        "model": "llama-3.3-70b-versatile",
        "messages": [
            {"role": "system", "content": system_instruction},
            {"role": "user", "content": user_prompt},
        ],
        "temperature": 0.45,
        "response_format": {"type": "json_object"},
    }
    try:
        resp = requests.post(url, headers=headers, json=payload, timeout=45)
        if resp.status_code == 200:
            content = resp.json()["choices"][0]["message"]["content"]
            return _clean_and_parse_json(content)
    except Exception:
        pass
    return None

def _try_pollinations_text(system_instruction: str, user_prompt: str) -> dict | None:
    """Zero-key free fallback LLM so script generation never fails even if API keys hit rate limits."""
    url = "https://pollinations.ai"
    payload = {
        "messages": [
            {"role": "system", "content": system_instruction},
            {"role": "user", "content": user_prompt},
        ],
        "model": "openai",
        "jsonMode": True,
    }
    try:
        resp = requests.post(url, json=payload, timeout=60)
        if resp.status_code == 200 and resp.text:
            return _clean_and_parse_json(resp.text)
    except Exception:
        pass
    return None

def generate_production_script(
    idea: str,
    style: str = "Vibrant 3D Pixar-style animation",
    content_type: str = "AI Short Film / Cinema Drama",
    language: str = "English",
    aspect_ratio: str = "16:9",
    num_scenes: int = 5,
    api_key: str = None,
    groq_api_key: str = None,
) -> dict:
    g_key = (api_key or os.environ.get("GEMINI_API_KEY") or "").strip()
    q_key = (groq_api_key or os.environ.get("GROQ_API_KEY") or "").strip()

    sys_inst, usr_prompt = _build_director_prompt(idea, content_type, style, language, aspect_ratio, num_scenes)

    # 1. Primary: Google Gemini Free Tier
    script_data = _try_gemini(sys_inst, usr_prompt, g_key)
    if script_data:
        script_data["script_engine_used"] = "Google Gemini"
        return script_data

    # 2. Backup 1: Groq Free Llama-3.3-70B (if key provided)
    script_data = _try_groq(sys_inst, usr_prompt, q_key)
    if script_data:
        script_data["script_engine_used"] = "Groq Llama-3.3-70B"
        return script_data

    # 3. Backup 2: Zero-Key Free Pollinations Text Endpoint
    script_data = _try_pollinations_text(sys_inst, usr_prompt)
    if script_data:
        script_data["script_engine_used"] = "Pollinations Free LLM"
        return script_data

