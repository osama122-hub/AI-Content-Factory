import json
import os
import re
import time
import requests
from google import genai
from google.genai import types

CONTENT_BLUEPRINTS = {
    "Brand Commercial / Product Ad": {
        "arc": "Act 1: Relatable craving/problem -> Act 2: Hero brand/product preparation & journey -> Act 3: Dramatic obstacle overcome -> Act 4: First bite/use sensory payoff & memorable brand tagline.",
        "pacing": "Energetic commercial storytelling with vivid sensory visuals and punchy dialogue.",
    },
    "AI Short Film / Cinema Drama": {
        "arc": "Act 1 (Setup): Establish world, atmosphere, and protagonist's core promise -> Act 2 (Confrontation): Introduce secondary character, emotional conflict, and rising stakes -> Act 3 (Climax): High-tension turning point -> Act 4 (Resolution): Emotional payoff and lasting final image.",
        "pacing": "Rich cinematic storytelling with natural back-and-forth character dialogue, reaction shots, and dramatic progression.",
    },
    "3D Pixar / Disney Style Animation": {
        "arc": "Act 1: Charming character & whimsical world -> Act 2: Inciting mishap or discovery -> Act 3: Escalating comedic/heartwarming chaos -> Act 4: Clever teamwork save & joyful ending.",
        "pacing": "Expressive character acting, visual humor, warm dialogue exchanges, and vivid world-building.",
    },
    "2D Cartoon / Anime Action": {
        "arc": "Act 1: Calm before the storm & rival/threat arrival -> Act 2: First clash & tactical setback -> Act 3: Awakening / signature power unleash -> Act 4: Decisive strike & victorious aftermath.",
        "pacing": "High-energy anime pacing with intense character declarations, dramatic angles, and dynamic movement.",
    },
    "YouTube / Reels Viral Story": {
        "arc": "Act 1: Immediate 3-second hook -> Act 2: Escalating mystery or challenge -> Act 3: Unexpected plot twist -> Act 4: High-impact payoff.",
        "pacing": "Fast, gripping narrative momentum with zero wasted beats.",
    },
    "Corporate / Tech Explainer": {
        "arc": "Act 1: Real-world industry pain point -> Act 2: Introducing the breakthrough technology -> Act 3: Step-by-step live demonstration -> Act 4: Measurable results & future vision.",
        "pacing": "Clear, authoritative, and visually engaging.",
    },
}

def _build_director_prompt(idea: str, content_type: str, visual_style: str, language: str, aspect_ratio: str, num_scenes: int) -> tuple[str, str]:
    blueprint = CONTENT_BLUEPRINTS.get(content_type, CONTENT_BLUEPRINTS["AI Short Film / Cinema Drama"])

    system_instruction = f"""
You are an Academy Award-winning Screenwriter, Film Director, and Animation Showrunner.
Your primary job is to EXPAND the user's short seed idea into a rich, fully fleshed-out {num_scenes}-scene screenplay with genuine story progression, character interactions, tension, turning points, and a deeply satisfying ending.

CONTENT FORMAT: {content_type}
MULTI-ACT STRUCTURE: {blueprint['arc']}
STORYTELLING STYLE: {blueprint['pacing']}
SPOKEN LANGUAGE: {language} (Write 'dialogue' in natural, expressive {language}, while keeping all visual/technical prompt fields in clear English).

MANDATORY EXPANSION & CONTINUITY RULES:
1. EXPAND THE STORY (DO NOT SUMMARIZE): Never rush the plot in 3 lines. Invent rich, logical micro-beats, obstacles, character conversations, and visual details so all {num_scenes} scenes build a complete narrative arc from beginning to end.
2. NATURAL SPOKEN DIALOGUE: Write vivid, natural lines (10 to 18 words per scene) alternating between Narrator exposition and active character conversations. Never repeat spoken character lines in narration.
3. IMMUTABLE GLOBAL LOCKS:
   - 'style_prefix': One locked visual medium, rendering engine, lens, and palette ({visual_style}).
   - 'lighting_lock': Immutable time-of-day, weather, and lighting across ALL scenes.
   - 'landmark_lock': Singular primary landmark rule (never duplicate buildings or vehicles).
4. PERSISTENT CHARACTER IDENTITY & GENDER LOCK:
   - 'characters': Define each character with exact numeric age, facial features, FIXED HAIR LENGTH/STYLE, and fixed outfit.
   - 'character_genders': Map each character name strictly to "male" or "female".
5. SHOT ROUTING:
   - Use "DIALOGUE_ACTING" when a named character speaks in a chest-up close-up.
   - Use "EVENT_ENVIRONMENT" when 'Narrator' speaks or when showing wide action, vehicles, products, or plot events.

Return ONLY valid JSON matching this exact schema:
{{
  "title": "Compelling Story Title",
  "synopsis": "2-sentence summary of the expanded story arc",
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
      "dialogue": "Expressive 10-18 word spoken line in {language}.",
      "action_verb": "Exact physical action, focal object/event, and facial emotion in English"
    }}
  ]
}}
"""
    user_prompt = f"Expand this seed concept into a full, richly detailed {num_scenes}-scene '{content_type}' screenplay in '{visual_style}' style ({aspect_ratio}) in {language}. Make sure the story develops step-by-step across all {num_scenes} scenes with a strong climax and complete ending:\n\n{idea}"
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

def _try_gemini(system_instruction: str, user_prompt: str, api_key: str) -> tuple[dict | None, str]:
    if not api_key:
        return None, "No Gemini key provided"
    client = genai.Client(api_key=api_key)
    last_err = ""
    for model_name in ("gemini-2.5-flash", "gemini-2.5-flash-lite", "gemini-3.5-flash-lite"):
        for _ in range(2):
            try:
                resp = client.models.generate_content(
                    model=model_name,
                    contents=user_prompt,
                    config=types.GenerateContentConfig(
                        system_instruction=system_instruction,
                        temperature=0.65,
                        max_output_tokens=8192,
                        response_mime_type="application/json",
                    ),
                )
                if resp and resp.text:
                    return _clean_and_parse_json(resp.text), ""
            except Exception as e:
                last_err = f"{model_name}: {e}"
                time.sleep(1.5)
    return None, last_err

def _try_groq(system_instruction: str, user_prompt: str, groq_key: str) -> tuple[dict | None, str]:
    if not groq_key:
        return None, "No Groq key provided"
    url = "https://" + "api." + "groq.com" + "/openai/v1/chat/completions"
    headers = {"Authorization": f"Bearer {groq_key}", "Content-Type": "application/json"}
    payload = {
        "model": "llama-3.3-70b-versatile",
        "messages": [
            {"role": "system", "content": system_instruction},
            {"role": "user", "content": user_prompt},
        ],
        "temperature": 0.65,
        "max_tokens": 6000,
        "response_format": {"type": "json_object"},
    }
    try:
        resp = requests.post(url, headers=headers, json=payload, timeout=55)
        if resp.status_code == 200:
            content = resp.json()["choices"][0]["message"]["content"]
            return _clean_and_parse_json(content), ""
        return None, f"Groq HTTP {resp.status_code}: {resp.text[:140]}"
    except Exception as e:
        return None, f"Groq error: {e}"

def _try_pollinations_text(system_instruction: str, user_prompt: str) -> tuple[dict | None, str]:
    url = "https://" + "text." + "pollinations.ai/"
    payload = {
        "messages": [
            {"role": "system", "content": system_instruction},
            {"role": "user", "content": user_prompt},
        ],
        "model": "openai",
        "jsonMode": True,
    }
    try:
        resp = requests.post(url, json=payload, timeout=65)
        if resp.status_code == 200 and resp.text:
            return _clean_and_parse_json(resp.text), ""
        return None, f"Pollinations HTTP {resp.status_code}"
    except Exception as e:
        return None, f"Pollinations error: {e}"

def generate_production_script(
    idea: str,
    style: str = "Vibrant 3D Pixar-style animation",
    content_type: str = "AI Short Film / Cinema Drama",
    language: str = "English",
    aspect_ratio: str = "16:9",
    num_scenes: int = 8,
    api_key: str = None,
    groq_api_key: str = None,
) -> dict:
    g_key = (api_key or os.environ.get("GEMINI_API_KEY") or "").strip().strip("'\"")
    q_key = (groq_api_key or os.environ.get("GROQ_API_KEY") or "").strip().strip("'\"")

    sys_inst, usr_prompt = _build_director_prompt(idea, content_type, style, language, aspect_ratio, num_scenes)

    script_data, g_err = _try_gemini(sys_inst, usr_prompt, g_key)
    if script_data:
        script_data["script_engine_used"] = "Google Gemini"
        return script_data

    script_data, q_err = _try_groq(sys_inst, usr_prompt, q_key)
    if script_data:
        script_data["script_engine_used"] = "Groq Llama-3.3-70B"
        return script_data

    script_data, p_err = _try_pollinations_text(sys_inst, usr_prompt)
    if script_data:
        script_data["script_engine_used"] = "Pollinations Free LLM"
        return script_data

    raise RuntimeError(f"Script engines failed -> Gemini: [{g_err}] | Groq: [{q_err}] | Pollinations: [{p_err}]")
