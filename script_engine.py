import json
import math
import os
import re
import time
import requests
from google import genai
from google.genai import types

CONTENT_BLUEPRINTS = {
    "AI Short Film / Cinema Drama": "Rich multi-act cinema drama with deep character arcs, emotional dialogue, rising conflict, climax, and full resolution.",
    "Brand Commercial / Product Ad": "High-impact commercial storytelling: hook, relatable problem, product hero showcase, social proof, and strong call-to-action.",
    "3D Pixar / Disney Style Animation": "Expressive 3D animated storytelling with charming characters, whimsical world-building, comedic/heartwarming beats, and joyful payoff.",
    "2D Cartoon / Anime Action": "Dynamic anime/cartoon storytelling with intense rivals, dramatic angles, power-ups, and decisive climax.",
    "YouTube Documentary / Long-Form Story": "Engaging deep-dive narrative structured into clear chapters with vivid historical/visual scenes and compelling narration.",
    "Corporate / Tech Explainer": "Clear, authoritative walkthrough of a problem, breakthrough technology, live use cases, and future impact.",
}

def _clean_json(raw_text: str) -> dict:
    cleaned = re.sub(r"^```json\s*|\s*```$", "", raw_text.strip(), flags=re.MULTILINE).strip()
    s, e = cleaned.find("{"), cleaned.rfind("}")
    if s != -1 and e != -1:
        cleaned = cleaned[s : e + 1]
    return json.loads(cleaned)

def _call_free_llm(sys_prompt: str, user_prompt: str, gemini_key: str = "", groq_key: str = "", img_key: str = "") -> tuple[dict, str]:
    errors = list()

    # 1. Google Gemini
    if gemini_key:
        client = genai.Client(api_key=gemini_key)
        for m in ("gemini-2.5-flash", "gemini-2.5-flash-lite", "gemini-3.5-flash-lite"):
            try:
                r = client.models.generate_content(
                    model=m,
                    contents=user_prompt,
                    config=types.GenerateContentConfig(system_instruction=sys_prompt, temperature=0.65, max_output_tokens=8192, response_mime_type="application/json"),
                )
                if r and r.text:
                    return _clean_json(r.text), f"Google Gemini ({m})"
            except Exception as e:
                errors.append(f"Gemini {m}: {str(e)[:90]}")
                time.sleep(1.0)

    # 2. Groq Llama-3.3-70B
    if groq_key:
        url = "https://" + "api." + "groq.com" + "/openai/v1/chat/completions"
        try:
            r = requests.post(
                url,
                headers={"Authorization": f"Bearer {groq_key}", "Content-Type": "application/json"},
                json={"model": "llama-3.3-70b-versatile", "messages": [{"role": "system", "content": sys_prompt}, {"role": "user", "content": user_prompt}], "temperature": 0.65, "response_format": {"type": "json_object"}},
                timeout=55,
            )
            if r.status_code == 200:
                return _clean_json(r.json()["choices"][0]["message"]["content"]), "Groq Llama-3.3-70B"
            errors.append(f"Groq HTTP {r.status_code}: {r.text[:90]}")
        except Exception as e:
            errors.append(f"Groq: {str(e)[:90]}")

    # 3. Pollinations Text (Authenticated gen.pollinations.ai if sk_ key provided, else public)
    if img_key and not img_key.startswith("hf_"):
        p_url = "https://" + "gen." + "pollinations.ai" + "/v1/chat/completions"
        p_headers = {"Authorization": f"Bearer {img_key}", "Content-Type": "application/json"}
    else:
        p_url = "https://" + "text." + "pollinations.ai/"
        p_headers = {"Content-Type": "application/json"}

    for attempt in range(3):
        time.sleep(2 + attempt * 2)
        try:
            r = requests.post(
                p_url,
                headers=p_headers,
                json={"messages": [{"role": "system", "content": sys_prompt}, {"role": "user", "content": user_prompt}], "model": "openai", "jsonMode": True},
                timeout=75,
            )
            if r.status_code == 200 and r.text:
                data = r.json() if "choices" in r.text else None
                raw_out = data["choices"][0]["message"]["content"] if (isinstance(data, dict) and "choices" in data) else r.text
                return _clean_json(raw_out), "Pollinations AI"
            errors.append(f"Pollinations HTTP {r.status_code}")
        except Exception as e:
            errors.append(f"Pollinations: {str(e)[:90]}")

    raise RuntimeError(" | ".join(errors) or "All script generators unavailable.")

def generate_production_script(
    idea: str,
    style: str = "Vibrant 3D Pixar-style animation",
    content_type: str = "AI Short Film / Cinema Drama",
    language: str = "English",
    aspect_ratio: str = "16:9",
    target_minutes: float = 1.0,
    api_key: str = "",
    groq_api_key: str = "",
    progress_callback=None,
) -> dict:
    g_key = (api_key or os.environ.get("GEMINI_API_KEY") or "").strip().strip("'\"")
    q_key = (groq_api_key or os.environ.get("GROQ_API_KEY") or "").strip().strip("'\"")

    total_scenes = max(5, min(180, int(round(target_minutes * 10))))
    chapters = max(1, math.ceil(total_scenes / 10))
    scenes_per_chapter = math.ceil(total_scenes / chapters)
    arc_desc = CONTENT_BLUEPRINTS.get(content_type, CONTENT_BLUEPRINTS["AI Short Film / Cinema Drama"])

    bible_sys = f"""
You are a Master Film Showrunner. Expand the user's idea into a {chapters}-chapter production bible for a {target_minutes}-minute {content_type} in {language}.
Format: {arc_desc}. Style: {style}.
Return ONLY valid JSON:
{{
  "title": "Movie Title",
  "synopsis": "3-sentence full story summary",
  "style_prefix": "Single locked visual medium, lens, and palette ({style})",
  "lighting_lock": "Consistent lighting and atmosphere rules",
  "landmark_lock": "Singular landmark consistency rule",
  "color_grade": "teal_amber_cinema | cold_midnight_storm | warm_golden_drama | vibrant_pixar",
  "characters": {{"Name": "Exact age, face, fixed hair cut, and fixed outfit"}},
  "character_genders": {{"Name": "male or female"}},
  "chapter_outlines": ["Chapter 1 plot summary...", "Chapter 2 plot summary..."]
}}
"""
    if progress_callback:
        progress_callback(f"Planning {chapters}-chapter story architecture ({total_scenes} total scenes)...")

    bible, engine_name = _call_free_llm(bible_sys, f"Create a {chapters}-chapter story bible for: {idea}", g_key, q_key)
    bible["content_type"] = content_type
    bible["language"] = language
    bible["aspect_ratio"] = aspect_ratio
    bible["script_engine_used"] = engine_name

    outlines = list(bible.get("chapter_outlines") or ())
    while len(outlines) < chapters:
        outlines.append(f"Part {len(outlines) + 1} continuation and climax progression of {idea}")

    all_scenes = list()
    scene_counter = 1

    for ch_idx in range(chapters):
        if progress_callback:
            progress_callback(f"Writing Chapter {ch_idx + 1}/{chapters} screenplay...")

         ch_sys = f"""
You are writing Chapter {ch_idx + 1} of {chapters} for "{bible.get('title', 'Story')}" ({content_type}, {language}).
Cast List: {json.dumps(bible.get('characters', {}))}
Write {scenes_per_chapter} rich, sequential scenes (12-20 words of spoken dialogue per scene in {language}; visual prompts in English).

CRITICAL CHARACTER-FIRST RULE:
- Every single scene MUST feature at least one named character from the Cast List ('on_screen_subject') visibly acting in the scene—NEVER generate empty rooms, empty landscapes, or objects without characters.
- Even when 'active_speaker' is "Narrator", set 'on_screen_subject' to the lead character performing the physical action in that beat.
- Use "DIALOGUE_ACTING" when a character speaks directly, and "CHARACTER_ACTION" when a character is moving, climbing, cooking, riding, or reacting.

Return ONLY valid JSON:
{{
  "scenes": [
    {{
      "shot_mode": "CHARACTER_ACTION | DIALOGUE_ACTING",
      "active_speaker": "Narrator or CharacterName",
      "on_screen_subject": "Exact CharacterName from Cast List",
      "location_setting": "Specific unique location",
      "setting_type": "INDOOR_INTERIOR | OUTDOOR_EXTERIOR",
      "required_color_cue": "crimson_red_sky | warm_amber_glow | none",
      "gender": "male or female",
      "emotion": "dramatic | excited | cheerful | urgent | calm",
      "post_pause": 0.35,
      "sfx_mood": "storm_ocean | wind_howl | fire_crackle | city_traffic | suspense_drone | calm_breeze",
      "beat_sfx": "thunderclap | ship_horn | flare_whoosh | none",
      "environment_fx": "storm_rain | fire_embers | none",
      "dialogue": "Expressive spoken line in {language}.",
      "action_verb": "Exact physical action the character is doing right now + facial emotion in English"
    }}
  ]
}}
"""


"""
        ch_data, _ = _call_free_llm(ch_sys, f"Chapter {ch_idx + 1} Outline: {outlines[ch_idx]}", g_key, q_key)
        for sc in list(ch_data.get("scenes") or ()):
            sc["scene_number"] = scene_counter
            sc["chapter"] = ch_idx + 1
            all_scenes.append(sc)
            scene_counter += 1

    bible["scenes"] = all_scenes
    return bible
