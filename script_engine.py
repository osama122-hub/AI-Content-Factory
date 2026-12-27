import json
import math
import os
import re
import time
import requests
from google import genai
from google.genai import types

PORTAL_MODES = {
    "🎬 YouTube Long-Form Story (10–30 Min)": {
        "aspect_ratio": "16:9",
        "is_static": False,
        "is_explainer": False,
        "desc": "16:9 2.5D animated storytelling with chapter title cards, atmospheric particles, voice-synced character portraits, and sidechain score.",
    },
    "📱 Instagram Reel (30s–90s Vertical)": {
        "aspect_ratio": "9:16",
        "is_static": False,
        "is_explainer": False,
        "desc": "High-retention 9:16 vertical video with top hook banner, kinetic word-by-word captions, expressive emotional acting, and dynamic cuts.",
    },
    "📊 Explainer Video (Animated Tables + Visuals)": {
        "aspect_ratio": "16:9",
        "is_static": False,
        "is_explainer": True,
        "desc": "Concept illustrations paired with progressive row-by-row animated data tables and authoritative voiceover.",
    },
    "💼 LinkedIn Animated Motion Post (Video + Tables)": {
        "aspect_ratio": "1:1",
        "is_static": False,
        "is_explainer": True,
        "desc": "Square 1:1 executive animated video post with editorial typography, progressive visual diagrams, data tables, and narrated insights.",
    },
    "🖼️ LinkedIn Editorial Carousel (Static Slides ZIP)": {
        "aspect_ratio": "1:1",
        "is_static": True,
        "is_explainer": True,
        "desc": "Zero-video executive design deck: generates modern editorial LinkedIn infographic slides with hero visuals, structured grids, and metrics.",
    },
}

def _clean_json(raw_text: str) -> dict:
    cleaned = raw_text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```[a-zA-Z]*\s*|\s*```$", "", cleaned).strip()
    s, e = cleaned.find("{"), cleaned.rfind("}")
    if s != -1 and e != -1:
        cleaned = cleaned[s : e + 1]
    return json.loads(cleaned)

def _call_free_llm(sys_prompt: str, user_prompt: str, gemini_key: str = "", groq_key: str = "", img_key: str = "") -> tuple:
    errors = list()
    if gemini_key:
        client = genai.Client(api_key=gemini_key)
        candidate_models = ("gemini-2.0-flash", "gemini-2.0-flash-lite", "gemini-1.5-flash", "gemini-2.5-flash")
        try:
            live_models = [
                m.name.replace("models/", "")
                for m in client.models.list()
                if "generateContent" in (getattr(m, "supported_actions", None) or ())
                and ("flash" in m.name.lower() or "pro" in m.name.lower())
                and "image" not in m.name.lower()
                and "tts" not in m.name.lower()
            ]
            if live_models:
                candidate_models = tuple(live_models[:5])
        except Exception:
            pass

        for m in candidate_models:
            try:
                r = client.models.generate_content(
                    model=m,
                    contents=user_prompt,
                    config=types.GenerateContentConfig(
                        system_instruction=sys_prompt,
                        temperature=0.68,
                        max_output_tokens=8192,
                        response_mime_type="application/json",
                    ),
                )
                if r and r.text:
                    return _clean_json(r.text), f"Google Gemini ({m})"
            except Exception as e:
                errors.append(f"Gemini {m}: {str(e)[:80]}")
                time.sleep(0.8)

    if groq_key:
        try:
            g_url = "https://" + "https://groq.com" + "/openai/v1/chat/completions"
            r = requests.post(
                g_url,
                headers={"Authorization": f"Bearer {groq_key}", "Content-Type": "application/json"},
                json={
                    "model": "llama-3.3-70b-versatile",
                    "messages": [{"role": "system", "content": sys_prompt}, {"role": "user", "content": user_prompt}],
                    "temperature": 0.68,
                    "response_format": {"type": "json_object"},
                },
                timeout=55,
            )
            if r.status_code == 200:
                return _clean_json(r.json()["choices"]["message"]["content"]), "Groq Llama-3.3-70B"
            errors.append(f"Groq HTTP {r.status_code}")
        except Exception as e:
            errors.append(f"Groq: {str(e)[:80]}")

    if img_key and img_key.startswith("hf_"):
        try:
            hf_url = "https://" + "router.huggingface.co" + "/v1/chat/completions"
            r = requests.post(
                hf_url,
                headers={"Authorization": f"Bearer {img_key}", "Content-Type": "application/json"},
                json={
                    "model": "Qwen/Qwen2.5-72B-Instruct",
                    "messages": [{"role": "system", "content": sys_prompt}, {"role": "user", "content": user_prompt}],
                    "temperature": 0.68,
                    "max_tokens": 4096,
                },
                timeout=65,
            )
            if r.status_code == 200:
                return _clean_json(r.json()["choices"]["message"]["content"]), "HuggingFace Qwen-72B"
            errors.append(f"HF Router HTTP {r.status_code}")
        except Exception as e:
            errors.append(f"HF Router: {str(e)[:80]}")

    p_url = "https://" + "text.pollinations.ai" + "/"
    for free_model in ("mistral", "openai-fast", "llama"):
        time.sleep(1.5)
        try:
            r = requests.post(
                p_url,
                headers={"Content-Type": "application/json"},
                json={
                    "messages": [{"role": "system", "content": sys_prompt}, {"role": "user", "content": user_prompt}],
                    "model": free_model,
                    "jsonMode": True,
                },
                timeout=75,
            )
            if r.status_code == 200 and r.text:
                data = r.json() if "choices" in r.text else None
                raw_out = data["choices"]["message"]["content"] if (isinstance(data, dict) and "choices" in data) else r.text
                return _clean_json(raw_out), f"Pollinations ({free_model})"
            errors.append(f"Pollinations {free_model} HTTP {r.status_code}")
        except Exception as e:
            errors.append(f"Pollinations {free_model}: {str(e)[:80]}")

    raise RuntimeError(" | ".join(errors) or "All script generators unavailable.")

def audit_script_quality(script_data: dict) -> dict:
    """Quality Gate 1: Audits scenes, prompts, dialogue, and tables before rendering."""
    scenes = [s for s in (script_data.get("scenes") or ()) if isinstance(s, dict)]
    is_static = script_data.get("is_static", False)
    is_explainer = script_data.get("is_explainer", False)
    issues = list()

    if not scenes:
        issues.append("No valid scenes generated.")

    for sc in scenes:
        snum = sc.get("scene_number", "?")
        if not str(sc.get("background_prompt") or "").strip():
            sc["background_prompt"] = "Cinematic atmospheric scenery with rich lighting"
            issues.append(f"Scene {snum}: auto-repaired empty visual prompt.")
        if not is_static and not str(sc.get("dialogue") or "").strip():
            sc["dialogue"] = sc.get("headline") or "Let's look closely at what happens next."
            issues.append(f"Scene {snum}: auto-repaired empty spoken dialogue.")
        if is_explainer or is_static:
            if not sc.get("table_headers"):
                sc["table_headers"] = ("Key Factor", "Impact")
            if not sc.get("table_rows"):
                sc["table_rows"] = (("Core Insight", str(sc.get("headline") or "Key takeaway")[:32]),)

    script_data["scenes"] = scenes
    qa = {
        "passed": len(scenes) > 0,
        "total_scenes": len(scenes),
        "auto_repairs": len(issues),
        "notes": issues[:5],
    }
    script_data["script_qa"] = qa
    return script_data

def generate_production_script(
    idea: str,
    portal_mode: str,
    style: str = "Vibrant 3D Pixar-style animation",
    language: str = "English",
    target_minutes: float = 1.0,
    slide_count: int = 5,
    api_key: str = "",
    groq_api_key: str = "",
    image_api_key: str = "",
    progress_callback=None,
) -> dict:
    g_key = (api_key or os.environ.get("GEMINI_API_KEY") or "").strip().strip("'\"")
    q_key = (groq_api_key or os.environ.get("GROQ_API_KEY") or "").strip().strip("'\"")
    p_key = (image_api_key or os.environ.get("IMAGE_API_KEY") or "").strip().strip("'\"")

    mode_cfg = PORTAL_MODES[portal_mode]
    is_static = mode_cfg["is_static"]
    is_explainer = mode_cfg["is_explainer"]
    aspect_ratio = mode_cfg["aspect_ratio"]

    if is_static:
        total_scenes = max(3, min(10, slide_count))
        chapters = 1
        scenes_per_chapter = total_scenes
    else:
        total_scenes = max(5, min(150, int(round(target_minutes * 8))))
        chapters = max(1, math.ceil(total_scenes / 10))
        scenes_per_chapter = math.ceil(total_scenes / chapters)

    bible_sys = (
        f"You are an Emmy-winning Showrunner & Creative Director. Plan a {portal_mode} production in {language} with visual style '{style}'. "
        'Return ONLY valid JSON with keys: "title", "hook_banner" (a 5-8 word curiosity-gap hook headline in ' + language + '), '
        '"synopsis", "style_prefix", "lighting_lock", '
        '"characters" (dict of CharacterName -> concise visual portrait description; use {"Host": "confident modern presenter"} if Explainer/LinkedIn), '
        '"character_genders" (dict of CharacterName -> "male" or "female"), '
        '"chapter_outlines" (list of strings).'
    )
    if progress_callback:
        progress_callback(f"Planning {portal_mode} blueprint ({total_scenes} {'slides' if is_static else 'scenes'})...")

    bible, engine_name = _call_free_llm(bible_sys, f"Create high-retention production blueprint for: {idea}", g_key, q_key, p_key)
    bible["portal_mode"] = portal_mode
    bible["is_static"] = is_static
    bible["is_explainer"] = is_explainer
    bible["language"] = language
    bible["aspect_ratio"] = aspect_ratio
    bible["script_engine_used"] = engine_name

    outlines = list(bible.get("chapter_outlines") or ())
    while len(outlines) < chapters:
        outlines.append(f"Part {len(outlines) + 1}: {idea}")

    all_scenes = list()
    scene_counter = 1

    for ch_idx in range(chapters):
        if progress_callback:
            progress_callback(f"Writing {'Visual Deck' if is_static else f'Chapter {ch_idx + 1}/{chapters}'}...")

        if is_explainer or is_static:
            ch_sys = (
                f"Write {scenes_per_chapter} executive visual presentation {'slides' if is_static else 'scenes'} in {language} for '{bible.get('title', 'Presentation')}'. "
                "Every item MUST visually tell a clear story, show an exact concept illustration prompt in English ('background_prompt'), and include a crisp comparison/insight table ('table_headers' and 'table_rows'). "
                'Return ONLY valid JSON with key "scenes" containing objects with keys: '
                '"chapter_title" (short section badge, max 4 words), '
                '"headline" (bold editorial headline, max 7 words), '
                '"location_id" (unique id like "slide_01", "slide_02"), '
                '"active_speaker" ("Host"), "gender" ("male" or "female"), '
                '"emotion" (one of: "cheerful", "excited", "calm", "dramatic", "urgent"), '
                '"sfx_mood" (one of: "corporate", "uplifting", "calm", "tense"), '
                '"camera_move" (one of: "push_in", "pan_right", "pan_left"), '
                '"dialogue" (engaging spoken narration in ' + language + ', 16-25 words), '
                '"background_prompt" (exact visual diagram/illustration of the concept in English, zero text inside image), '
                '"table_headers" (list of 2 to 3 short column headers in ' + language + '), '
                '"table_rows" (list of 3 rows, each a list matching table_headers length, concise 2-5 word cells in ' + language + '), '
                '"key_takeaway" (1 punchy bottom insight badge in ' + language + ').'
            )
        else:
            ch_sys = (
                f"Write Chapter {ch_idx + 1} of {chapters} ('{outlines[ch_idx]}') for '{bible.get('title', 'Story')}' in {language}. "
                f"Characters: {json.dumps(bible.get('characters', {}))}. "
                f"Write {scenes_per_chapter} high-tension sequential scenes. "
                "CRITICAL STORYTELLING RULES: Never write boring exposition! Start with an immediate emotional hook, secret, conflict, or sensory action. "
                "Use subtext and natural vocal cues like (laughs), (sobs), (sighs), (gasps) inside dialogue. "
                "Reuse the same 'location_id' (e.g. 'loc_01') when consecutive lines stay in the same setting, and change 'location_id' when the scene moves. "
                'Return ONLY valid JSON with key "scenes" containing objects with keys: '
                '"chapter_title" (short chapter title for scene 1 of chapter, else ""), '
                '"location_id" (string like "loc_01", "loc_02"), '
                '"active_speaker" (exact character name from Characters dict, or "Narrator"), '
                '"gender" ("male" or "female"), '
                '"emotion" (MUST pick strongest match: "laughing", "giggling", "crying", "heartbroken", "excited", "angry", "dramatic", "urgent", "cheerful", "calm", "whisper"), '
                '"portrait_expression" (one of: "neutral", "happy", "sad", "intense"), '
                '"sfx_mood" (music mood: "emotional", "tense", "playful", "uplifting", "calm"), '
                '"atmosphere" (visual particle effect: "rain", "dust", "glow", "none"), '
                '"camera_move" (camera motion: "push_in", "pan_right", "pan_left", "dramatic_shake"), '
                '"post_pause" (float 0.25 to 0.55), '
                '"dialogue" (14-24 words of gripping, emotionally expressive spoken line in ' + language + '), '
                '"background_prompt" (vivid English cinematic scene description showing action, mood, and lighting, NO text).'
                "CRITICAL CONTINUITY RULE: Every scene MUST directly respond to the previous scene's exact words and action like a continuous movie dialogue! "
                "Keep the EXACT same 'location_id' (e.g. 'loc_01') for all lines in the same room/conversation (at least 4-6 scenes per location) so the background stays coherent while characters talk. "
                "NEVER put bracketed tags like [NARRATOR] or [PAUSE] inside 'dialogue'—put ONLY pure spoken words and natural reactions like (laughs) or (sighs). "

            )

        ch_data, _ = _call_free_llm(ch_sys, f"Write Section {ch_idx + 1}: {outlines[ch_idx]}", g_key, q_key, p_key)
        for sc in list(ch_data.get("scenes") or ()):
            if isinstance(sc, dict):
                sc["scene_number"] = scene_counter
                sc["chapter"] = ch_idx + 1
                all_scenes.append(sc)
                scene_counter += 1

    bible["scenes"] = all_scenes
    return audit_script_quality(bible)
