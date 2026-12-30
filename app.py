import asyncio
import io
import json
import math
import os
import random
import re
import subprocess
import textwrap
import time
import traceback
import urllib.parse
import wave
import zipfile

import arabic_reshaper
from bidi.algorithm import get_display
import edge_tts
from google import genai
from google.genai import types
from gtts import gTTS
from huggingface_hub import InferenceClient
from mutagen.mp3 import MP3
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont
import requests
import streamlit as st

# ==============================================================================
# PART 1: STUDIO CONFIGURATION & CONNECTED NARRATIVE SCRIPTING ENGINE
# ==============================================================================

STUDIO_MODES = {
    "🎬 YouTube Long-Form Stories (16:9 • 1920x1080 • 8–15 Min)": {
        "aspect_ratio": "16:9",
        "width": 1920,
        "height": 1080,
        "is_static": False,
        "sec_per_scene": 14.0,
        "default_minutes": 10.0,
        "ken_burns_zoom": 1.045,
        "algo_signal": "Average View Duration (AVD) & Session Watch Time",
        "hook_rule": (
            "Open directly in the middle of an unresolved mystery or dilemma (in media res). "
            "Write rich 32-42 word scenes (~14 sec each) and shift emotional/ambient mood every 8-10 scenes (2-3 min) to reset viewer attention."
        ),
    },
    "📱 Instagram Reels & YT Shorts (9:16 • 1080x1920 • 45–75 Sec)": {
        "aspect_ratio": "9:16",
        "width": 1080,
        "height": 1920,
        "is_static": False,
        "sec_per_scene": 3.2,
        "default_minutes": 1.0,
        "ken_burns_zoom": 1.08,
        "algo_signal": "3-Second Hold Rate & Seamless Rewatch Loop",
        "hook_rule": (
            "Frame 1 MUST open with a provocative, high-contrast curiosity line that hooks within 3 seconds. "
            "Keep lines fast and punchy (9-13 words, ~3 sec per cut). "
            "CRITICAL LOOP RULE: The final scene's last words MUST grammatically and emotionally feed straight back into Scene 1's opening sentence!"
        ),
    },
    "🚀 Brand Story Video — Widescreen (16:9 • 1920x1080 • 60–90 Sec)": {
        "aspect_ratio": "16:9",
        "width": 1920,
        "height": 1080,
        "is_static": False,
        "sec_per_scene": 5.0,
        "default_minutes": 1.25,
        "ken_burns_zoom": 1.05,
        "algo_signal": "Click-Through, Share & Save Rate",
        "hook_rule": (
            "Tell a relatable customer 'Before vs. After' struggle as a gripping mini-story—NEVER a boring feature list. "
            "First half of scenes: dark, chaotic, frustrating problem state ('music_mood': 'tense'). "
            "Second half of scenes: bright, clean, empowering solution breakthrough ('music_mood': 'uplifting')."
        ),
    },
    "📲 Brand Story Video — Vertical Social (9:16 • 1080x1920 • 60–90 Sec)": {
        "aspect_ratio": "9:16",
        "width": 1080,
        "height": 1920,
        "is_static": False,
        "sec_per_scene": 5.0,
        "default_minutes": 1.25,
        "ken_burns_zoom": 1.06,
        "algo_signal": "Social Share, Save & Profile Click-Through",
        "hook_rule": (
            "Tell a relatable customer 'Before vs. After' struggle as a gripping vertical mini-story—NEVER a feature list. "
            "First half: dark, chaotic problem atmosphere ('tense'). Second half: bright, clean solution transformation ('uplifting')."
        ),
    },
    "🖼️ Instagram & LinkedIn Carousel (4:5 • 1080x1350 • 5–8 Slides)": {
        "aspect_ratio": "4:5",
        "width": 1080,
        "height": 1350,
        "is_static": True,
        "sec_per_scene": 4.0,
        "default_minutes": 1.0,
        "ken_burns_zoom": 1.0,
        "algo_signal": "Swipe Dwell Time & Bookmarks/Saves",
        "hook_rule": (
            "Slide 1 MUST act as a blockbuster movie poster with a bold curiosity headline. "
            "Every single slide (except the final slide) MUST end with a visual/narrative swipe cliffhanger ('swipe_cue') that forces the reader to swipe next!"
        ),
    },
}

VIDEO_GENRES = {
    "1. Explainer & Teaching": {
        "archetype": "The Articulate Mentor",
        "layout": "table",
        "bgm_vol": 0.12,
        "music_mood": "corporate",
        "prompt_rules": (
            "Simplify complex ideas into step-by-step mental models. "
            "Use bold 2-4 word headers, progressive 3-row comparison tables, and clean whiteboard/2D illustration prompts. "
            "Include curious questions ('Why does this happen?') followed by crisp answers."
        ),
    },
    "2. Narrative Storytelling (Fiction & Bedtime)": {
        "archetype": "The Velvet Narrator",
        "layout": "story",
        "bgm_vol": 0.16,
        "music_mood": "emotional",
        "prompt_rules": (
            "Immerse the viewer in an emotional arc with sensory warmth and environmental continuity. "
            "Show emotion through weather, golden-hour or neon-rain lighting shifts, and character expressions. "
            "Write deeply human spoken prose with natural '...' breath pauses."
        ),
    },
    "3. Informative & Documentary": {
        "archetype": "The Crisp Analyst",
        "layout": "documentary",
        "bgm_vol": 0.15,
        "music_mood": "tense",
        "prompt_rules": (
            "Deliver high-density facts, historical dates, and real-world breakdowns. "
            "Anchor every scene with a crisp lower-third location/date tag ('source_tag') and punchy contrast transitions ('However,', 'In reality,')."
        ),
    },
    "4. Entertainment & Comedy": {
        "archetype": "The Dynamic Entertainer",
        "layout": "comedy",
        "bgm_vol": 0.20,
        "music_mood": "playful",
        "prompt_rules": (
            "Trigger immediate dopamine, surprise, and sharp humor! "
            "Use exaggerated visual gags, rapid comedic timing, '(laughs)' cues, and punchy setups before every punchline."
        ),
    },
    "5. Motivational & Philosophical": {
        "archetype": "The Resonant Orator",
        "layout": "motivational",
        "bgm_vol": 0.22,
        "music_mood": "uplifting",
        "prompt_rules": (
            "Shift mindset and inspire action using symbolic visual metaphors (climbing peaks, storms clearing, silhouettes). "
            "Start intimate and vulnerable, escalating in scale and brightness to a powerful climax."
        ),
    },
    "6. Listicle & Comparison ('Top X' / 'Vs.')": {
        "archetype": "The Crisp Analyst",
        "layout": "listicle",
        "bgm_vol": 0.18,
        "music_mood": "uplifting",
        "prompt_rules": (
            "Satisfy curiosity through structured ranking (#5 down to #1) or head-to-head VS comparison. "
            "Every scene must include a bold 'rank_badge' (e.g. '#3 • EDGE LATENCY') and crisp side-by-side table metrics."
        ),
    },
}

VOICE_ARCHETYPES = {
    "The Articulate Mentor (Explainer • 145 WPM)": {"rate": "+2%", "pitch": "+1Hz", "vol": "+4%", "pause_ms": 480, "p_mult": 1.01, "t_mult": 1.02},
    "The Velvet Narrator (Story & Bedtime • 115 WPM)": {"rate": "-14%", "pitch": "-4Hz", "vol": "-2%", "pause_ms": 850, "p_mult": 0.95, "t_mult": 0.88},
    "The Dynamic Entertainer (Comedy • 170 WPM)": {"rate": "+16%", "pitch": "+6Hz", "vol": "+9%", "pause_ms": 180, "p_mult": 1.07, "t_mult": 1.14},
    "The Crisp Analyst (Documentary & Listicle • 155 WPM)": {"rate": "+7%", "pitch": "+0Hz", "vol": "+5%", "pause_ms": 260, "p_mult": 1.00, "t_mult": 1.06},
    "The Resonant Orator (Motivational • 130 WPM)": {"rate": "-6%", "pitch": "-5Hz", "vol": "+7%", "pause_ms": 520, "p_mult": 0.94, "t_mult": 0.94},
}

VISUAL_ART_STYLES = {
    "Cinematic Photorealistic Film": "cinematic 35mm film still, dramatic natural lighting, shallow depth of field, atmospheric realism, 8k",
    "Studio Ghibli / Painterly Anime": "hand-painted anime background art, lush atmospheric watercolor skies, warm golden hour lighting, studio anime scenery",
    "Pixar / Stylized 3D World": "stylized 3D animated film environment, rich volumetric lighting, expressive color palette, detailed textures",
    "Whiteboard & 2D Motion Canvas": "clean uncluttered 2D educational vector diagram on soft off-white canvas, crisp visual icons, modern flat illustration",
    "Moody Chiaroscuro & Oil Art": "high-contrast chiaroscuro digital painting, dramatic silhouettes, glowing light rays, deep shadows",
}

PRESET_IDEAS = {
    "Explainer": "How Neural Voice Synthesis works: step-by-step mental model comparing Text Analysis, Prosody Curves, and WaveNet Vocoders.",
    "Story": "In 1998 Lahore, an old clockmaker discovers a brass pocket watch that ticks backward every time rain falls on the Walled City rooftops.",
    "Documentary": "The untold history of the 1977 Voyager Golden Record: how scientists encoded Earth's sounds and greetings for interstellar space.",
    "Comedy": "A medieval knight tries to return a malfunctioning 'magic' sword to a sarcastic blacksmith who insists it's a user error.",
    "Motivational": "Why the darkest valley before dawn is where unbreakable resilience is forged—climbing out of failure one step at a time.",
    "Listicle": "Top 5 AI Breakthroughs Transforming Solo Video Creators in 2026: ranked by speed, cost savings, and visual quality.",
}
def _extract_valid_json(raw_response: str) -> dict:
    # Safely extracts and parses JSON objects even if wrapped in markdown or conversational prose.
    if not raw_response or not isinstance(raw_response, str):
        raise ValueError("Empty response received from language model.")
    cleaned = raw_response.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```[a-zA-Z0-9_-]*\s*|\s*```$", "", cleaned, flags=re.MULTILINE).strip()
    start_idx = cleaned.find("{")
    end_idx = cleaned.rfind("}")
    if start_idx == -1 or end_idx == -1 or end_idx <= start_idx:
        raise ValueError("No valid JSON object boundaries found in model output.")
    json_slice = cleaned[start_idx : end_idx + 1]
    return json.loads(json_slice)

def _discover_gemini_text_models(client: genai.Client) -> list:
    # Queries the user's Gemini API key for currently active text-generation models.
    fallback_list = ["gemini-2.5-flash", "gemini-2.0-flash", "gemini-2.5-pro", "gemini-1.5-flash"]
    try:
        discovered = list()
        for model_info in client.models.list():
            m_name = getattr(model_info, "name", "").replace("models/", "")
            actions = getattr(model_info, "supported_actions", None) or ()
            low = m_name.lower()
            if "generateContent" in actions and ("flash" in low or "pro" in low):
                if not any(bad in low for bad in ("image", "tts", "audio", "embedding", "vision")):
                    discovered.append(m_name)
        if discovered:
            return discovered[:6]
    except Exception:
        pass
    return fallback_list

def _query_llm_resilient(
    system_instruction: str,
    user_prompt: str,
    gemini_key: str = "",
    groq_key: str = "",
    hf_token: str = "",
) -> tuple:
    attempt_errors = list()

    if gemini_key:
        try:
            client = genai.Client(api_key=gemini_key)
            models_to_try = _discover_gemini_text_models(client)
            for model_id in models_to_try:
                try:
                    resp = client.models.generate_content(
                        model=model_id,
                        contents=user_prompt,
                        config=types.GenerateContentConfig(
                            system_instruction=system_instruction,
                            temperature=0.72,
                            max_output_tokens=8192,
                            response_mime_type="application/json",
                        ),
                    )
                    if resp and getattr(resp, "text", None):
                        parsed = _extract_valid_json(resp.text)
                        return parsed, f"Gemini ({model_id})"
                except Exception as exc:
                    attempt_errors.append(f"Gemini {model_id}: {str(exc)[:75]}")
                    time.sleep(0.5)
        except Exception as exc:
            attempt_errors.append(f"Gemini Client: {str(exc)[:75]}")

    if groq_key:
        try:
            groq_endpoint = "https://" + "https://groq.com" + "/openai/v1/chat/completions"
            resp = requests.post(
                groq_endpoint,
                headers={"Authorization": f"Bearer {groq_key}", "Content-Type": "application/json"},
                json={
                    "model": "llama-3.3-70b-versatile",
                    "messages": [
                        {"role": "system", "content": system_instruction},
                        {"role": "user", "content": user_prompt},
                    ],
                    "temperature": 0.72,
                    "response_format": {"type": "json_object"},
                },
                timeout=55,
            )
            if resp.status_code == 200:
                content = resp.json()["choices"][0]["message"]["content"]
                return _extract_valid_json(content), "Groq (Llama-3.3-70B)"
            attempt_errors.append(f"Groq HTTP {resp.status_code}")
        except Exception as exc:
            attempt_errors.append(f"Groq: {str(exc)[:75]}")

    if hf_token and hf_token.startswith("hf_"):
        try:
            hf_endpoint = "https://" + "router.huggingface.co" + "/v1/chat/completions"
            resp = requests.post(
                hf_endpoint,
                headers={"Authorization": f"Bearer {hf_token}", "Content-Type": "application/json"},
                json={
                    "model": "Qwen/Qwen2.5-72B-Instruct",
                    "messages": [
                        {"role": "system", "content": system_instruction},
                        {"role": "user", "content": user_prompt},
                    ],
                    "temperature": 0.72,
                    "max_tokens": 4096,
                },
                timeout=65,
            )
            if resp.status_code == 200:
                content = resp.json()["choices"][0]["message"]["content"]
                return _extract_valid_json(content), "HuggingFace (Qwen-72B)"
            attempt_errors.append(f"HF HTTP {resp.status_code}")
        except Exception as exc:
            attempt_errors.append(f"HF: {str(exc)[:75]}")

    poly_url = "https://" + "text.pollinations.ai" + "/"
    for free_model in ("mistral", "openai-fast", "llama"):
        time.sleep(1.2)
        try:
            resp = requests.post(
                poly_url,
                headers={"Content-Type": "application/json"},
                json={
                    "messages": [
                        {"role": "system", "content": system_instruction},
                        {"role": "user", "content": user_prompt},
                    ],
                    "model": free_model,
                    "jsonMode": True,
                },
                timeout=70,
            )
            if resp.status_code == 200 and resp.text:
                raw_txt = resp.text
                if '"choices"' in raw_txt:
                    raw_txt = resp.json()["choices"][0]["message"]["content"]
                return _extract_valid_json(raw_txt), f"Pollinations ({free_model})"
            attempt_errors.append(f"Pollinations {free_model} HTTP {resp.status_code}")
        except Exception as exc:
            attempt_errors.append(f"Pollinations {free_model}: {str(exc)[:75]}")

    raise RuntimeError("Script generation failed across all providers: " + " | ".join(attempt_errors))

def audit_and_repair_script(plan: dict) -> dict:
    raw_scenes = list(plan.get("scenes") or ())
    clean_scenes = list()
    repairs = 0

    for idx, sc in enumerate(raw_scenes):
        if not isinstance(sc, dict):
            continue
        sc["scene_number"] = idx + 1
        if not str(sc.get("narration") or "").strip():
            sc["narration"] = str(sc.get("headline") or "Every quiet moment carries a hidden turning point.")
            repairs += 1
        if not str(sc.get("scene_visual") or "").strip():
            sc["scene_visual"] = "atmospheric cinematic landscape at twilight with soft golden light"
            repairs += 1
        if not str(sc.get("search_keywords") or "").strip():
            sc["search_keywords"] = "cinematic landscape sunset"
        if not str(sc.get("emotion") or "").strip():
            sc["emotion"] = "warm"
        if not str(sc.get("music_mood") or "").strip():
            sc["music_mood"] = "emotional"
        if not sc.get("table_headers"):
            sc["table_headers"] = ("Key Dimension", "Strategic Impact")
        if not sc.get("table_rows"):
            sc["table_rows"] = (("Primary Driver", str(sc.get("headline") or "Core Insight")[:32]),)
        clean_scenes.append(sc)

    plan["scenes"] = clean_scenes
    plan["script_qa"] = {
        "passed": len(clean_scenes) > 0,
        "total_scenes": len(clean_scenes),
        "auto_repairs": repairs,
    }
    return plan

from concurrent.futures import ThreadPoolExecutor, as_completed

def auto_detect_production_intent(idea: str, gemini_key: str = "", groq_key: str = "", hf_token: str = "") -> dict:
    # Intelligently analyzes the user's raw prompt to auto-select Genre, Vocal Archetype, Art Style, and Music Mood.
    sys_prompt = (
        "Analyze the user's video/post prompt and return ONLY valid JSON with exact keys: "
        '"detected_genre" (MUST be one of: "1. Explainer & Teaching", "2. Narrative Storytelling (Fiction & Bedtime)", "3. Informative & Documentary", "4. Entertainment & Comedy", "5. Motivational & Philosophical", "6. Listicle & Comparison (\'Top X\' / \'Vs.\')"), '
        '"detected_archetype" (MUST be one of: "The Articulate Mentor (Explainer • 145 WPM)", "The Velvet Narrator (Story & Bedtime • 115 WPM)", "The Dynamic Entertainer (Comedy • 170 WPM)", "The Crisp Analyst (Documentary & Listicle • 155 WPM)", "The Resonant Orator (Motivational • 130 WPM)"), '
        '"detected_style" (MUST be one of: "Cinematic Photorealistic Film", "Studio Ghibli / Painterly Anime", "Pixar / Stylized 3D World", "Whiteboard & 2D Motion Canvas", "Moody Chiaroscuro & Oil Art"), '
        '"intent_summary" (1 short sentence explaining the emotional and visual intent detected).'
    )
    try:
        res, _ = _query_llm_resilient(sys_prompt, f"Analyze prompt intent: {idea}", gemini_key, groq_key, hf_token)
        if res.get("detected_genre") in VIDEO_GENRES and res.get("detected_archetype") in VOICE_ARCHETYPES:
            return res
    except Exception:
        pass

    low = idea.lower()
    if any(w in low for w in ("funny", "comedy", "laugh", "joke", "prank", "hilarious", "sarcastic")):
        return {"detected_genre": "4. Entertainment & Comedy", "detected_archetype": "The Dynamic Entertainer (Comedy • 170 WPM)", "detected_style": "Pixar / Stylized 3D World", "intent_summary": "Comedic high-energy storytelling with punchy timing."}
    if any(w in low for w in ("explain", "teach", "how ", "compare", "vs", "guide", "tutorial", "architecture")):
        return {"detected_genre": "1. Explainer & Teaching", "detected_archetype": "The Articulate Mentor (Explainer • 145 WPM)", "detected_style": "Whiteboard & 2D Motion Canvas", "intent_summary": "Step-by-step educational breakdown with structured visuals."}
    if any(w in low for w in ("top ", "best ", "ranking", "list")):
        return {"detected_genre": "6. Listicle & Comparison ('Top X' / 'Vs.')", "detected_archetype": "The Crisp Analyst (Documentary & Listicle • 155 WPM)", "detected_style": "Clean Modern Editorial Design", "intent_summary": "Ranked comparison with bold visual cards."}
    if any(w in low for w in ("history", "documentary", "science", "space", "19", "20", "discovery")):
        return {"detected_genre": "3. Informative & Documentary", "detected_archetype": "The Crisp Analyst (Documentary & Listicle • 155 WPM)", "detected_style": "Cinematic Photorealistic Film", "intent_summary": "Authoritative documentary narration with archival visual framing."}
    if any(w in low for w in ("motivat", "inspire", "overcome", "mindset", "discipline", "success", "climb")):
        return {"detected_genre": "5. Motivational & Philosophical", "detected_archetype": "The Resonant Orator (Motivational • 130 WPM)", "detected_style": "Moody Chiaroscuro & Oil Art", "intent_summary": "Resonant philosophical arc escalating to an inspiring climax."}
    return {"detected_genre": "2. Narrative Storytelling (Fiction & Bedtime)", "detected_archetype": "The Velvet Narrator (Story & Bedtime • 115 WPM)", "detected_style": "Studio Ghibli / Painterly Anime", "intent_summary": "Immersive emotional storytelling with atmospheric continuity."}


def build_connected_production_script(
    idea: str,
    mode_name: str,
    genre_name: str,
    art_style_name: str,
    language: str,
    target_minutes: float,
    slide_count: int,
    gemini_key: str = "",
    groq_key: str = "",
    hf_token: str = "",
    progress_cb=None,
) -> dict:
    cfg = STUDIO_MODES[mode_name]
    g_cfg = VIDEO_GENRES[genre_name]
    is_static = cfg["is_static"]
    layout_type = g_cfg["layout"]
    is_table_layout = layout_type in ("table", "listicle")
    style_desc = VISUAL_ART_STYLES.get(art_style_name, art_style_name)

    sec_per_beat = float(cfg.get("sec_per_scene", 5.0))
    if is_static:
        total_items = max(5, min(8, int(slide_count)))
        batch_size = total_items
    else:
        total_items = max(6, min(120, int(round((target_minutes * 60.0) / sec_per_beat))))
        batch_size = 10

    if progress_cb:
        progress_cb(f"Architecting {genre_name} blueprint ({total_items} {'slides' if is_static else 'scenes'})...")

    num_batches = max(1, math.ceil(total_items / batch_size))
    blueprint_sys = (
        f"You are an Emmy-winning Showrunner. Plan a {genre_name} production for {mode_name} in {language}. "
        'Return ONLY valid JSON with keys: '
        '"title" (compelling title), '
        '"hook_line" (a 6-9 word 3-second visual/curiosity hook in ' + language + '), '
        '"world_setting" (consistent era, environment, and visual seed lock in English), '
        '"color_atmosphere" (unified color grading LUT description in English), '
        '"lead_character_name" (protagonist/host name), '
        '"lead_character_visual" (consistent visual portrait description in English), '
        '"beat_outlines" (list of ' + str(num_batches) + ' sequential act summaries).'
    )
    blueprint, engine_used = _query_llm_resilient(
        blueprint_sys,
        f"Create unified blueprint for: {idea}",
        gemini_key=gemini_key,
        groq_key=groq_key,
        hf_token=hf_token,
    )

    outlines = list(blueprint.get("beat_outlines") or ())
    while len(outlines) < num_batches:
        outlines.append(f"Part {len(outlines) + 1}: Continuation of {idea}")

    all_scenes = list()
    previous_sentence = ""
    scene_counter = 1

    for b_idx in range(num_batches):
        items_in_batch = min(batch_size, total_items - len(all_scenes))
        if items_in_batch <= 0:
            break

        if progress_cb:
            progress_cb(f"Writing Act {b_idx + 1}/{num_batches} ({len(all_scenes) + 1}-{len(all_scenes) + items_in_batch})...")

        continuity_hint = (
            f'Previous scene ended with: "{previous_sentence}". Directly continue that exact thought and momentum.'
            if previous_sentence
            else "Open immediately with a 3-second visual hook—never a slow intro."
        )

        batch_sys = (
            f"Write {items_in_batch} connected beats in {language} for '{blueprint.get('title', 'Production')}' ({mode_name} | {genre_name}). "
            f"PLATFORM ALGORITHM MANDATE: {cfg['hook_rule']} "
            f"Genre Rules: {g_cfg['prompt_rules']} "
            f"World & Color Lock: {blueprint.get('world_setting', idea)} | {blueprint.get('color_atmosphere', 'cinematic lighting')}. "
            f"{continuity_hint} "
            'Return ONLY valid JSON with key "scenes" containing objects with keys: '
            '"rank_badge" (e.g. "POSTER HOOK" on Slide 1, step/chapter tag, or source date), '
            '"headline" (bold 2-5 word poster/section title in ' + language + '), '
            '"speaker_label" (narrator/host name), '
            '"narration" (spoken prose matched to ' + str(sec_per_beat) + 's pacing in ' + language + ', NO brackets), '
            '"swipe_cue" (for Carousels: 3-5 word cliffhanger forcing a swipe, e.g. "Wait until Slide 4 →", else ""), '
            '"emotion" (one of: "warm", "heartbroken", "laughing", "funny", "inspiring", "tense", "dramatic", "whisper", "calm"), '
            '"music_mood" (one of: "emotional", "playful", "tense", "uplifting", "corporate", "calm"), '
            '"camera_motion" (one of: "push_in", "pull_back", "pan_right", "pan_left"), '
            '"scene_visual" (unique English visual prompt reflecting THIS beat—dark/chaotic for problem beats, bright/clean for solution beats, zero text), '
            '"search_keywords" (3 simple English nouns), '
            '"table_headers" (list of 2-3 short headers in ' + language + '), '
            '"table_rows" (list of 3 rows of 2-3 short cells in ' + language + '), '
            '"key_takeaway" (1 crisp takeaway in ' + language + ').'
        )

        batch_data, _ = _query_llm_resilient(
            batch_sys,
            f"Act {b_idx + 1} Focus: {outlines[b_idx]}",
            gemini_key=gemini_key,
            groq_key=groq_key,
            hf_token=hf_token,
        )

        for raw_sc in list(batch_data.get("scenes") or ()):
            if not isinstance(raw_sc, dict):
                continue
            raw_sc["scene_number"] = scene_counter
            raw_sc["style_prompt"] = style_desc
            raw_sc["world_setting"] = blueprint.get("world_setting", "")
            raw_sc["music_mood"] = g_cfg["music_mood"]
            all_scenes.append(raw_sc)
            previous_sentence = str(raw_sc.get("narration") or "").strip()
            scene_counter += 1

    blueprint["scenes"] = all_scenes
    blueprint["mode_name"] = mode_name
    blueprint["genre_name"] = genre_name
    blueprint["layout_type"] = layout_type
    blueprint["is_table_layout"] = is_table_layout
    blueprint["bgm_vol"] = g_cfg["bgm_vol"]
    blueprint["language"] = language
    blueprint["engine_used"] = engine_used
    return audit_and_repair_script(blueprint)

# ==============================================================================
# PART 2: EMOTIONAL INTELLIGENCE, HUMAN BREATH PACING & PROSODY ENGINE
# ==============================================================================

HUMAN_EMOTION_CURVES = {
    "warm": {
        "edge_rate": "-2%",
        "edge_pitch": "-1Hz",
        "edge_volume": "+2%",
        "ffmpeg_pitch": 0.99,
        "ffmpeg_tempo": 0.98,
        "clause_pause_ms": 240,
        "sentence_pause_ms": 360,
        "breath_style": "gentle",
    },
    "heartbroken": {
        "edge_rate": "-16%",
        "edge_pitch": "-5Hz",
        "edge_volume": "-4%",
        "ffmpeg_pitch": 0.94,
        "ffmpeg_tempo": 0.87,
        "clause_pause_ms": 380,
        "sentence_pause_ms": 540,
        "breath_style": "trembling",
    },
    "laughing": {
        "edge_rate": "+12%",
        "edge_pitch": "+5Hz",
        "edge_volume": "+8%",
        "ffmpeg_pitch": 1.06,
        "ffmpeg_tempo": 1.09,
        "clause_pause_ms": 150,
        "sentence_pause_ms": 240,
        "breath_style": "bright",
    },
    "inspiring": {
        "edge_rate": "+4%",
        "edge_pitch": "+2Hz",
        "edge_volume": "+6%",
        "ffmpeg_pitch": 1.02,
        "ffmpeg_tempo": 1.03,
        "clause_pause_ms": 220,
        "sentence_pause_ms": 340,
        "breath_style": "confident",
    },
    "tense": {
        "edge_rate": "+11%",
        "edge_pitch": "-2Hz",
        "edge_volume": "+7%",
        "ffmpeg_pitch": 0.97,
        "ffmpeg_tempo": 1.10,
        "clause_pause_ms": 140,
        "sentence_pause_ms": 220,
        "breath_style": "urgent",
    },
    "dramatic": {
        "edge_rate": "-8%",
        "edge_pitch": "-4Hz",
        "edge_volume": "+5%",
        "ffmpeg_pitch": 0.95,
        "ffmpeg_tempo": 0.93,
        "clause_pause_ms": 320,
        "sentence_pause_ms": 480,
        "breath_style": "heavy",
    },
    "whisper": {
        "edge_rate": "-14%",
        "edge_pitch": "-5Hz",
        "edge_volume": "-8%",
        "ffmpeg_pitch": 0.94,
        "ffmpeg_tempo": 0.89,
        "clause_pause_ms": 340,
        "sentence_pause_ms": 480,
        "breath_style": "intimate",
    },
    "joyful": {
        "edge_rate": "+9%",
        "edge_pitch": "+4Hz",
        "edge_volume": "+6%",
        "ffmpeg_pitch": 1.04,
        "ffmpeg_tempo": 1.07,
        "clause_pause_ms": 170,
        "sentence_pause_ms": 260,
        "breath_style": "bright",
    },
    "funny": {
        "edge_rate": "+14%",
        "edge_pitch": "+6Hz",
        "edge_volume": "+9%",
        "ffmpeg_pitch": 1.07,
        "ffmpeg_tempo": 1.12,
        "clause_pause_ms": 135,
        "sentence_pause_ms": 220,
        "breath_style": "comedic",
 },
 "calm": {
        "edge_rate": "-6%",
        "edge_pitch": "-2Hz",
        "edge_volume": "+0%",
        "ffmpeg_pitch": 0.98,
        "ffmpeg_tempo": 0.95,
        "clause_pause_ms": 260,
        "sentence_pause_ms": 400,
        "breath_style": "gentle",
    },
}

VOCAL_CUE_EXPANSIONS = {
    "English": {
        r"[(]\s*(?:laughs?|laughing|chuckles?|giggles?)\s*[)]": " Ha-ha! ",
        r"[(]\s*(?:cries?|crying|sobs?|sobbing|weeps?)\s*[)]": " ... h-hh... ",
        r"[(]\s*(?:sighs?|sighing)\s*[)]": " Hhh... ",
        r"[(]\s*(?:gasps?|gasping)\s*[)]": " Ah—! ",
        r"[(]\s*(?:smiles?|smiling)\s*[)]": " ",
        r"[(]\s*(?:pauses?|pause)\s*[)]": " ... ",
    },
    "Urdu": {
        r"[(]\s*(?:laughs?|laughing|chuckles?)\s*[)]": " ہاہا! ",
        r"[(]\s*(?:cries?|crying|sobs?|sighs?|gasps?|pause)\s*[)]": " ... ",
    },
    "Hindi": {
        r"[(]\s*(?:laughs?|laughing|chuckles?)\s*[)]": " हाहा! ",
        r"[(]\s*(?:cries?|crying|sobs?|sighs?|gasps?|pause)\s*[)]": " ... ",
    },
}

def sanitize_spoken_prose(raw_text: str, language: str = "English") -> str:
    # Removes robotic speaker prefixes, stage directions, and markdown symbols so prose reads naturally.
    if not raw_text:
        return ""
    cleaned = str(raw_text).strip()
    cleaned = re.sub(r"^\s*\[?[A-Z0-9 _-]{2,24}\]?\s*:\s*", "", cleaned)
    cleaned = re.sub(r"\[[^\]]*\]", " ", cleaned)

    lang_cues = VOCAL_CUE_EXPANSIONS.get(language, VOCAL_CUE_EXPANSIONS["English"])
    for pattern, replacement in lang_cues.items():
        cleaned = re.sub(pattern, replacement, cleaned, flags=re.IGNORECASE)

    cleaned = re.sub(r"[(][^)]*[)]", " ", cleaned)
    cleaned = cleaned.replace("*", "").replace("#", "")
    cleaned = re.sub(r"\.{4,}", "...", cleaned)
    cleaned = re.sub(r"\s{2,}", " ", cleaned).strip()
    return cleaned

def shape_display_typography(raw_text: str, language: str = "English") -> str:
    # Reshapes Urdu/Arabic RTL ligatures so captions and tables render cleanly on images.
    clean = sanitize_spoken_prose(raw_text, language=language)
    if not clean:
        return ""
    if language == "Urdu" or any("\u0600" <= ch <= "\u06FF" for ch in clean):
        try:
            reshaped = arabic_reshaper.reshape(clean)
            return get_display(reshaped)
        except Exception:
            return clean
    return clean

def analyze_clause_emotion(clause_text: str, base_emotion: str) -> str:
    txt = clause_text.strip()
    low = txt.lower()
    emo = base_emotion if base_emotion in HUMAN_EMOTION_CURVES else "warm"

    if any(laugh_tok in low for laugh_tok in ("ha-ha", "haha", "hehe", "ہاہا", "हाहा")):
        return "laughing"
    if emo in ("funny", "laughing") and txt.endswith(("!", "?")):
        return "funny"
    if txt.endswith("!") and emo not in ("heartbroken", "whisper", "calm"):
        return "joyful" if emo in ("warm", "inspiring") else ("tense" if emo == "dramatic" else emo)
    if txt.endswith("...") and emo not in ("laughing", "tense", "funny"):
        return "heartbroken" if emo == "dramatic" else ("whisper" if emo == "warm" else emo)
    if txt.endswith("?") and emo == "warm":
        return "inspiring"
    return emo

def decompose_into_human_breath_phrases(raw_text: str, base_emotion: str, language: str) -> list:
    # Breaks narration into natural human breath phrases with calibrated pauses and micro-emotion curves.
    clean_prose = sanitize_spoken_prose(raw_text, language=language)
    if not clean_prose:
        return list()

    emo_key = base_emotion if base_emotion in HUMAN_EMOTION_CURVES else "warm"
    profile = HUMAN_EMOTION_CURVES[emo_key]

    working_text = clean_prose
    if emo_key in ("heartbroken", "whisper") and language == "English":
        working_text = re.sub(r",\s+(?=[a-zA-Z]{4,})", "... ", working_text, count=2)

    split_pattern = r"(?<=[!?۔।—])\s+|(?<=\.\.\.)\s+|(?<=\.)\s+(?=[A-Z\u0600-\u06FF\u0900-\u097F])"
    raw_clauses = [c.strip() for c in re.split(split_pattern, working_text) if c.strip()]
    if not raw_clauses:
        raw_clauses = [working_text]

    merged_clauses = list()
    for clause in raw_clauses:
        word_count = len(clause.split())
        if merged_clauses and word_count <= 2 and not clause.endswith(("!", "?")):
            merged_clauses[-1] = f"{merged_clauses[-1]} {clause}"
        else:
            merged_clauses.append(clause)

    phrase_plan = list()
    for idx, clause in enumerate(merged_clauses):
        if not re.search(r"[a-zA-Z0-9\u0600-\u06FF\u0900-\u097F]", clause):
            continue

        micro_emo = analyze_clause_emotion(clause, emo_key)
        micro_prof = HUMAN_EMOTION_CURVES.get(micro_emo, profile)

        is_final_clause = idx == (len(merged_clauses) - 1)
        if is_final_clause:
            pause_ms = micro_prof["sentence_pause_ms"]
        elif clause.endswith(("...", "—")):
            pause_ms = int(micro_prof["clause_pause_ms"] * 1.35)
        elif clause.endswith(("!", "?", ".", "۔", "।")):
            pause_ms = micro_prof["sentence_pause_ms"]
        else:
            pause_ms = micro_prof["clause_pause_ms"]

        phrase_plan.append((clause, micro_emo, pause_ms))

    if not phrase_plan and re.search(r"[a-zA-Z0-9\u0600-\u06FF\u0900-\u097F]", clean_prose):
        phrase_plan.append((clean_prose, emo_key, profile["sentence_pause_ms"]))

    return phrase_plan

def compute_audio_rms_envelope(mp3_path: str, samples_per_sec: int = 8) -> list:
    # Extracts normalized 0.0-1.0 speech amplitude envelope for smooth audio-reactive pacing.
    temp_wav = mp3_path + ".rms.wav"
    try:
        subprocess.run(
            ("ffmpeg", "-y", "-i", mp3_path, "-ac", "1", "-ar", "8000", temp_wav),
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=True,
        )
        with wave.open(temp_wav, "rb") as wf:
            raw_bytes = wf.readframes(wf.getnframes())
            pcm = np.frombuffer(raw_bytes, dtype=np.int16).astype(np.float32) / 32768.0
        if pcm.size == 0:
            return [0.5]
        hop = max(1, 8000 // samples_per_sec)
        total_steps = max(1, pcm.size // hop)
        levels = list()
        for step in range(total_steps):
            window = pcm[step * hop : (step + 1) * hop]
            rms_val = float(np.sqrt(np.mean(window ** 2))) if window.size > 0 else 0.0
            levels.append(rms_val)
        max_lvl = max(levels) if levels else 1.0
        if max_lvl < 1e-5:
            return [0.0 for _ in levels]
        return [round(min(1.0, val / max_lvl), 3) for val in levels]
    except Exception:
        return [0.4, 0.75, 0.5, 0.8]
    finally:
        if os.path.exists(temp_wav):
            try:
                os.remove(temp_wav)
            except OSError:
                pass
# ==============================================================================
# PART 3: GUARANTEED VOICE SYNTHESIZER & CONTINUOUS SIDECHAIN SCORE MIXER
# ==============================================================================

NARRATOR_VOICE_PROFILES = {
    "English — Warm Storyteller (Male)": {
        "language": "English",
        "primary": "en-US-AndrewMultilingualNeural",
        "backup": "en-US-BrianMultilingualNeural",
        "gtts_lang": "en",
        "gtts_tld": "com",
        "pitch_shift": 0.96,
    },
    "English — Expressive Narrator (Female)": {
        "language": "English",
        "primary": "en-US-AvaMultilingualNeural",
        "backup": "en-US-EmmaMultilingualNeural",
        "gtts_lang": "en",
        "gtts_tld": "com",
        "pitch_shift": 1.03,
    },
    "English — British Documentary (Male)": {
        "language": "English",
        "primary": "en-GB-RyanNeural",
        "backup": "en-GB-ThomasNeural",
        "gtts_lang": "en",
        "gtts_tld": "co.uk",
        "pitch_shift": 0.95,
    },
    "English — South Asian Cinematic (Female)": {
        "language": "English",
        "primary": "en-IN-NeerjaNeural",
        "backup": "en-GB-SoniaNeural",
        "gtts_lang": "en",
        "gtts_tld": "co.in",
        "pitch_shift": 1.02,
    },
    "Urdu — Natural Storyteller (Male)": {
        "language": "Urdu",
        "primary": "ur-PK-AsadNeural",
        "backup": "ur-IN-SalmanNeural",
        "gtts_lang": "ur",
        "gtts_tld": "com",
        "pitch_shift": 0.97,
    },
    "Urdu — Expressive Narrator (Female)": {
        "language": "Urdu",
        "primary": "ur-PK-UzmaNeural",
        "backup": "ur-IN-GulNeural",
        "gtts_lang": "ur",
        "gtts_tld": "com",
        "pitch_shift": 1.02,
    },
    "Hindi — Natural Storyteller (Male)": {
        "language": "Hindi",
        "primary": "hi-IN-MadhurNeural",
        "backup": "hi-IN-ArjunNeural",
        "gtts_lang": "hi",
        "gtts_tld": "co.in",
        "pitch_shift": 0.97,
    },
    "Hindi — Expressive Narrator (Female)": {
        "language": "Hindi",
        "primary": "hi-IN-SwaraNeural",
        "backup": "hi-IN-AnanyaNeural",
        "gtts_lang": "hi",
        "gtts_tld": "co.in",
        "pitch_shift": 1.02,
    },
}

SCORE_HARMONIES = {
    "emotional": (220.00, 261.63, 329.63, 392.00),
    "tense": (146.83, 174.61, 207.65, 293.66),
    "playful": (261.63, 329.63, 392.00, 493.88),
    "uplifting": (196.00, 246.94, 293.66, 392.00),
    "corporate": (174.61, 220.00, 261.63, 329.63),
    "calm": (164.81, 246.94, 293.66, 369.99),
}

def probe_media_duration(file_path: str) -> float:
    # Returns exact audio or video duration in seconds using ffprobe.
    if not os.path.exists(file_path):
        return 0.0
    try:
        audio = MP3(file_path)
        if audio.info.length > 0.2:
            return round(float(audio.info.length), 3)
    except Exception:
        pass
    res = subprocess.run(
        (
            "ffprobe", "-v", "error",
            "-show_entries", "format=duration",
            "-of", "default=noprint_wrappers=1:nokey=1",
            file_path,
        ),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        return round(float(res.stdout.strip()), 3)
    except ValueError:
        return 3.0

def inspect_audio_loudness(file_path: str) -> tuple:
    # Audio Quality Gate: Measures file size, duration, and mean dB loudness via FFmpeg volumedetect.
    if not os.path.exists(file_path) or os.path.getsize(file_path) < 1000:
        return (False, -91.0, 0.0)
    dur = probe_media_duration(file_path)
    if dur < 0.35:
        return (False, -91.0, dur)
    vol_proc = subprocess.run(
        ("ffmpeg", "-i", file_path, "-af", "volumedetect", "-f", "null", "-"),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    match = re.search(r"mean_volume:\s*([-\d.]+)\s*dB", vol_proc.stderr)
    mean_db = float(match.group(1)) if match else -91.0
    return (mean_db > -52.0, mean_db, dur)

async def _run_edge_tts_async(text: str, voice: str, rate: str, pitch: str, volume: str, out_path: str):
    communicator = edge_tts.Communicate(text=text, voice=voice, rate=rate, pitch=pitch, volume=volume)
    await communicator.save(out_path)

def _synthesize_single_phrase_guaranteed(
    phrase_text: str,
    phrase_emotion: str,
    voice_cfg: dict,
    out_mp3: str,
    archetype_name: str = "The Velvet Narrator (Story & Bedtime • 115 WPM)",
) -> str:
    curve = HUMAN_EMOTION_CURVES.get(phrase_emotion, HUMAN_EMOTION_CURVES["warm"])
    arch = VOICE_ARCHETYPES.get(archetype_name, VOICE_ARCHETYPES["The Velvet Narrator (Story & Bedtime • 115 WPM)"])

    # Blend archetype baseline WPM/pitch with micro-clause emotion
    use_rate = arch["rate"] if phrase_emotion in ("warm", "calm") else curve["edge_rate"]
    use_pitch = arch["pitch"] if phrase_emotion in ("warm", "calm") else curve["edge_pitch"]

    for attempt, neural_voice in enumerate((voice_cfg["primary"], voice_cfg["backup"])):
        try:
            loop = asyncio.new_event_loop()
            asyncio.set_event_loop(loop)
            loop.run_until_complete(
                _run_edge_tts_async(
                    text=phrase_text,
                    voice=neural_voice,
                    rate=use_rate,
                    pitch=use_pitch,
                    volume=curve["edge_volume"],
                    out_path=out_mp3,
                )
            )
            loop.close()
            audible, _, _ = inspect_audio_loudness(out_mp3)
            if audible:
                return "Edge-TTS Neural"
        except Exception:
            time.sleep(0.3 + attempt * 0.3)

    raw_gtts_mp3 = out_mp3 + ".gtts_raw.mp3"
    tts = gTTS(
        text=phrase_text,
        lang=voice_cfg["gtts_lang"],
        tld=voice_cfg["gtts_tld"],
        slow=(phrase_emotion in ("heartbroken", "whisper") or "Velvet" in archetype_name),
    )
    tts.save(raw_gtts_mp3)

    p_factor = round(voice_cfg["pitch_shift"] * curve["ffmpeg_pitch"] * arch["p_mult"], 3)
    t_factor = round((curve["ffmpeg_tempo"] * arch["t_mult"]) / p_factor, 3)
    t_factor = max(0.75, min(1.38, t_factor))
    audio_filter = f"asetrate=24000*{p_factor},aresample=44100,atempo={t_factor}"

    res = subprocess.run(
        ("ffmpeg", "-y", "-i", raw_gtts_mp3, "-af", audio_filter, "-c:a", "libmp3lame", "-b:a", "192k", out_mp3),
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
    )
    if res.returncode != 0 or not inspect_audio_loudness(out_mp3)[0]:
        os.replace(raw_gtts_mp3, out_mp3)
    elif os.path.exists(raw_gtts_mp3):
        os.remove(raw_gtts_mp3)

    return "gTTS Archetype"

def _generate_silence_mp3(duration_sec: float, out_mp3: str):
    subprocess.run(
        (
            "ffmpeg", "-y", "-f", "lavfi", "-i", "anullsrc=r=44100:cl=mono",
            "-t", f"{max(0.08, duration_sec):.3f}",
            "-c:a", "libmp3lame", "-b:a", "192k", out_mp3,
        ),
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        check=True,
    )

def _master_vocal_track(raw_mp3: str, mastered_mp3: str):
    # Masters dialogue to YouTube -14 LUFS standard with -3 dB true-peak ceiling
    filter_chain = (
        "highpass=f=80,"
        "equalizer=f=3200:t=q:w=1.5:g=2.5,"
        "acompressor=threshold=-16dB:ratio=2.6:attack=12:release=110,"
        "loudnorm=I=-14:TP=-3.0:LRA=9"
    )
    proc = subprocess.run(
        ("ffmpeg", "-y", "-i", raw_mp3, "-af", filter_chain, "-c:a", "libmp3lame", "-ar", "44100", "-b:a", "192k", mastered_mp3),
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
    )
    if proc.returncode != 0 or not inspect_audio_loudness(mastered_mp3)[0]:
        os.replace(raw_mp3, mastered_mp3)
    elif os.path.exists(raw_mp3):
        os.remove(raw_mp3)

def synthesize_scene_narration_verified(
    scene: dict,
    scene_index: int,
    voice_profile_name: str,
    language: str,
    work_dir: str,
) -> dict:
    # Synthesizes full emotional narration for one scene with human breath pauses and loudness verification.
    voice_cfg = NARRATOR_VOICE_PROFILES.get(voice_profile_name, NARRATOR_VOICE_PROFILES["English — Warm Storyteller (Male)"])
    raw_narration = str(scene.get("narration") or "").strip()
    base_emotion = str(scene.get("emotion") or "warm").lower()
    final_mp3 = os.path.join(work_dir, f"scene_{scene_index:03d}_voice.mp3")

    phrase_list = decompose_into_human_breath_phrases(raw_narration, base_emotion, language)
    if not phrase_list:
        phrase_list = [("Let us continue the story.", "warm", 300)]

    temp_files = list()
    engine_label = "Edge-TTS Neural"

    for p_idx, (p_text, p_emo, pause_ms) in enumerate(phrase_list):
        p_mp3 = os.path.join(work_dir, f"tmp_v{scene_index:03d}_{p_idx}.mp3")
        engine_label = _synthesize_single_phrase_guaranteed(p_text, p_emo, voice_cfg, p_mp3)
        temp_files.append(p_mp3)

        if p_idx < len(phrase_list) - 1 and pause_ms > 80:
            sil_mp3 = os.path.join(work_dir, f"tmp_s{scene_index:03d}_{p_idx}.mp3")
            _generate_silence_mp3(pause_ms / 1000.0, sil_mp3)
            temp_files.append(sil_mp3)

    merged_raw = os.path.join(work_dir, f"tmp_merged_{scene_index:03d}.mp3")
    if len(temp_files) == 1:
        os.replace(temp_files[0], merged_raw)
    else:
        list_txt = os.path.join(work_dir, f"tmp_concat_{scene_index:03d}.txt")
        with open(list_txt, "w", encoding="utf-8") as lf:
            for tf in temp_files:
                lf.write(f"file '{os.path.abspath(tf).replace(chr(92), '/')}'\n")
        subprocess.run(
            ("ffmpeg", "-y", "-f", "concat", "-safe", "0", "-i", list_txt, "-c", "copy", merged_raw),
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=True,
        )
        for tf in temp_files:
            if os.path.exists(tf):
                try:
                    os.remove(tf)
                except OSError:
                    pass
        if os.path.exists(list_txt):
            try:
                os.remove(list_txt)
            except OSError:
                pass

    _master_vocal_track(merged_raw, final_mp3)
    is_audible, mean_db, dur = inspect_audio_loudness(final_mp3)

    if not is_audible:
        emergency_txt = sanitize_spoken_prose(raw_narration, language) or "Continuing the story."
        tts = gTTS(text=emergency_txt, lang=voice_cfg["gtts_lang"], tld=voice_cfg["gtts_tld"])
        tts.save(final_mp3)
        is_audible, mean_db, dur = inspect_audio_loudness(final_mp3)
        engine_label = "gTTS Direct Verified"

    scene["audio_path"] = final_mp3
    scene["duration"] = max(2.6, dur)
    scene["voice_db"] = mean_db
    scene["voice_engine"] = engine_label
    scene["is_audible"] = is_audible
    scene["rms_envelope"] = compute_audio_rms_envelope(final_mp3)
    return scene

def build_continuous_emotional_score(scenes: list, total_duration: float, out_wav: str):
    mood_votes = {}
    for sc in scenes:
        m = str(sc.get("music_mood") or "emotional").lower()
        mood_votes[m] = mood_votes.get(m, 0) + 1
    chosen_mood = max(mood_votes, key=mood_votes.get) if mood_votes else "emotional"

    custom_folder = os.path.join("assets", "music")
    for ext in ("mp3", "wav", "ogg"):
        candidate = os.path.join(custom_folder, f"{chosen_mood}.{ext}")
        if os.path.exists(candidate):
            subprocess.run(
                ("ffmpeg", "-y", "-stream_loop", "-1", "-i", candidate, "-t", f"{total_duration:.2f}", "-ar", "44100", "-ac", "2", out_wav),
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            if os.path.exists(out_wav) and os.path.getsize(out_wav) > 1000:
                return

    sr = 22050
    dur = max(3.0, total_duration)
    t = np.linspace(0, dur, int(sr * dur), endpoint=False, dtype=np.float32)
    notes = SCORE_HARMONIES.get(chosen_mood, SCORE_HARMONIES["emotional"])

    drift = 1.0 + 0.05 * np.sin(2 * np.pi * (1.0 / max(15.0, dur / 2.0)) * t)
    score = np.zeros_like(t)
    for i, freq in enumerate(notes):
        sway = 0.70 + 0.30 * np.sin(2 * np.pi * (0.12 + i * 0.04) * t)
        score += np.sin(2 * np.pi * (freq * drift) * t) * sway * (0.22 / len(notes))
        score += np.sin(2 * np.pi * (freq * 0.5) * t) * (0.16 / len(notes))

    if chosen_mood in ("playful", "uplifting"):
        bounce = 0.82 + 0.18 * np.sin(2 * np.pi * 2.2 * t)
        score *= bounce

    fade_len = min(int(sr * 1.5), len(score) // 4)
    if fade_len > 0:
        env = np.ones_like(score)
        env[:fade_len] = np.linspace(0.0, 1.0, fade_len)
        env[-fade_len:] = np.linspace(1.0, 0.0, fade_len)
        score *= env

    pcm = np.clip(score * 32767.0, -32767, 32767).astype(np.int16)
    with wave.open(out_wav, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())

# ==============================================================================
# PART 4: 5-TIER SCENIC VISUAL ENGINE, EDITORIAL TABLES & STUDIO UI
# ==============================================================================

def _load_studio_font(size: int, bold: bool = False, language: str = "English") -> ImageFont.FreeTypeFont:
    if language == "Urdu":
        candidates = (
            "/usr/share/fonts/truetype/noto/NotoNastaliqUrdu-Regular.ttf",
            "/usr/share/fonts/truetype/noto/NotoSansArabic-Bold.ttf" if bold else "/usr/share/fonts/truetype/noto/NotoSansArabic-Regular.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        )
    elif language == "Hindi":
        candidates = (
            "/usr/share/fonts/truetype/noto/NotoSansDevanagari-Bold.ttf" if bold else "/usr/share/fonts/truetype/noto/NotoSansDevanagari-Regular.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        )
    else:
        candidates = (
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf" if bold else "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
            "/usr/share/fonts/truetype/noto/NotoSans-Bold.ttf" if bold else "/usr/share/fonts/truetype/noto/NotoSans-Regular.ttf",
            "C:\\Windows\\Fonts\\arialbd.ttf" if bold else "C:\\Windows\\Fonts\\arial.ttf",
        )
    for fp in candidates:
        if os.path.exists(fp):
            try:
                return ImageFont.truetype(fp, size=size)
            except Exception:
                pass
    return ImageFont.load_default()

def generate_instant_story_visual(scene: dict, width: int, height: int, seed: int) -> Image.Image:
    # Generates unique, richly layered atmospheric artwork locally in <50ms per frame (thousands per minute, zero network hangs).
    rng = random.Random(seed)
    mood = str(scene.get("music_mood") or "emotional").lower()
    vis_txt = (str(scene.get("scene_visual") or "") + " " + str(scene.get("search_keywords") or "")).lower()

    palettes = {
        "emotional": ((18, 26, 54), (78, 58, 108), (242, 162, 112)),
        "tense": ((10, 15, 24), (32, 48, 68), (115, 155, 185)),
        "playful": ((24, 62, 98), (64, 148, 178), (255, 212, 118)),
        "uplifting": ((22, 48, 86), (82, 134, 184), (255, 202, 120)),
        "corporate": ((14, 22, 40), (28, 56, 128), (56, 189, 248)),
    }
    top_c, mid_c, glow_c = palettes.get(mood, palettes["emotional"])
    if any(k in vis_txt for k in ("sunset", "golden", "dawn", "fire", "desert", "warm")):
        top_c, mid_c, glow_c = (48, 22, 46), (168, 74, 62), (255, 204, 112)
    elif any(k in vis_txt for k in ("forest", "nature", "garden", "jungle", "tree", "valley")):
        top_c, mid_c, glow_c = (14, 38, 36), (36, 92, 74), (175, 228, 155)
    elif any(k in vis_txt for k in ("night", "star", "moon", "space", "cosmic", "storm")):
        top_c, mid_c, glow_c = (8, 12, 26), (22, 34, 66), (140, 185, 245)

    # Fast NumPy vertical sky gradient
    y_grad = np.linspace(0.0, 1.0, height, dtype=np.float32)[:, None, None]
    c_top = np.array(top_c, dtype=np.float32)[None, None, :]
    c_mid = np.array(mid_c, dtype=np.float32)[None, None, :]
    sky_arr = np.clip(c_top * (1.0 - y_grad) + c_mid * y_grad, 0, 255).astype(np.uint8)
    sky_arr = np.repeat(sky_arr, width, axis=1)
    canvas = Image.fromarray(sky_arr, mode="RGB").convert("RGBA")
    fx = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    draw = ImageDraw.Draw(fx)

    # Celestial orb / light source + volumetric rays
    orb_x = rng.randint(int(width * 0.22), int(width * 0.78))
    orb_y = rng.randint(int(height * 0.24), int(height * 0.52))
    max_r = int(min(width, height) * 0.34)
    for r in range(max_r, 15, -max(12, max_r // 10)):
        alpha = int(38 * (1.0 - r / max_r))
        draw.ellipse((orb_x - r, orb_y - r, orb_x + r, orb_y + r), fill=(*glow_c, alpha))
    draw.ellipse((orb_x - 36, orb_y - 36, orb_x + 36, orb_y + 36), fill=(255, 248, 225, 210))

    # Stars / Fireflies / Particles
    is_rain = any(k in vis_txt for k in ("rain", "storm", "monsoon", "wet"))
    for _ in range(75):
        px, py = rng.randint(0, width), rng.randint(0, int(height * 0.72))
        if is_rain:
            draw.line([(px, py), (px - 7, py + rng.randint(24, 48))], fill=(200, 225, 255, 110), width=2)
        else:
            pr = rng.randint(1, 3)
            draw.ellipse((px - pr, py - pr, px + pr, py + pr), fill=(255, 245, 205, rng.randint(80, 190)))

    # Scene-reactive architectural or natural silhouettes
    horizon = int(height * 0.62)
    is_city = any(k in vis_txt for k in ("city", "lahore", "street", "building", "tower", "room", "clock", "castle"))
    for layer in range(3):
        base_y = horizon + layer * int(height * 0.11)
        shade = tuple(max(6, int(top_c[i] * (0.78 - layer * 0.22))) for i in range(3)) + (255,)
        if is_city and layer >= 1:
            x_cur = 0
            while x_cur < width:
                bw = rng.randint(48, 115)
                bh = rng.randint(60, 195) - layer * 25
                draw.rectangle((x_cur, base_y - bh, x_cur + bw, height), fill=shade)
                if layer == 1 and rng.random() > 0.35:
                    for wy in range(base_y - bh + 14, base_y - 14, 24):
                        draw.rectangle((x_cur + 12, wy, x_cur + 22, wy + 10), fill=(*glow_c, 145))
                x_cur += bw + rng.randint(4, 16)
        else:
            pts = [(0, height)]
            step_x = max(50, width // 14)
            for x in range(0, width + step_x, step_x):
                pts.append((x, base_y - rng.randint(18, 85)))
            pts.append((width, height))
            draw.polygon(pts, fill=shade)

    # Water reflection shimmer if ocean/sea/river/rain mentioned
    if any(k in vis_txt for k in ("sea", "ocean", "river", "lake", "water", "ship", "lighthouse", "rain")):
        water_y = int(height * 0.74)
        draw.rectangle((0, water_y, width, height), fill=(top_c[0], top_c[1], min(255, top_c[2] + 18), 220))
        for ry in range(water_y + 8, height, 14):
            rw = rng.randint(35, 140)
            rx = orb_x + rng.randint(-90, 90) - rw // 2
            draw.line([(rx, ry), (rx + rw, ry)], fill=(*glow_c, 95), width=2)

    out = Image.alpha_composite(canvas, fx).convert("RGB")
    return out.filter(ImageFilter.GaussianBlur(radius=0.6))

def _search_real_story_photo(keywords: str, width: int, height: int):
    # Searches Wikimedia Commons & Openverse for real, crisp HD photography matching the exact story nouns.
    clean_kw = re.sub(r"[^a-zA-Z0-9\s]", "", str(keywords or "")).strip()
    if not clean_kw:
        return None
    headers = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AIStoryStudio/2.0"}
    try:
        api_url = "https://" + "commons.wikimedia.org" + "/w/api.php"
        params = {
            "action": "query",
            "generator": "search",
            "gsrsearch": f"filetype:bitmap {clean_kw}",
            "gsrnamespace": 6,
            "gsrlimit": 5,
            "prop": "imageinfo",
            "iiprop": "url|size",
            "iiurlwidth": max(width, 1280),
            "format": "json",
        }
        r = requests.get(api_url, params=params, headers=headers, timeout=15)
        if r.status_code == 200:
            pages = (r.json().get("query") or {}).get("pages") or {}
            for p_data in pages.values():
                infos = p_data.get("imageinfo") or list()
                if not infos:
                    continue
                u = infos[0].get("thumburl") or infos[0].get("url")
                if not u or u.lower().endswith((".svg", ".tif", ".tiff", ".gif")):
                    continue
                ir = requests.get(u, headers=headers, timeout=18)
                if ir.status_code == 200 and "image" in ir.headers.get("content-type", ""):
                    im = Image.open(io.BytesIO(ir.content)).convert("RGB")
                    t_ratio = width / float(height)
                    c_ratio = im.width / float(im.height)
                    if c_ratio > t_ratio:
                        nw = int(im.height * t_ratio)
                        im = im.crop(((im.width - nw) // 2, 0, (im.width - nw) // 2 + nw, im.height))
                    else:
                        nh = int(im.width / t_ratio)
                        im = im.crop((0, (im.height - nh) // 2, im.width, (im.height - nh) // 2 + nh))
                    return im.resize((width, height), Image.Resampling.LANCZOS)
    except Exception:
        pass
    return None

def acquire_scenic_visual_guaranteed(
    scene: dict,
    width: int,
    height: int,
    seed: int,
    gemini_key: str = "",
    hf_token: str = "",
) -> tuple:
    style_prefix = scene.get("style_prompt") or "cinematic film still"
    raw_visual = scene.get("scene_visual") or "atmospheric landscape"
    full_prompt = f"{style_prefix}, {raw_visual}, rich lighting, zero text, no watermark"
    debug_notes = list()

    # Tier 1: Google Nano Banana (works when billing/image quota is active on Gemini key)
    if gemini_key:
        try:
            g_client = genai.Client(api_key=gemini_key)
            for nb_model, label in (
                ("gemini-2.5-flash-image", "Nano Banana"),
                ("gemini-3.1-flash-image-preview", "Nano Banana 2"),
            ):
                try:
                    resp = g_client.models.generate_content(
                        model=nb_model,
                        contents=f"Generate a clean full-bleed illustration with zero text: {full_prompt[:360]}",
                        config=types.GenerateContentConfig(response_modalities=["IMAGE"]),
                    )
                    for cand in (getattr(resp, "candidates", None) or ()):
                        for part in (getattr(getattr(cand, "content", None), "parts", None) or ()):
                            if getattr(part, "inline_data", None) and part.inline_data.data:
                                pil_img = Image.open(io.BytesIO(part.inline_data.data)).convert("RGB")
                                return pil_img.resize((width, height), Image.Resampling.LANCZOS), label
                except Exception as ge:
                    debug_notes.append(f"{label}: {str(ge)[:45]}")
        except Exception as e:
            debug_notes.append(f"Gemini: {str(e)[:45]}")

    # Tier 2: Free HuggingFace FLUX.1-schnell (works with free hf_... token)
    if hf_token and hf_token.startswith("hf_"):
        try:
            client = InferenceClient(token=hf_token, timeout=15)
            img = client.text_to_image(
                prompt=full_prompt[:360],
                model="black-forest-labs/FLUX.1-schnell",
                width=min(width, 1024),
                height=min(height, 1024),
            )
            if img is not None:
                return img.convert("RGB").resize((width, height), Image.Resampling.LANCZOS), "HuggingFace FLUX"
        except Exception as hfe:
            debug_notes.append(f"HF: {str(hfe)[:45]}")

    # Tier 3: Free Pollinations AI Image Generation (Zero API key required)
    encoded_q = urllib.parse.quote(f"{raw_visual[:180]}, {style_prefix[:80]}, cinematic lighting, no text")
    pub_host = "https://" + "image.pollinations.ai"
    for attempt, mod in enumerate(("flux", "turbo")):
        try:
            p_url = f"{pub_host}/prompt/{encoded_q}?width={min(width, 1280)}&height={min(int(height*1.08), 1380)}&seed={seed+attempt*31}&model={mod}&nologo=true"
            r = requests.get(p_url, headers={"User-Agent": "Mozilla/5.0"}, timeout=35)
            if r.status_code == 200 and "image" in r.headers.get("content-type", ""):
                im = Image.open(io.BytesIO(r.content)).convert("RGB")
                im = im.crop((0, 0, im.width, int(im.height * 0.92)))
                return im.resize((width, height), Image.Resampling.LANCZOS), f"Pollinations ({mod})"
            debug_notes.append(f"Poly {mod}: HTTP {r.status_code}")
        except Exception as pe:
            debug_notes.append(f"Poly {mod}: timeout")
            time.sleep(1.2)

    # Tier 4: Real-World HD Photography Search matching exact story keywords (Zero blank screens)
    kw = scene.get("search_keywords") or " ".join(re.sub(r"[^a-zA-Z\s]", "", raw_visual).split()[:3])
    real_photo = _search_real_story_photo(kw, width, height)
    if real_photo is not None:
        return real_photo, f"HD Story Photo ({kw[:18]})"

    scene["_vis_debug"] = " | ".join(debug_notes)
    return generate_instant_story_visual(scene, width, height, seed), "Procedural Art"

def _render_procedural_scenic_landscape(width: int, height: int, seed: int, mood: str) -> Image.Image:
    # Multi-layered atmospheric horizon & light rays renderer so a frame is never flat or blank.
    rng = random.Random(seed)
    palettes = {
        "emotional": ((16, 24, 48), (64, 52, 92), (235, 155, 110)),
        "tense": ((12, 16, 26), (34, 48, 68), (110, 145, 175)),
        "playful": ((22, 48, 78), (58, 125, 155), (250, 205, 120)),
        "uplifting": ((20, 42, 74), (72, 118, 165), (255, 195, 115)),
        "corporate": ((15, 23, 42), (30, 58, 138), (56, 189, 248)),
    }
    top_c, mid_c, glow_c = palettes.get(mood, palettes["emotional"])
    canvas = Image.new("RGB", (width, height), top_c)
    draw = ImageDraw.Draw(canvas)

    horizon_y = int(height * 0.62)
    for y in range(horizon_y):
        t = y / max(1, horizon_y)
        r = int(top_c[0] + (mid_c[0] - top_c[0]) * t)
        g = int(top_c[1] + (mid_c[1] - top_c[1]) * t)
        b = int(top_c[2] + (mid_c[2] - top_c[2]) * t)
        draw.line([(0, y), (width, y)], fill=(r, g, b))

    sun_x = rng.randint(int(width * 0.25), int(width * 0.75))
    for rad in range(240, 20, -25):
        blend = 1.0 - (rad / 240.0)
        c = tuple(int(mid_c[i] + (glow_c[i] - mid_c[i]) * blend * 0.65) for i in range(3))
        draw.ellipse((sun_x - rad, horizon_y - rad // 2, sun_x + rad, horizon_y + rad // 2), fill=c)

    for layer in range(3):
        pts = [(0, height)]
        base_y = horizon_y + layer * int(height * 0.11)
        shade = tuple(max(8, int(top_c[i] * (0.85 - layer * 0.22))) for i in range(3))
        for x in range(0, width + 80, 80):
            pts.append((x, base_y - rng.randint(15, 65)))
        pts.append((width, height))
        draw.polygon(pts, fill=shade)

    return canvas.filter(ImageFilter.GaussianBlur(radius=1.2))

def generate_story_character_avatar(plan: dict, work_dir: str, gemini_key: str = "", hf_token: str = "") -> str:
    char_name = str(plan.get("lead_character_name") or "Storyteller").strip()
    char_desc = str(plan.get("lead_character_visual") or "expressive cinematic character portrait, warm lighting").strip()
    avatar_path = os.path.join(work_dir, "lead_character_avatar.png")
    if os.path.exists(avatar_path) and os.path.getsize(avatar_path) > 2000:
        return avatar_path
    mock_scene = {
        "style_prompt": "stylized 3D animated character portrait, sharp focus, soft studio backdrop",
        "scene_visual": f"close-up expressive portrait of {char_name}, {char_desc}, warm cinematic rim light, no text",
        "search_keywords": "portrait person warm light",
        "music_mood": "emotional",
    }
    img, _ = acquire_scenic_visual_guaranteed(mock_scene, 384, 384, seed=7741, gemini_key=gemini_key, hf_token=hf_token)
    img.save(avatar_path, "PNG")
    return avatar_path

def compose_scenic_story_frame(
    bg_img: Image.Image,
    narration: str,
    hook_text: str,
    is_vertical: bool,
    language: str = "English",
    word_ratio: float = 1.0,
    voice_amp: float = 0.5,
    speaker_name: str = "",
    avatar_path: str = "",
) -> Image.Image:
    canvas = bg_img.convert("RGBA")
    w, h = canvas.size
    overlay = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)

    if hook_text:
        h_font = _load_studio_font(22 if is_vertical else 21, bold=True, language=language)
        clean_hook = shape_display_typography(hook_text.upper()[:54], language=language)
        hb = draw.textbbox((0, 0), clean_hook, font=h_font)
        hw = min(w - 60, (hb[2] - hb[0]) + 44)
        hx1 = (w - hw) // 2
        hy1 = 44 if is_vertical else 28
        draw.rounded_rectangle((hx1, hy1, hx1 + hw, hy1 + 46), radius=12, fill=(10, 15, 28, 215), outline=(251, 191, 36, 235), width=2)
        draw.text((hx1 + 22, hy1 + 11), clean_hook, font=h_font, fill=(255, 255, 255, 255))

    # Sleek Live Dialogue HUD Box (Bottom safe-zone aligned for both 16:9 and 9:16)
    box_mx = int(w * (0.05 if is_vertical else 0.08))
    box_h = int(h * (0.23 if is_vertical else 0.24))
    box_y2 = h - int(h * (0.14 if is_vertical else 0.05))
    box_y1 = box_y2 - box_h
    box_x1, box_x2 = box_mx, w - box_mx

    draw.rounded_rectangle((box_x1, box_y1, box_x2, box_y2), radius=22, fill=(10, 15, 28, 226), outline=(56, 189, 248, 235), width=3)

    text_x = box_x1 + 24
    if avatar_path and os.path.exists(avatar_path):
        pad = 14
        base_sz = box_h - pad * 2
        pulse_sz = int(base_sz * (1.0 + 0.06 * max(0.0, min(1.0, voice_amp))))
        off = (pulse_sz - base_sz) // 2
        ax, ay = box_x1 + pad - off, box_y1 + pad - off
        av_im = Image.open(avatar_path).convert("RGBA").resize((pulse_sz, pulse_sz), Image.Resampling.LANCZOS)
        mask = Image.new("L", (pulse_sz, pulse_sz), 0)
        ImageDraw.Draw(mask).rounded_rectangle((0, 0, pulse_sz, pulse_sz), radius=16, fill=255)
        overlay.paste(av_im, (ax, ay), mask)
        draw.rounded_rectangle((ax, ay, ax + pulse_sz, ay + pulse_sz), radius=16, outline=(251, 191, 36, 250), width=3)
        text_x = box_x1 + pad + base_sz + 22

    # Speaker Badge + Live Audio Bars
    sp_label = shape_display_typography((speaker_name or "STORY").upper()[:20], language=language)
    sp_font = _load_studio_font(19 if is_vertical else 20, bold=True, language=language)
    sb = draw.textbbox((0, 0), sp_label, font=sp_font)
    sp_w = (sb[2] - sb[0]) + 28
    draw.rounded_rectangle((text_x, box_y1 - 17, text_x + sp_w, box_y1 + 17), radius=10, fill=(251, 191, 36, 255))
    draw.text((text_x + 14, box_y1 - 11), sp_label, font=sp_font, fill=(15, 23, 42, 255))

    for b_i in range(4):
        bh = int(6 + 18 * voice_amp * (0.6 + 0.2 * ((b_i + 1) % 3)))
        bx = text_x + sp_w + 14 + b_i * 7
        draw.rounded_rectangle((bx, box_y1 - bh // 2, bx + 4, box_y1 + bh // 2), radius=2, fill=(56, 189, 248, 240))

    # Live Audio-Synced Word Reveal
    cap_font = _load_studio_font(23 if is_vertical else 24, bold=True if is_vertical else False, language=language)
    raw_clean = sanitize_spoken_prose(narration, language=language)
    words = raw_clean.split()
    vis_words = words[: max(1, int(round(len(words) * word_ratio)))] if words else list()
    avail_px = (box_x2 - 20) - text_x
    wrap_w = max(20, int(avail_px / (12 if is_vertical else 13)))
    lines = textwrap.wrap(" ".join(vis_words), width=wrap_w)[:4]

    cur_y = box_y1 + 28
    step_y = 32 if is_vertical else 35
    for idx_l, ln in enumerate(lines):
        shaped_ln = shape_display_typography(ln, language=language)
        col = (255, 255, 255, 255) if idx_l == len(lines) - 1 else (203, 213, 225, 245)
        draw.text((text_x, cur_y), shaped_ln, font=cap_font, fill=col)
        cur_y += step_y

    return Image.alpha_composite(canvas, overlay).convert("RGB")

def compose_editorial_table_frame(bg_img: Image.Image, scene: dict, idx: int, total: int, is_square: bool, language: str = "English") -> Image.Image:
    w, h = (1080, 1080) if is_square else (1280, 720)
    bg_color = (248, 250, 252) if is_square else (13, 19, 33)
    hdr_color = (15, 23, 42) if is_square else (30, 58, 138)
    canvas = Image.new("RGB", (w, h), bg_color)
    draw = ImageDraw.Draw(canvas)

    hdr_h = 108
    draw.rectangle((0, 0, w, hdr_h), fill=hdr_color)
    draw.rectangle((0, hdr_h, w, hdr_h + 4), fill=(56, 189, 248))

    f_badge = _load_studio_font(17, bold=True, language="English")
    f_title = _load_studio_font(30, bold=True, language=language)
    draw.text((40, 18), f"SLIDE {idx:02d} / {total:02d}", font=f_badge, fill=(125, 211, 252))
    draw.text((40, 48), shape_display_typography(str(scene.get("headline") or f"Insight #{idx}")[:48], language), font=f_title, fill=(255, 255, 255))

    if is_square:
        vis = bg_img.resize((w - 80, 350), Image.Resampling.LANCZOS)
        canvas.paste(vis, (40, hdr_h + 24))
        tx1, ty1, tx2, ty2 = 40, hdr_h + 394, w - 40, h - 76
    else:
        vis = bg_img.resize((490, h - hdr_h - 104), Image.Resampling.LANCZOS)
        canvas.paste(vis, (40, hdr_h + 26))
        tx1, ty1, tx2, ty2 = 555, hdr_h + 26, w - 40, h - 78

    headers = list(scene.get("table_headers") or ("Dimension", "Key Insight"))[:3]
    rows = list(scene.get("table_rows") or (("Core Driver", sanitize_spoken_prose(scene.get("narration", ""))[:36]),))[:3]
    cols = max(1, len(headers))
    cw = (tx2 - tx1) // cols
    rh = min(92, (ty2 - ty1) // (len(rows) + 1))

    f_th = _load_studio_font(20, bold=True, language=language)
    f_td = _load_studio_font(18, bold=False, language=language)
    draw.rounded_rectangle((tx1, ty1, tx2, ty1 + rh - 6), radius=10, fill=(37, 99, 235))
    for c_i, h_txt in enumerate(headers):
        draw.text((tx1 + c_i * cw + 14, ty1 + 16), shape_display_typography(str(h_txt)[:22], language), font=f_th, fill=(255, 255, 255))

    for r_i, row in enumerate(rows):
        ry = ty1 + (r_i + 1) * rh
        r_fill = (255, 255, 255) if is_square else (24, 34, 54)
        t_fill = (15, 23, 42) if is_square else (241, 245, 249)
        draw.rounded_rectangle((tx1, ry, tx2, ry + rh - 6), radius=8, fill=r_fill, outline=(148, 163, 184), width=1)
        for c_i in range(cols):
            raw_cell = str(row[c_i]) if c_i < len(row) else "—"
            wrapped = textwrap.fill(raw_cell, width=max(12, cw // 12))
            shaped_cell = "\n".join(shape_display_typography(part_ln, language) for part_ln in wrapped.splitlines())
            draw.text((tx1 + c_i * cw + 14, ry + 13), shaped_cell, font=f_td, fill=t_fill)

    # <-- PASTE HERE (replaces the old takeaway footer block) -->
    swipe_cue = str(scene.get("swipe_cue") or "").strip()
    takeaway = str(scene.get("key_takeaway") or "").strip()
    footer_msg = f"{swipe_cue}   |   {takeaway}" if (swipe_cue and takeaway) else (swipe_cue or takeaway)
    if footer_msg:
        draw.rectangle((0, h - 62, w, h), fill=hdr_color)
        draw.text((40, h - 43), shape_display_typography(footer_msg[:72], language), font=_load_studio_font(19, bold=True, language=language), fill=(251, 191, 36))

    return canvas

def verify_final_broadcast_mp4(video_path: str) -> dict:
    if not os.path.exists(video_path) or os.path.getsize(video_path) < 10000:
        return {"passed": False, "mean_db": -91.0, "duration": 0.0}
    probe = subprocess.run(
        ("ffprobe", "-v", "error", "-show_entries", "stream=codec_type:format=duration", "-of", "json", video_path),
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
    )
    has_v = '"codec_type": "video"' in probe.stdout
    has_a = '"codec_type": "audio"' in probe.stdout
    audible, mean_db, dur = inspect_audio_loudness(video_path)
    return {"passed": has_v and has_a and audible and dur > 1.0, "mean_db": mean_db, "duration": dur}

st.set_page_config(page_title="AI Story & Visual Studio", page_icon="🎬", layout="wide")
st.title("🎬 AI Story & Visual Studio")
st.caption("Connected Human Storytelling • Verified Emotional Voiceover • 5-Tier Scenic Visuals • Explainer Tables & LinkedIn Designer")

with st.sidebar:
    st.header("1. Platform & Runtime (Up to 60 Min)")
    selected_mode = st.selectbox("Select Platform Format", tuple(STUDIO_MODES.keys()))
    mode_cfg = STUDIO_MODES[selected_mode]

    if mode_cfg["is_static"]:
        slide_count = st.slider("LinkedIn Slides Count", 3, 10, 5)
        target_minutes = 1.0
    else:
        slide_count = 5
        dur_choices = {
            "30 Seconds (Quick Hook)": 0.5,
            "1.5 Minutes (Standard Short)": 1.5,
            "5 Minutes (Mini-Episode)": 5.0,
            "15 Minutes (YouTube Feature)": 15.0,
            "30 Minutes (Deep Documentary)": 30.0,
            "60 Minutes (Full 1-Hour Unbroken Movie)": 60.0,
        }
        dur_lbl = st.selectbox("Target Video Length", tuple(dur_choices.keys()), index=1)
        target_minutes = dur_choices[dur_lbl]

    st.header("2. Autonomous AI Director")
    auto_director = st.checkbox("🧠 Auto-Detect Genre, Tone & Visual Style", value=True)
    if not auto_director:
        selected_genre = st.selectbox("Manual Genre", tuple(VIDEO_GENRES.keys()))
        art_style = st.selectbox("Manual Art Direction", tuple(VISUAL_ART_STYLES.keys()))
        voice_archetype = st.selectbox("Manual Vocal Archetype", tuple(VOICE_ARCHETYPES.keys()))
    else:
        selected_genre = "2. Narrative Storytelling (Fiction & Bedtime)"
        art_style = "Cinematic Photorealistic Film"
        voice_archetype = "The Velvet Narrator (Story & Bedtime • 115 WPM)"

    voice_profile = st.selectbox("3. Narrator Language & Accent", tuple(NARRATOR_VOICE_PROFILES.keys()))
    enable_score = st.checkbox("Continuous Sidechain Musical Score", value=True, disabled=mode_cfg["is_static"])

    with st.expander("API Keys (Optional)"):
        gemini_key = st.text_input("Gemini API Key", value=os.environ.get("GEMINI_API_KEY", ""), type="password")
        groq_key = st.text_input("Groq API Key", value=os.environ.get("GROQ_API_KEY", ""), type="password")
        hf_token = st.text_input("HuggingFace Token (hf_...)", value=os.environ.get("IMAGE_API_KEY", ""), type="password")

p_cols = st.columns(6)
preset_keys = ("Explainer", "Story", "Documentary", "Comedy", "Motivational", "Listicle")
preset_labels = ("📊 Explainer", "📖 Story", "🎞️ Documentary", "😂 Comedy", "🔥 Motivational", "🏆 Listicle")
for idx_p, (pk, pl) in enumerate(zip(preset_keys, preset_labels)):
    if p_cols[idx_p].button(pl, use_container_width=True):
        st.session_state["studio_idea"] = PRESET_IDEAS[pk]

idea_input = st.text_area(
    "💡 Just describe your story, lesson, or video idea—the AI will automatically detect the intent, voice acting, and live visuals:",
    value=st.session_state.get("studio_idea", ""),
    height=95,
)
if st.button("🚀 Generate Complete Verified Production", type="primary", use_container_width=True):
    if not idea_input.strip():
        st.warning("Please enter an idea or click one of the presets above.")
        st.stop()

    work_dir = os.path.abspath("studio_productions")
    os.makedirs(work_dir, exist_ok=True)
    progress_bar = st.progress(3, text="Step 1/4: AI Director analyzing story intent & emotional tone...")
    status_log = st.empty()

    try:
        if auto_director:
            intent_cfg = auto_detect_production_intent(idea_input.strip(), gemini_key.strip(), groq_key.strip(), hf_token.strip())
            selected_genre = intent_cfg["detected_genre"]
            voice_archetype = intent_cfg["detected_archetype"]
            art_style = intent_cfg["detected_style"]
            st.info(f"🧠 **AI Director Auto-Configured:** `{selected_genre}` • `{voice_archetype.split(' (')[0]}` • `{art_style}` — *{intent_cfg.get('intent_summary', '')}*")

        lang_selected = NARRATOR_VOICE_PROFILES[voice_profile]["language"]
        plan = build_connected_production_script(
            idea=idea_input.strip(),
            mode_name=selected_mode,
            genre_name=selected_genre,
            art_style_name=art_style,
            language=lang_selected,
            target_minutes=target_minutes,
            slide_count=slide_count,
            gemini_key=gemini_key.strip(),
            groq_key=groq_key.strip(),
            hf_token=hf_token.strip(),
            progress_cb=lambda msg: status_log.info(f"🧠 {msg}"),
        )

        scenes = plan.get("scenes") or list()
        if not scenes:
            raise RuntimeError("No scenes were generated. Please try again.")

        w, h = mode_cfg["width"], mode_cfg["height"]
        is_vert = h > w
        is_sq = w == h
        is_table_mode = plan.get("is_table_layout", False)
        base_seed = random.randint(10000, 99999)

        avatar_file = ""
        if not is_table_mode and not mode_cfg["is_static"] and plan.get("layout_type") != "motivational":
            avatar_file = generate_story_character_avatar(plan, work_dir, gemini_key=gemini_key.strip(), hf_token=hf_token.strip())

        def _process_single_scene_fast(sc_obj: dict) -> dict:
            s_num = sc_obj["scene_number"]
            clip_file = os.path.join(work_dir, f"scene_{s_num:03d}.mp4")
            png_file = os.path.join(work_dir, f"frame_{s_num:03d}.png")

            if not mode_cfg["is_static"]:
                sc_obj = synthesize_scene_narration_verified(sc_obj, s_num, voice_profile, lang_selected, work_dir)

            raw_img, vis_src = acquire_scenic_visual_guaranteed(
                sc_obj, w, h, seed=base_seed + s_num * 97, gemini_key=gemini_key.strip(), hf_token=hf_token.strip()
            )
            sc_obj["_vis_src"] = vis_src

            if is_table_mode:
                final_card = compose_editorial_table_frame(raw_img, sc_obj, s_num, len(scenes), is_square=is_sq, language=lang_selected)
                final_card.save(png_file, "PNG")
                sc_obj["_png"] = png_file
                if not mode_cfg["is_static"]:
                    dur = float(sc_obj.get("duration", 3.5))
                    subprocess.run(
                        ("ffmpeg", "-y", "-threads", "1", "-loop", "1", "-i", png_file, "-i", sc_obj["audio_path"], "-vf", "fps=24,format=yuv420p", "-c:v", "libx264", "-preset", "ultrafast", "-crf", "23", "-c:a", "aac", "-ar", "44100", "-ac", "2", "-b:a", "192k", "-t", str(dur), clip_file),
                        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True,
                    )
                    sc_obj["_clip"] = os.path.abspath(clip_file).replace(chr(92), "/")
            else:
                top_badge = str(sc_obj.get("rank_badge") or (plan.get("hook_line", "") if s_num <= 2 else "")).strip()
                sp_name = sc_obj.get("speaker_label") or plan.get("lead_character_name") or "Story"
                dur = float(sc_obj.get("duration", 3.5))
                env = list(sc_obj.get("rms_envelope") or (0.4, 0.8, 0.5, 0.7))
                stage_txts = list()
                for st_i, w_rat in enumerate((0.35, 0.70, 1.00)):
                    amp = float(env[min(len(env) - 1, int(w_rat * (len(env) - 1)))])
                    st_im = compose_scenic_story_frame(
                        raw_img, sc_obj.get("narration", ""), hook_text=top_badge, is_vertical=is_vert,
                        language=lang_selected, word_ratio=w_rat, voice_amp=amp,
                        speaker_name=sp_name, avatar_path=avatar_file,
                    )
                    st_png = os.path.join(work_dir, f"frame_{s_num:03d}_s{st_i}.png")
                    st_im.save(st_png, "PNG")
                    stage_txts.append((st_png, max(0.3, dur / 3.0)))
                    if st_i == 2:
                        st_im.save(png_file, "PNG")
                        sc_obj["_png"] = png_file

                seq_file = os.path.join(work_dir, f"seq_{s_num:03d}.txt")
                with open(seq_file, "w", encoding="utf-8") as sf:
                    for sp_p, sp_d in stage_txts:
                        sf.write(f"file '{os.path.abspath(sp_p).replace(chr(92), '/')}'\n")
                        sf.write(f"duration {sp_d:.3f}\n")
                    sf.write(f"file '{os.path.abspath(stage_txts[-1][0]).replace(chr(92), '/')}'\n")

                subprocess.run(
                    ("ffmpeg", "-y", "-threads", "1", "-f", "concat", "-safe", "0", "-i", seq_file, "-i", sc_obj["audio_path"], "-vf", "fps=24,format=yuv420p", "-c:v", "libx264", "-preset", "ultrafast", "-crf", "23", "-c:a", "aac", "-ar", "44100", "-ac", "2", "-b:a", "192k", "-t", str(dur), clip_file),
                    stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True,
                )
                sc_obj["_clip"] = os.path.abspath(clip_file).replace(chr(92), "/")
            return sc_obj

        import gc
        live_feed_box = st.container()
        completed_map = {}
        with ThreadPoolExecutor(max_workers=2) as pool:
            futures = {pool.submit(_process_single_scene_fast, sc): sc["scene_number"] for sc in scenes}
            done_cnt = 0
            for fut in as_completed(futures):
                res_sc = fut.result()
                completed_map[res_sc["scene_number"]] = res_sc
                done_cnt += 1
                pct = 15 + int((done_cnt / len(scenes)) * 75)
                progress_bar.progress(pct, text=f"⚡ Real-Time Engine: {done_cnt}/{len(scenes)} scenes rendered...")
                if done_cnt <= 2 or done_cnt % 6 == 0:
                    with live_feed_box:
                        st.image(res_sc["_png"], caption=f"Live Scene #{res_sc['scene_number']}: {sanitize_spoken_prose(res_sc.get('narration', ''))[:85]}", width=420)
                if done_cnt % 8 == 0:
                    gc.collect()

        ordered_scenes = [completed_map[i] for i in sorted(completed_map.keys())]
        slide_pngs = [s["_png"] for s in ordered_scenes if "_png" in s]
        clip_paths = [s["_clip"] for s in ordered_scenes if "_clip" in s]
        total_runtime = sum(float(s.get("duration", 3.5)) for s in ordered_scenes)
        audible_clips = sum(1 for s in ordered_scenes if s.get("is_audible"))
        visual_sources = {s.get("_vis_src", "Instant Scenic") for s in ordered_scenes}

        if mode_cfg["is_static"]:
            zip_path = os.path.join(work_dir, "linkedin_editorial_deck.zip")
            pdf_path = os.path.join(work_dir, "linkedin_carousel.pdf")
            pil_slides = [Image.open(sp).convert("RGB") for sp in slide_pngs if os.path.exists(sp)]
            if pil_slides:
                pil_slides[0].save(pdf_path, "PDF", resolution=150.0, save_all=True, append_images=pil_slides[1:])
            with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
                for sp in slide_pngs:
                    zf.write(sp, os.path.basename(sp))
                if os.path.exists(pdf_path):
                    zf.write(pdf_path, "linkedin_carousel.pdf")
            progress_bar.progress(100, text="🎉 LinkedIn 4:5 Editorial Carousel Ready!")
            st.success(f"💼 **{plan.get('title', 'Visual Presentation')}** ({len(slide_pngs)} Slides • PDF + PNGs)")
            with open(zip_path, "rb") as f:
                st.download_button("⬇️ Download All LinkedIn Slides + PDF (ZIP)", f, "linkedin_editorial_deck.zip", "application/zip", type="primary")
        else:
            progress_bar.progress(93, text="Step 4/4: Stitching unbroken master video & -14 LUFS sidechain audio...")
            concat_file = os.path.join(work_dir, "concat_list.txt")
            with open(concat_file, "w", encoding="utf-8") as cf:
                for cp in clip_paths:
                    cf.write(f"file '{cp}'\n")

            merged_video = os.path.join(work_dir, "merged_vox.mp4")
            subprocess.run(("ffmpeg", "-y", "-f", "concat", "-safe", "0", "-i", concat_file, "-c", "copy", merged_video), stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)

            final_video = os.path.join(work_dir, "final_story_production.mp4")
            if enable_score:
                score_wav = os.path.join(work_dir, "continuous_score.wav")
                build_continuous_emotional_score(ordered_scenes, total_runtime + 1.0, score_wav)
                bgm_gain = float(plan.get("bgm_vol", 0.15))
                filter_complex = (
                    f"[0:a]asplit=2[vox][sc];"
                    f"[1:a]volume={bgm_gain}[bgm];"
                    f"[bgm][sc]sidechaincompress=threshold=0.015:ratio=8:attack=25:release=350[ducked];"
                    f"[vox][ducked]amix=inputs=2:duration=first:weights=1 0.35:normalize=0[aout]"
                )
                subprocess.run(
                    ("ffmpeg", "-y", "-threads", "2", "-i", merged_video, "-i", score_wav, "-filter_complex", filter_complex, "-map", "0:v", "-map", "[aout]", "-c:v", "copy", "-c:a", "aac", "-b:a", "192k", final_video),
                    stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True,
                )
            else:
                os.replace(merged_video, final_video)

            bqa = verify_final_broadcast_mp4(final_video)
            progress_bar.progress(100, text="🎉 Unbroken Production Verified & Complete!")
            q1, q2, q3, q4 = st.columns(4)
            q1.metric("Gate 1: Auto-Director", selected_genre.split(". ")[-1][:18], f"{len(ordered_scenes)} scenes")
            q2.metric("Gate 2: Vocal Acting", f"{audible_clips}/{len(ordered_scenes)} Audible", f"{bqa.get('mean_db', -91)} dB")
            q3.metric("Gate 3: Live Visuals", ", ".join(visual_sources)[:22], f"{len(ordered_scenes)} unique")
            q4.metric("Gate 4: Unbroken MP4", "PASS" if bqa.get("passed") else "CHECK", f"{round(bqa.get('duration', 0)/60, 1)} min")

            st.success(f"🎉 **{plan.get('title', 'Production')}** is ready!")
            st.video(final_video)
            with open(final_video, "rb") as vf:
                st.download_button("⬇️ Download Unbroken Master MP4", vf, "final_story_production.mp4", "video/mp4", type="primary")

    except Exception as exc:
        st.error(f"Production paused: {exc}")
        st.code(traceback.format_exc())
