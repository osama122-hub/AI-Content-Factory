import json
import os
import random
import shutil
import tempfile
import streamlit as st

from script_engine import generate_production_script, CONTENT_BLUEPRINTS
from voice_engine import generate_scene_voices
from video_motion_engine import generate_cast_sheets, generate_scene_videos, render_single_scene_clip
from assembly_engine import assemble_final_movie

st.set_page_config(page_title="AI Studio Content Factory", page_icon="🎬", layout="wide")
st.title("🎬 AI Studio Content Factory")
st.caption("Create Brand Commercials, AI Short Films, 3D/2D Cartoons, Anime, and Explainers in English, Urdu, or Hindi — from one short idea.")

with st.sidebar:
    st.header("🔑 API & Compute Keys")
    default_gemini = ""
    default_groq = ""
    default_img = ""
    try:
        default_gemini = st.secrets.get("GEMINI_API_KEY", "")
        default_groq = st.secrets.get("GROQ_API_KEY", "")
        default_img = st.secrets.get("IMAGE_API_KEY", "")
    except Exception:
        default_gemini = os.environ.get("GEMINI_API_KEY", "")
        default_groq = os.environ.get("GROQ_API_KEY", "")
        default_img = os.environ.get("IMAGE_API_KEY", "")

    api_key = st.text_input("Google AI Studio Key (Free)", value=default_gemini, type="password")
    groq_api_key = st.text_input("Backup: Groq API Key (Optional Free)", value=default_groq, type="password")
    image_api_key = st.text_input("Free Image Key (Pollinations sk_... or HF hf_...)", value=default_img, type="password")
    colab_gpu_url = st.text_input("Optional: Colab T4 GPU URL", placeholder="https://xxxx.trycloudflare.com", help="Leave empty to run 100% standalone on cloud CPU, or paste Colab URL for SVD + IP-Adapter GPU diffusion.")

    st.divider()
    st.header("🎨 Format & Genre")
    content_type = st.selectbox("Content Format", tuple(CONTENT_BLUEPRINTS.keys()))
    visual_style = st.selectbox(
        "Visual Art Style",
        (
            "Vibrant 3D Pixar-style animation",
            "Hollywood blockbuster live-action cinematic",
            "High-energy commercial product cinematography",
            "Modern 2D Anime action style",
            "Classic 2D Saturday-morning cartoon illustration",
            "Bollywood dramatic colorful cinema",
            "Sleek futuristic 3D tech motion design",
        ),
    )
    language = st.selectbox("Language", ("English", "Urdu", "Hindi"))
    voice_accent = st.selectbox("English Accent", ("Global (Multilingual)", "South Asian / Desi English", "British Cinematic"))
    aspect_ratio = st.selectbox("Aspect Ratio", ("16:9", "9:16", "1:1"))
    num_scenes = st.slider("Number of Shots", min_value=4, max_value=8, value=5)

    st.divider()
    burn_subtitles = st.checkbox("Burn Cinema Subtitles", value=True)
    add_ambience = st.checkbox("Add Reactive SFX & Audio Ducking", value=True)

# --- Idea Prompt Box + Quick Preset Ideas ---
preset_col1, preset_col2, preset_col3 = st.columns(3)
with preset_col1:
    if st.button("🍔 Brand Ad Preset", use_container_width=True):
        st.session_state["preset_idea"] = "A young rider in Islamabad races through rainy evening traffic on a glowing neon bike to deliver a steaming hot spicy smash burger right on time."
with preset_col2:
    if st.button("⛵ Short Film Preset", use_container_width=True):
        st.session_state["preset_idea"] = "On a stormy midnight coast, an aging lighthouse keeper named Thomas climbs the spiral stairs to tend the brass lantern, while rescue volunteer Clara brings warm soup—until a crimson flare pierces the fog."
with preset_col3:
    if st.button("🦸 3D Cartoon Preset", use_container_width=True):
        st.session_state["preset_idea"] = "A tiny clumsy robot chef in a futuristic kitchen accidentally invents a floating glowing cupcake that makes everyone who eats it bounce like a rubber ball."

idea = st.text_area(
    "💡 Enter your concept, brand brief, or story idea:",
    value=st.session_state.get("preset_idea", ""),
    placeholder="Describe any brand video, short film, cartoon, or explainer in 1-3 sentences...",
    height=105,
)

btn_col1, btn_col2 = st.columns((1, 1))
with btn_col1:
    prep_btn = st.button("1️⃣ Generate Script, Voices & Cast Sheet", use_container_width=True)
with btn_col2:
    full_btn = st.button("🎬 One-Click Full Auto Production", type="primary", use_container_width=True)

def _run_stage_1_and_2():
    if not api_key.strip() and not groq_api_key.strip():
        st.error("Please enter your free Google AI Studio Key (or Groq Key) in the sidebar.")
        st.stop()
    if not idea.strip():
        st.warning("Please enter an idea or click one of the presets above.")
        st.stop()

    if "work_dir" in st.session_state and os.path.exists(st.session_state["work_dir"]):
        shutil.rmtree(st.session_state["work_dir"], ignore_errors=True)

    work_dir = tempfile.mkdtemp(prefix="ai_factory_")
    st.session_state["work_dir"] = work_dir

    with st.status("🧠 Stage 1 & 2: Directing Script, Voices & Locking Cast Identity...", expanded=True) as st_box:
        st_box.write("📝 Writing multi-shot screenplay & locking character bible...")
        script_data = generate_production_script(
            idea=idea.strip(),
            style=visual_style,
            content_type=content_type,
            language=language,
            aspect_ratio=aspect_ratio,
            num_scenes=num_scenes,
            api_key=api_key.strip(),
            groq_api_key=groq_api_key.strip(),
        )
        st_box.write(f"✅ Script generated via **{script_data.get('script_engine_used', 'AI Director')}**: *{script_data.get('title', 'Untitled')}*")

        st_box.write("🎙️ Synthesizing character-locked neural voices...")
        script_data = generate_scene_voices(
            script_data=script_data,
            output_dir=work_dir,
            voice_accent=voice_accent,
        )

        st_box.write("🎭 Generating Master Character Reference Sheet...")
        script_data = generate_cast_sheets(
            script_data=script_data,
            output_dir=work_dir,
            api_key=api_key.strip(),
            image_api_key=image_api_key.strip().strip("'\""),
            colab_gpu_url=colab_gpu_url.strip(),
        )
        st_box.update(label="✅ Script, Voices & Cast Ready!", state="complete", expanded=False)

    st.session_state["script_data"] = script_data
    st.session_state.pop("final_mp4", None)

def _run_stage_3_and_4():
    script_data = st.session_state["script_data"]
    work_dir = st.session_state["work_dir"]
    scenes = list(script_data.get("scenes") or ())

    progress_bar = st.progress(0, text="Starting Stage 3: Visual & Motion Production...")
    live_header = st.subheader("🎥 Real-Time Scene Monitor (Streaming Live)")
    cols = st.columns(2)
    slots = list()
    for i, sc in enumerate(scenes):
        with cols[i % 2]:
            slot = st.empty()
            with slot.container(border=True):
                st.markdown(f"**Shot {sc['scene_number']}** — `{sc.get('active_speaker', 'Narrator')}`")
                st.caption(f"⏳ Rendering: *{sc.get('dialogue', '')}*")
            slots.append(slot)

    def on_progress(idx, total, msg):
        pct = int(((idx + 1) / max(1, total)) * 80)
        progress_bar.progress(pct, text=msg)
        for done_i in range(idx):
            done_sc = script_data["scenes"][done_i]
            clip = done_sc.get("video_clip_path", "")
            if clip and os.path.exists(clip):
                with slots[done_i].container(border=True):
                    st.markdown(f"**Shot {done_sc['scene_number']}** — `{done_sc.get('active_speaker', 'Narrator')}` ✅")
                    st.write(f"*{done_sc.get('dialogue', '')}*")
                    st.video(clip)

    script_data = generate_scene_videos(
        script_data=script_data,
        output_dir=work_dir,
        colab_gpu_url=colab_gpu_url.strip(),
        api_key=api_key.strip(),
        image_api_key=image_api_key.strip().strip("'\""),
        progress_callback=on_progress,
    )

    for i, done_sc in enumerate(script_data.get("scenes", ())):
        clip = done_sc.get("video_clip_path", "")
        if clip and os.path.exists(clip):
            with slots[i].container(border=True):
                st.markdown(f"**Shot {done_sc['scene_number']}** — `{done_sc.get('active_speaker', 'Narrator')}` ✅")
                st.write(f"*{done_sc.get('dialogue', '')}*")
                st.video(clip)

    progress_bar.progress(90, text="✂️ Stage 4/4: Assembling master cinema cut, audio ducking & transitions...")
    final_mp4 = assemble_final_movie(
        script_data=script_data,
        output_dir=work_dir,
        burn_subtitles=burn_subtitles,
        add_ambience=add_ambience,
    )
    progress_bar.progress(100, text="🎉 Production Complete!")
    st.session_state["script_data"] = script_data
    st.session_state["final_mp4"] = final_mp4

if prep_btn:
    try:
        _run_stage_1_and_2()
    except Exception as e:
        st.error(f"Error: {e}")

if full_btn:
    try:
        _run_stage_1_and_2()
        _run_stage_3_and_4()
    except Exception as e:
        st.error(f"Pipeline halted: {e}")

# --- Display Cast Sheet & Storyboard Approval Board ---
if "script_data" in st.session_state:
    script_data = st.session_state["script_data"]
    st.divider()
    st.subheader(f"📜 Production Manifest: {script_data.get('title', 'Untitled')}")
    st.caption(f"**Format:** {script_data.get('content_type', '')} | **Language:** {script_data.get('language', 'English')} | **Style Lock:** {script_data.get('style_prefix', '')}")

    cast_images = script_data.get("cast_images") or {}
    if cast_images:
        st.markdown("### 🎭 Locked Character Cast Sheet")
        cast_cols = st.columns(max(1, len(cast_images)))
