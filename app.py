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
st.caption("Turn any short idea into a fully expanded Brand Ad, Short Film, 3D/2D Cartoon, Anime, or Explainer in English, Urdu, or Hindi.")

with st.sidebar:
    st.header("🔑 API & Compute Keys")
    default_gemini, default_groq, default_img = "", "", ""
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
    colab_gpu_url = st.text_input("Optional: Colab T4 GPU URL", placeholder="https://xxxx.trycloudflare.com")

    st.divider()
    st.header("🎨 Format & Story Depth")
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
    num_scenes = st.slider("Story Expansion Length (Scenes)", min_value=4, max_value=16, value=8, help="Use 5-6 for quick ads/reels, 8-10 for standard stories, or 12-16 for full expanded short films.")

    st.divider()
    burn_subtitles = st.checkbox("Burn Cinema Subtitles", value=True)
    add_ambience = st.checkbox("Add Reactive SFX & Audio Ducking", value=True)

# --- Master Final Cut Player (Pinned at Top Immediately When Ready) ---
if "final_mp4" in st.session_state and os.path.exists(st.session_state["final_mp4"]):
    script_data = st.session_state["script_data"]
    final_mp4 = st.session_state["final_mp4"]

    st.success(f"🎉 Master Production Ready: **{script_data.get('title', 'Finished Production')}**")
    v_col, m_col = st.columns((3, 2))
    with v_col:
        st.video(final_mp4)
        with open(final_mp4, "rb") as f:
            st.download_button(
                "⬇️ Download Final Master MP4",
                data=f,
                file_name=f"{script_data.get('title', 'ai_production').replace(' ', '_').lower()}.mp4",
                mime="video/mp4",
                type="primary",
                use_container_width=True,
            )

    with m_col:
        st.markdown(f"**Synopsis:** {script_data.get('synopsis', '')}")
        st.markdown(f"**Style Lock:** `{script_data.get('style_prefix', '')}`")
        st.markdown(f"**Lighting Lock:** `{script_data.get('lighting_lock', '')}`")
        st.download_button(
            "📄 Download Production Manifest (JSON)",
            data=json.dumps(script_data, indent=2),
            file_name="project_manifest.json",
            mime="application/json",
            use_container_width=True,
        )
    st.divider()

# --- Idea Prompt Box + Quick Presets ---
p_col1, p_col2, p_col3 = st.columns(3)
with p_col1:
    if st.button("🍔 Brand Ad Preset", use_container_width=True):
        st.session_state["preset_idea"] = "Zain, a 24-year-old rider in Islamabad, races through rain-slicked neon streets on his electric bike to deliver a steaming hot smash burger to Sara before the countdown timer hits zero."
with p_col2:
    if st.button("⛵ Short Film Preset", use_container_width=True):
        st.session_state["preset_idea"] = "During a pitch-black midnight storm on a rocky coast, aging lighthouse keeper Thomas tends his brass lantern with rescue volunteer Clara—until a crimson distress flare pierces the fog and a wooden fishing boat emerges."
with p_col3:
    if st.button("🦸 3D Cartoon Preset", use_container_width=True):
        st.session_state["preset_idea"] = "Inside a futuristic bakery, tiny silver robot chef Pip drops a glowing star-berry into his batter, making Chef Maya bounce like a rubber ball until Pip rescues her with a giant marshmallow net."

idea = st.text_area(
    "💡 Enter your concept, brand brief, or story idea (AI will expand it across all scenes):",
    value=st.session_state.get("preset_idea", ""),
    placeholder="Enter a 1-3 sentence idea—the AI Director will expand it into a complete multi-act screenplay...",
    height=100,
)

b_col1, b_col2 = st.columns((1, 1))
with b_col1:
    prep_btn = st.button("1️⃣ Expand Story, Voices & Cast Sheet", use_container_width=True)
with b_col2:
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

    with st.status(f"🧠 Expanding your idea into a {num_scenes}-scene screenplay & locking cast...", expanded=True) as st_box:
        st_box.write("📝 Writing expanded multi-act screenplay...")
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
        st_box.write(f"✅ Expanded into **{len(script_data.get('scenes', ()))} scenes**: *{script_data.get('title', 'Untitled')}*")

        st_box.write("🎙️ Synthesizing character-locked neural voices...")
        script_data = generate_scene_voices(script_data=script_data, output_dir=work_dir, voice_accent=voice_accent)

        st_box.write("🎭 Generating Master Character Reference Sheet...")
        script_data = generate_cast_sheets(
            script_data=script_data,
            output_dir=work_dir,
            api_key=api_key.strip(),
            image_api_key=image_api_key.strip().strip("'\""),
            colab_gpu_url=colab_gpu_url.strip(),
        )
        st_box.update(label="✅ Expanded Script, Voices & Cast Ready!", state="complete", expanded=False)

    st.session_state["script_data"] = script_data
    st.session_state.pop("final_mp4", None)

def _run_stage_3_and_4():
    script_data = st.session_state["script_data"]
    work_dir = st.session_state["work_dir"]
    scenes = list(script_data.get("scenes") or ())

    progress_bar = st.progress(0, text="Starting Stage 3: Rendering Moving Scenes...")
    st.subheader("🎥 Real-Time Scene Monitor (Streaming Live)")
    cols = st.columns(2)
    slots = list()
    for i, sc in enumerate(scenes):
        with cols[i % 2]:
            slot = st.empty()
            with slot.container(border=True):
                st.markdown(f"**Shot {sc['scene_number']}** — `{sc.get('active_speaker', 'Narrator')}`")
                st.caption(f"⏳ Queued: *{sc.get('dialogue', '')}*")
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

    progress_bar.progress(90, text="✂️ Stage 4/4: Stitching master MP4, subtitles & sound design...")
    final_mp4 = assemble_final_movie(
        script_data=script_data,
        output_dir=work_dir,
        burn_subtitles=burn_subtitles,
        add_ambience=add_ambience,
    )
    progress_bar.progress(100, text="🎉 Master Film Exported!")
    st.session_state["script_data"] = script_data
    st.session_state["final_mp4"] = final_mp4
    st.rerun()

if prep_btn:
    try:
        _run_stage_1_and_2()
        st.rerun()
    except Exception as e:
        st.error(f"Error: {e}")

if full_btn:
    try:
        _run_stage_1_and_2()
        _run_stage_3_and_4()
    except Exception as e:
        st.error(f"Pipeline halted: {e}")

if "script_data" in st.session_state:
    script_data = st.session_state["script_data"]
    st.divider()
    st.subheader(f"📜 Expanded Screenplay & Cast: {script_data.get('title', 'Untitled')}")
    if script_data.get("synopsis"):
        st.info(script_data["synopsis"])

    cast_images = script_data.get("cast_images") or {}
    if cast_images:
        st.markdown("### 🎭 Locked Character Cast Sheet")
        cast_cols = st.columns(max(1, len(cast_images)))
        for idx, (c_name, c_path) in enumerate(cast_images.items()):
            with cast_cols[idx]:
                if os.path.exists(c_path):
                    st.image(c_path, caption=f"{c_name}: {script_data.get('characters', {}).get(c_name, '')}", use_container_width=True)

    if "final_mp4" not in st.session_state:
        if st.button("2️⃣ Approve Expanded Script & Render Full Video", type="primary"):
            try:
                _run_stage_3_and_4()
            except Exception as e:
                st.error(f"Render error: {e}")

    st.subheader("🎞️ Shot-by-Shot Storyboard & 1-Click Re-Roll")
    for scene in script_data.get("scenes", ()):
        with st.expander(f"Shot {scene['scene_number']} — {scene.get('active_speaker', 'Narrator')} ({scene.get('duration', 0):.1f}s)"):
            st.write(f"**Dialogue:** \"{scene.get('dialogue', '')}\"")
            st.write(f"**Visual Action:** `{scene.get('action_verb', '')}`")
            if os.path.exists(scene.get("video_clip_path", "")):
                st.video(scene["video_clip_path"])
            if st.button(f"🔄 Re-Roll Shot {scene['scene_number']} & Update Master", key=f"reroll_{scene['scene_number']}"):
                with st.spinner(f"Re-rendering Shot {scene['scene_number']}..."):
                    render_single_scene_clip(
                        script_data=script_data,
                        scene=scene,
                        output_dir=st.session_state["work_dir"],
                        base_seed=random.randint(10000, 89999),
                        api_key=api_key.strip(),
                        image_api_key=image_api_key.strip().strip("'\""),
                        colab_gpu_url=colab_gpu_url.strip(),
                    )
                    st.session_state["final_mp4"] = assemble_final_movie(
                        script_data=script_data,
                        output_dir=st.session_state["work_dir"],
                        burn_subtitles=burn_subtitles,
                        add_ambience=add_ambience,
                    )
                    st.rerun()
