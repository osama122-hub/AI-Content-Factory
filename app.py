import json
import os
import shutil
import tempfile
import streamlit as st

from script_engine import generate_production_script
from voice_engine import generate_scene_voices
from video_motion_engine import generate_scene_videos
from assembly_engine import assemble_final_movie

st.set_page_config(
    page_title="AI Studio Content Factory",
    page_icon="🎬",
    layout="wide",
)

st.title("🎬 AI Studio Content Factory")
st.caption("Type a short idea — the factory writes the script, generates neural voices, renders moving video scenes, and exports your film.")

# --- Sidebar: Studio Settings & Engine Controls ---
with st.sidebar:
    st.header("⚙️ Studio Settings")

    default_key = ""
    try:
        default_key = st.secrets.get("GEMINI_API_KEY", "")
    except Exception:
        default_key = os.environ.get("GEMINI_API_KEY", "")

    api_key = st.text_input(
        "Google AI Studio API Key (Free)",
        value=default_key,
        type="password",
        help="Get a free key at https://google.com",
    )

    style = st.selectbox(
        "Visual & Genre Style",
        [
            "Vibrant 3D Pixar-style animation",
            "Hollywood blockbuster live-action cinematic",
            "Bollywood dramatic colorful cinema",
            "High-energy Foodpanda-style action comedy commercial",
            "Modern 2D Anime action style",
            "Sleek corporate & tech brand explainer",
        ],
    )

    aspect_ratio = st.selectbox(
        "Format / Aspect Ratio",
        ["16:9", "9:16", "1:1"],
        help="16:9 for YouTube/TV, 9:16 for Reels/TikTok/Shorts",
    )

    num_scenes = st.slider("Number of Scenes", min_value=3, max_value=8, value=4)

    voice_accent = st.selectbox(
        "Voice Accent Profile",
        ["Global (Multilingual)", "South Asian / Desi English", "British Cinematic"],
    )

    st.divider()
    st.subheader("🚀 Video Engine Mode")
    colab_url = st.text_input(
        "Optional: Colab GPU Worker URL",
        placeholder="https://trycloudflare.com",
        help="Leave blank to use the built-in 2.5D Multi-Layer Animation Engine. Paste your free Google Colab GPU URL for AI diffusion video.",
    )

    burn_subtitles = st.checkbox("Burn Cinema Subtitles", value=True)
    add_ambience = st.checkbox("Add Warm Ambient Soundbed", value=True)

# --- Main Prompt Area (ChatGPT / Claude Style) ---
idea = st.text_area(
    "💡 What do you want to create today?",
    placeholder="Example: A delivery rider in Islamabad races through flying traffic and rooftop shortcuts to deliver a hot pizza before the countdown hits zero.",
    height=110,
)

col1, col2 = st.columns([1, 4])
with col1:
    generate_btn = st.button("🎬 Generate Full Video", type="primary", use_container_width=True)

if generate_btn:
    if not api_key.strip():
        st.error("Please enter your free Google AI Studio Gemini API Key in the sidebar.")
        st.stop()
    if not idea.strip():
        st.warning("Please enter a short story, movie, or ad idea first.")
        st.stop()

    # Clean workspace per production run
    if "work_dir" in st.session_state and os.path.exists(st.session_state["work_dir"]):
        shutil.rmtree(st.session_state["work_dir"], ignore_errors=True)

    work_dir = tempfile.mkdtemp(prefix="ai_factory_")
    st.session_state["work_dir"] = work_dir

    progress_bar = st.progress(0, text="Initializing AI Studio Content Factory...")
    status_box = st.status("🏭 Running Automated Production Pipeline...", expanded=True)

    try:
        # STAGE 1: AI Director & Script
        status_box.write("🧠 **Stage 1/4:** AI Director writing script, character bible, and motion prompts...")
        progress_bar.progress(10, text="Stage 1/4: Writing production script...")
        script_data = generate_production_script(
            idea=idea.strip(),
            style=style,
            aspect_ratio=aspect_ratio,
            num_scenes=num_scenes,
            api_key=api_key.strip(),
        )
        status_box.write(f"✅ Script locked: **{script_data.get('title', 'Untitled Production')}**")

        # STAGE 2: Neural Voice & Emotion Timing
        status_box.write("🎙️ **Stage 2/4:** Synthesizing emotional character voices & locking scene durations...")
        progress_bar.progress(30, text="Stage 2/4: Generating neural voices...")
        script_data = generate_scene_videos(
            script_data=script_data,
            output_dir=work_dir,
            colab_gpu_url=colab_url,
            api_key=api_key.strip(),
            progress_callback=update_video_progress,
        )

        total_dur = sum(s.get("duration", 0) for s in script_data.get("scenes", []))
        status_box.write(f"✅ Voice tracks rendered ({total_dur:.1f}s total runtime)")

        # STAGE 3: Real Moving Video Generation
        status_box.write("🎥 **Stage 3/4:** Rendering real moving video clips (zero static slideshows)...")

        def update_video_progress(idx, total, msg):
            pct = 35 + int(((idx + 1) / max(1, total)) * 45)
            progress_bar.progress(pct, text=f"Stage 3/4: {msg}")
            status_box.write(f"🎞️ {msg}")

        script_data = generate_scene_videos(
            script_data=script_data,
            output_dir=work_dir,
            colab_gpu_url=colab_url,
            progress_callback=update_video_progress,
        )
        status_box.write("✅ All moving scene clips rendered.")

        # STAGE 4: Master FFmpeg Assembly
        status_box.write("✂️ **Stage 4/4:** Burning cinema subtitles, mixing audio, and exporting final MP4...")
        progress_bar.progress(85, text="Stage 4/4: Assembling final production...")
        final_mp4 = assemble_final_movie(
            script_data=script_data,
            output_dir=work_dir,
            burn_subtitles=burn_subtitles,
            add_ambience=add_ambience,
        )

        progress_bar.progress(100, text="🎉 Production Complete!")
        status_box.update(label="✅ Production Complete!", state="complete", expanded=False)

        st.session_state["final_mp4"] = final_mp4
        st.session_state["script_data"] = script_data

    except Exception as e:
        status_box.update(label="❌ Production Error", state="error")
        st.error(f"Pipeline halted: {e}")

# --- Display Finished Movie & Production Breakdown ---
if "final_mp4" in st.session_state and os.path.exists(st.session_state["final_mp4"]):
    script_data = st.session_state["script_data"]
    final_mp4 = st.session_state["final_mp4"]

    st.divider()
    st.subheader(f"🍿 {script_data.get('title', 'Finished Production')}")

    vid_col, info_col = st.columns([3, 2])
    with vid_col:
        st.video(final_mp4)
        with open(final_mp4, "rb") as f:
            st.download_button(
                label="⬇️ Download Final MP4 Video",
                data=f,
                file_name=f"{script_data.get('title', 'ai_movie').replace(' ', '_').lower()}.mp4",
                mime="video/mp4",
                type="primary",
                use_container_width=True,
            )

    with info_col:
        st.markdown(f"**Style Bible:** {script_data.get('style_bible', '')}")
        st.markdown("**Cast / Characters:**")
        for char_name, char_desc in script_data.get("characters", {}).items():
            st.markdown(f"- **{char_name}:** {char_desc}")

        st.download_button(
            label="📄 Download Production Script (JSON)",
            data=json.dumps(script_data, indent=2),
            file_name="production_script.json",
            mime="application/json",
            use_container_width=True,
        )

    st.subheader("🎞️ Scene-by-Scene Breakdown")
    for scene in script_data.get("scenes", []):
        with st.expander(
            f"Scene {scene['scene_number']} — {scene.get('speaker', 'Narrator')} ({scene.get('duration', 0):.1f}s) | {scene.get('render_mode', '')}"
        ):
            st.write(f"**Dialogue:** \"{scene.get('dialogue', '')}\"")
            st.write(f"**Action / Motion:** `{scene.get('action_type', '')}` — {scene.get('video_motion_prompt', '')}")
            if os.path.exists(scene.get("video_clip_path", "")):
                st.video(scene["video_clip_path"])
