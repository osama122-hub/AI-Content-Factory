import json
import os
import shutil
import tempfile
import streamlit as st

from script_engine import generate_production_script, CONTENT_BLUEPRINTS
from voice_engine import generate_scene_voices
from video_motion_engine import generate_cast_sheets, generate_scene_videos
from assembly_engine import assemble_final_movie

st.set_page_config(page_title="AI Studio Content Factory", page_icon="🎬", layout="wide")
st.title("🎬 AI Studio Content Factory")
st.caption("Zero-sign-in, zero-cost AI Video Studio — generate complete 30-second to 30-minute single-file videos from one idea.")

with st.sidebar:
    st.header("⏱️ Target Video Duration")
    duration_label = st.selectbox(
        "Select Runtime (30s to 30 Minutes)",
        (
            "30 Seconds (5 Scenes — Quick Reel / Ad)",
            "1 Minute (10 Scenes — Expanded Short)",
            "3 Minutes (30 Scenes — Full Story)",
            "10 Minutes (100 Scenes — Episode)",
            "30 Minutes (180 Scenes — Feature Film)",
        ),
        index=1,
    )
    duration_map = {
        "30 Seconds (5 Scenes — Quick Reel / Ad)": 0.5,
        "1 Minute (10 Scenes — Expanded Short)": 1.0,
        "3 Minutes (30 Scenes — Full Story)": 3.0,
        "10 Minutes (100 Scenes — Episode)": 10.0,
        "30 Minutes (180 Scenes — Feature Film)": 30.0,
    }
    target_minutes = duration_map[duration_label]

    st.divider()
    st.header("🎨 Format & Style")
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
        ),
    )
    language = st.selectbox("Language", ("English", "Urdu", "Hindi"))
    voice_accent = st.selectbox("English Accent", ("Global (Multilingual)", "South Asian / Desi English", "British Cinematic"))
    aspect_ratio = st.selectbox("Aspect Ratio", ("16:9", "9:16", "1:1"))
    burn_subtitles = st.checkbox("Burn Cinema Subtitles", value=True)
    add_ambience = st.checkbox("Add Ambient Soundbed", value=True)

    with st.expander("🔑 Optional Speed Keys (Works Without Sign-In!)"):
        st.caption("Leave blank to use 100% free zero-sign-in endpoints automatically.")
        api_key = st.text_input("Optional: Gemini Key", value=os.environ.get("GEMINI_API_KEY", ""), type="password")
        groq_api_key = st.text_input("Optional: Groq Key", value=os.environ.get("GROQ_API_KEY", ""), type="password")
        image_api_key = st.text_input("Optional: Pollinations / HF Key", value=os.environ.get("IMAGE_API_KEY", ""), type="password")
        colab_gpu_url = st.text_input("Optional: Colab T4 GPU URL", placeholder="https://trycloudflare.com")

if "final_mp4" in st.session_state and os.path.exists(st.session_state["final_mp4"]):
    script_data = st.session_state["script_data"]
    final_mp4 = st.session_state["final_mp4"]
    file_mb = os.path.getsize(final_mp4) / (1024 * 1024)

    st.success(f"🎉 Complete Single-File Video Ready: **{script_data.get('title', 'Finished Production')}** ({file_mb:.1f} MB)")
    v_col, m_col = st.columns((3, 2))
    with v_col:
        st.video(final_mp4)
        with open(final_mp4, "rb") as f:
            st.download_button(
                "⬇️ Download Complete Single-File MP4",
                data=f,
                file_name=f"{script_data.get('title', 'ai_movie').replace(' ', '_').lower()}.mp4",
                mime="video/mp4",
                type="primary",
                use_container_width=True,
            )
    with m_col:
        st.markdown(f"**Synopsis:** {script_data.get('synopsis', '')}")
        st.markdown(f"**Total Scenes Stitched:** {len(script_data.get('scenes', ()))}")
        st.download_button(
            "📄 Download Full Story Script (JSON)",
            data=json.dumps(script_data, indent=2),
            file_name="full_story_manifest.json",
            mime="application/json",
            use_container_width=True,
        )
    st.divider()

p1, p2, p3 = st.columns(3)
with p1:
    if st.button("🍔 Brand Ad Preset", use_container_width=True):
        st.session_state["preset_idea"] = "Zain, a 24-year-old rider in Islamabad, races through rainy neon streets on his electric bike to deliver a steaming hot smash burger to Sara before the timer hits zero."
with p2:
    if st.button("⛵ Short Film Preset", use_container_width=True):
        st.session_state["preset_idea"] = "During a midnight storm on a rocky coast, aging lighthouse keeper Thomas tends his brass lantern with rescue volunteer Clara until a crimson flare pierces the fog."
with p3:
    if st.button("🦸 3D Cartoon Preset", use_container_width=True):
        st.session_state["preset_idea"] = "Inside a futuristic bakery, tiny silver robot chef Pip drops a glowing star-berry into his batter, making Chef Maya bounce like a rubber ball until Pip rescues her."

idea = st.text_area(
    "💡 Enter your concept or story idea (No sign-ins required — AI expands into full chapters & stitches one complete MP4):",
    value=st.session_state.get("preset_idea", ""),
    height=100,
)

if st.button("🎬 Generate Complete Single-File Video", type="primary", use_container_width=True):
    if not idea.strip():
        st.warning("Please enter an idea or click a preset button above.")
        st.stop()

    if "work_dir" in st.session_state and os.path.exists(st.session_state["work_dir"]):
        shutil.rmtree(st.session_state["work_dir"], ignore_errors=True)

    work_dir = tempfile.mkdtemp(prefix="ai_factory_")
    st.session_state["work_dir"] = work_dir
    st.session_state.pop("final_mp4", None)

    prog = st.progress(0, text="Initializing Zero-Sign-In Production Pipeline...")
    log_area = st.empty()

    try:
        script_data = generate_production_script(
            idea=idea.strip(),
            style=visual_style,
            content_type=content_type,
            language=language,
            aspect_ratio=aspect_ratio,
            target_minutes=target_minutes,
            api_key=api_key,
            groq_api_key=groq_api_key,
            progress_callback=lambda m: log_area.info(f"🧠 {m}"),
        )
        total_sc = len(script_data.get("scenes", ()))
        prog.progress(20, text=f"Stage 1/4 Complete: Expanded into {total_sc} scenes across chapters!")

        log_area.info(f"🎙️ Stage 2/4: Synthesizing neural voices for all {total_sc} scenes...")
        script_data = generate_scene_voices(script_data=script_data, output_dir=work_dir, voice_accent=voice_accent)
        prog.progress(35, text="Stage 2/4 Complete: All voice tracks generated!")

        script_data = generate_cast_sheets(script_data=script_data, output_dir=work_dir, api_key=api_key, image_api_key=image_api_key, colab_gpu_url=colab_gpu_url)

        def on_vid_prog(idx, tot, msg):
            pct = 35 + int(((idx + 1) / max(1, tot)) * 50)
            prog.progress(pct, text=f"Stage 3/4: {msg}")
            log_area.info(f"🎥 {msg} (Lightweight mode active — keeping laptop RAM low)")

        script_data = generate_scene_videos(
            script_data=script_data,
            output_dir=work_dir,
            colab_gpu_url=colab_gpu_url,
            api_key=api_key,
            image_api_key=image_api_key,
            progress_callback=on_vid_prog,
        )

        prog.progress(88, text="✂️ Stage 4/4: Zero-RAM stream stitching into one complete MP4...")
        final_mp4 = assemble_final_movie(
            script_data=script_data,
            output_dir=work_dir,
            burn_subtitles=burn_subtitles,
            add_ambience=add_ambience,
            progress_callback=lambda i, t, m: log_area.info(f"✂️ {m}"),
        )

        prog.progress(100, text="🎉 Complete Single-File Video Ready!")
        st.session_state["script_data"] = script_data
        st.session_state["final_mp4"] = final_mp4
        st.rerun()

    except Exception as e:
        st.error(f"Pipeline stopped: {e}")

if "script_data" in st.session_state:
    sd = st.session_state["script_data"]
    with st.expander(f"📜 View Expanded Chapter-by-Chapter Storyboard ({len(sd.get('scenes', ()))} Scenes)"):
        for sc in sd.get("scenes", ()):
            st.markdown(f"**Chapter {sc.get('chapter', 1)} — Scene {sc['scene_number']}** (`{sc.get('active_speaker', 'Narrator')}`): {sc.get('dialogue', '')}")
