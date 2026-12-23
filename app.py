import json
import os
import shutil
import tempfile
import streamlit as st

from script_engine import generate_production_script
from voice_engine import generate_scene_voices
from video_motion_engine import generate_scene_videos
from assembly_engine import assemble_final_movie

st.set_page_config(page_title="AI Studio Content Factory", page_icon="🎬", layout="wide")
st.title("🎬 AI Studio Content Factory — Real-Time Studio")
st.caption("Enter an idea — watch the AI Director write the script, synthesize voices, and stream each moving scene live in real time.")

with st.sidebar:
    st.header("⚙️ Studio Settings")
    default_key = ""
    default_img_key = ""
    try:
        default_key = st.secrets.get("GEMINI_API_KEY", "")
        default_img_key = st.secrets.get("IMAGE_API_KEY", "")
    except Exception:
        default_key = os.environ.get("GEMINI_API_KEY", "")
        default_img_key = os.environ.get("IMAGE_API_KEY", "")

    api_key = st.text_input("Google AI Studio API Key (Free)", value=default_key, type="password")
    image_api_key = st.text_input(
        "Free Image API Key (Hugging Face hf_... or Pollinations)",
        value=default_img_key,
        type="password",
        help="Paste a clean hf_... token (no quotes) with Inference Providers enabled.",
    )

    style = st.selectbox(
        "Visual & Genre Style",
        (
            "Vibrant 3D Pixar-style animation",
            "Hollywood blockbuster live-action cinematic",
            "Bollywood dramatic colorful cinema",
            "High-energy Foodpanda-style action comedy commercial",
            "Modern 2D Anime action style",
            "Sleek corporate & tech brand explainer",
        ),
    )
    aspect_ratio = st.selectbox("Format / Aspect Ratio", ("16:9", "9:16", "1:1"))
    num_scenes = st.slider("Number of Scenes", min_value=3, max_value=8, value=4)
    voice_accent = st.selectbox("Voice Accent Profile", ("Global (Multilingual)", "South Asian / Desi English", "British Cinematic"))

    st.divider()
    st.subheader("🚀 Post-Production")
    burn_subtitles = st.checkbox("Burn Cinema Subtitles", value=True)
    add_ambience = st.checkbox("Add Warm Ambient Soundbed", value=True)

idea = st.text_area(
    "💡 What do you want to create today?",
    placeholder="Example: A delivery rider in Islamabad races through traffic to deliver a hot pizza before the countdown hits zero.",
    height=110,
)

if st.button("🎬 Generate & Stream Live", type="primary"):
    if not api_key.strip():
        st.error("Please enter your free Google AI Studio Gemini API Key in the sidebar.")
        st.stop()
    if not idea.strip():
        st.warning("Please enter a short story, movie, or ad idea first.")
        st.stop()

    if "work_dir" in st.session_state and os.path.exists(st.session_state["work_dir"]):
        shutil.rmtree(st.session_state["work_dir"], ignore_errors=True)

    work_dir = tempfile.mkdtemp(prefix="ai_factory_")
    st.session_state["work_dir"] = work_dir

    progress_bar = st.progress(0, text="Initializing Real-Time Studio...")
    status_box = st.status("🏭 Live Production Pipeline Active...", expanded=True)

    # Live containers that update in real time as each asset finishes
    live_script_area = st.container()
    live_grid_header = st.empty()
    live_cols = st.columns(2)
    live_slots = list()

    try:
        # 1. Real-Time Script Generation
        status_box.write("🧠 **Stage 1/4:** AI Director writing live screenplay & cast bible...")
        progress_bar.progress(10, text="Stage 1/4: Writing screenplay...")
        script_data = generate_production_script(
            idea=idea.strip(),
            style=style,
            aspect_ratio=aspect_ratio,
            num_scenes=num_scenes,
            api_key=api_key.strip(),
        )
        status_box.write(f"✅ Screenplay ready: **{script_data.get('title', 'Untitled Production')}**")

        with live_script_area:
            st.subheader(f"📜 Live Production Board: {script_data.get('title', 'Untitled')}")
            st.caption(f"**Style Lock:** {script_data.get('global_style_constant') or script_data.get('style_bible', '')}")

        scenes_list = list(script_data.get("scenes") or ())
        live_grid_header.subheader("🎥 Real-Time Scene Monitor (Streaming Live as Rendered)")
        for i, sc in enumerate(scenes_list):
            with live_cols[i % 2]:
                slot = st.empty()
                with slot.container(border=True):
                    st.markdown(f"**Scene {sc['scene_number']}** — `{sc.get('active_speaker', 'Narrator')}`")
                    st.caption(f"⏳ Queued: *{sc.get('dialogue', '')}*")
                live_slots.append(slot)

        # 2. Real-Time Voice Synthesis
        status_box.write("🎙️ **Stage 2/4:** Generating neural voices & locking durations...")
        progress_bar.progress(25, text="Stage 2/4: Synthesizing voices...")
        script_data = generate_scene_voices(
            script_data=script_data,
            output_dir=work_dir,
            voice_accent=voice_accent,
        )
        for i, sc in enumerate(script_data.get("scenes", ())):
            with live_slots[i].container(border=True):
                st.markdown(f"**Scene {sc['scene_number']}** — `{sc.get('active_speaker', 'Narrator')}` ({sc.get('duration', 0):.1f}s)")
                st.write(f"*{sc.get('dialogue', '')}*")
                if os.path.exists(sc.get("audio_path", "")):
                    st.audio(sc["audio_path"])
                st.caption("🎨 Rendering visuals & 3D depth motion...")

        # 3. Real-Time Scene-by-Scene Visual & Motion Rendering
        status_box.write("🎥 **Stage 3/4:** Generating scene images & streaming motion clips live...")

        def on_scene_progress(idx, total, msg):
            pct = 30 + int(((idx + 1) / max(1, total)) * 50)
            progress_bar.progress(pct, text=f"Stage 3/4: {msg}")
            status_box.write(f"🎞️ {msg}")
            # Stream any already-completed previous scenes into their live cards immediately
            for done_i in range(idx):
                done_sc = script_data["scenes"][done_i]
                clip = done_sc.get("video_clip_path", "")
                if clip and os.path.exists(clip):
                    with live_slots[done_i].container(border=True):
                        st.markdown(f"**Scene {done_sc['scene_number']}** — `{done_sc.get('active_speaker', 'Narrator')}` ✅")
                        st.write(f"*{done_sc.get('dialogue', '')}*")
                        st.video(clip)

        script_data = generate_scene_videos(
            script_data=script_data,
            output_dir=work_dir,
            api_key=api_key.strip(),
            image_api_key=image_api_key.strip().strip("'\""),
            progress_callback=on_scene_progress,
        )

        # Update final scene card immediately upon completion
        for i, done_sc in enumerate(script_data.get("scenes", ())):
            clip = done_sc.get("video_clip_path", "")
            if clip and os.path.exists(clip):
                with live_slots[i].container(border=True):
                    st.markdown(f"**Scene {done_sc['scene_number']}** — `{done_sc.get('active_speaker', 'Narrator')}` ✅")
                    st.write(f"*{done_sc.get('dialogue', '')}*")
                    st.video(clip)

        # 4. Final Master Assembly
        status_box.write("✂️ **Stage 4/4:** Applying cinema color grade, subtitles & sound mix...")
        progress_bar.progress(88, text="Stage 4/4: Assembling final master film...")
        final_mp4 = assemble_final_movie(
            script_data=script_data,
            output_dir=work_dir,
            burn_subtitles=burn_subtitles,
            add_ambience=add_ambience,
        )

        progress_bar.progress(100, text="🎉 Live Production Complete!")
        status_box.update(label="✅ Live Production Complete!", state="complete", expanded=False)
        st.session_state["final_mp4"] = final_mp4
        st.session_state["script_data"] = script_data

    except Exception as e:
        status_box.update(label="❌ Production Error", state="error")
        st.error(f"Pipeline halted: {e}")

if "final_mp4" in st.session_state and os.path.exists(st.session_state["final_mp4"]):
    script_data = st.session_state["script_data"]
    final_mp4 = st.session_state["final_mp4"]
    st.divider()
    st.subheader(f"🍿 Master Final Cut: {script_data.get('title', 'Finished Production')}")

    vid_col, info_col = st.columns((3, 2))
    with vid_col:
        st.video(final_mp4)
        with open(final_mp4, "rb") as f:
            st.download_button(
                "⬇️ Download Master MP4 Video",
                data=f,
                file_name=f"{script_data.get('title', 'ai_movie').replace(' ', '_').lower()}.mp4",
                mime="video/mp4",
                type="primary",
                use_container_width=True,
            )

    with info_col:
        st.markdown("**Cast / Characters:**")
        for char_name, char_desc in script_data.get("characters", {}).items():
            st.markdown(f"- **{char_name}:** {char_desc}")
        st.download_button(
            "📄 Download Production Script (JSON)",
            data=json.dumps(script_data, indent=2),
            file_name="production_script.json",
            mime="application/json",
            use_container_width=True,
        )

    st.subheader("🎞️ Scene-by-Scene Manifest & 1-Click Regenerate")
    for idx, scene in enumerate(script_data.get("scenes", ())):
        with st.expander(
            f"Scene {scene['scene_number']} — {scene.get('active_speaker', 'Narrator')} ({scene.get('duration', 0):.1f}s) | {scene.get('render_mode', '')}"
        ):
            st.write(f"**Dialogue:** \"{scene.get('dialogue', '')}\"")
            st.write(f"**Action & Lighting Lock:** `{scene.get('action_verb', '')}` | Cue: `{scene.get('required_color_cue', 'none')}`")
            if os.path.exists(scene.get("video_clip_path", "")):
                st.video(scene["video_clip_path"])

            if st.button(f"🔄 Regenerate Scene {scene['scene_number']} & Re-Export Master", key=f"regen_{scene['scene_number']}"):
                with st.spinner(f"Re-rendering Scene {scene['scene_number']} with new seed & rebuilding master cut..."):
                    new_seed = random.randint(10000, 99999)
                    render_single_scene_clip(
                        script_data=script_data,
                        scene=scene,
                        output_dir=st.session_state["work_dir"],
                        base_seed=new_seed,
                        api_key=api_key.strip(),
                        image_api_key=image_api_key.strip().strip("'\""),
                    )
                    st.session_state["final_mp4"] = assemble_final_movie(
                        script_data=script_data,
                        output_dir=st.session_state["work_dir"],
                        burn_subtitles=burn_subtitles,
                        add_ambience=add_ambience,
                    )
                    st.rerun()
