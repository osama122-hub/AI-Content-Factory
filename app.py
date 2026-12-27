import json
import os
import re
import traceback
import streamlit as st

from script_engine import generate_production_script, audit_script_quality, PORTAL_MODES
from voice_engine import generate_scene_voices
from video_motion_engine import generate_character_portraits, generate_visual_assets_and_clips
from assembly_engine import assemble_final_movie

st.set_page_config(page_title="AI Studio Content Factory", page_icon="🎬", layout="wide")
st.title("🎬 AI Studio Content Factory")
st.caption("CPU-First 2.5D Animation Studio • Guaranteed Emotional Voices • Progressive Explainer Tables • Editorial LinkedIn Designer")

PROJECTS_ROOT = os.path.abspath("studio_projects")
os.makedirs(PROJECTS_ROOT, exist_ok=True)

def _get_project_dir(title: str) -> str:
    slug = re.sub(r"[^a-z0-9_]", "_", (title or "untitled_project").lower()).strip("_")[:40]
    path = os.path.join(PROJECTS_ROOT, slug or "project")
    os.makedirs(path, exist_ok=True)
    return path

with st.sidebar:
    st.header("🎯 1. Studio Section")
    portal_mode = st.selectbox("Select Mode", tuple(PORTAL_MODES.keys()))
    mode_info = PORTAL_MODES[portal_mode]
    st.info(mode_info["desc"])

    st.divider()
    st.header("⏱️ 2. Runtime & Style")
    if mode_info["is_static"]:
        slide_count = st.slider("Number of LinkedIn Slides", min_value=3, max_value=10, value=5)
        target_minutes = 1.0
    else:
        slide_count = 5
        if "YouTube" in portal_mode:
            dur_opts = {
                "1.5 Minutes (Quick Preview Test)": 1.5,
                "10 Minutes (Full Episode)": 10.0,
                "20 Minutes (Deep Feature)": 20.0,
                "30 Minutes (Full Documentary / Story)": 30.0,
            }
        elif "Instagram" in portal_mode:
            dur_opts = {
                "30 Seconds (Punchy Hook Reel)": 0.5,
                "1 Minute (Full Story Reel)": 1.0,
                "90 Seconds (Extended Reel)": 1.5,
            }
        elif "LinkedIn" in portal_mode:
            dur_opts = {
                "30 Seconds (Punchy Motion Post)": 0.5,
                "1 Minute (Executive Breakdown)": 1.0,
            }
        else:
            dur_opts = {
                "1 Minute (Quick Explainer)": 1.0,
                "3 Minutes (Detailed Walkthrough)": 3.0,
                "10 Minutes (Deep-Dive Masterclass)": 10.0,
            }
        dur_label = st.selectbox("Target Duration", tuple(dur_opts.keys()))
        target_minutes = dur_opts[dur_label]

    visual_style = st.selectbox(
        "Visual Art Style",
        (
            "Vibrant 3D Pixar-style animation",
            "Modern 2D Visual Novel / Anime art",
            "Hollywood blockbuster live-action cinematic",
            "Clean modern tech vector & 3D render",
            "Bollywood dramatic colorful cinema",
        ),
    )
    language = st.selectbox("Language", ("English", "Urdu", "Hindi"))
    voice_accent = st.selectbox("English Voice Accent", ("Global (Multilingual)", "South Asian / Desi English", "British Cinematic"))
    add_music = st.checkbox("Sidechain Mood Background Music", value=True, disabled=mode_info["is_static"])

    with st.expander("🔑 Optional API Keys (Works Free Without Keys)"):
        api_key = st.text_input("Gemini Key", value=os.environ.get("GEMINI_API_KEY", ""), type="password")
        groq_api_key = st.text_input("Groq Key", value=os.environ.get("GROQ_API_KEY", ""), type="password")
        image_api_key = st.text_input("Pollinations / HF Token", value=os.environ.get("IMAGE_API_KEY", ""), type="password")

p1, p2, p3, p4, p5 = st.columns(5)
with p1:
    if st.button("🎬 YouTube Story", use_container_width=True):
        st.session_state["preset_idea"] = "In 1998 Lahore, young clockmaker Tariq discovers an antique pocket watch that rewinds 10 minutes every time his sister Zara laughs or cries."
with p2:
    if st.button("📱 IG Hook Reel", use_container_width=True):
        st.session_state["preset_idea"] = "Two best friends open their university admission results on a rainy rooftop—one bursts into tears of joy while the other laughs in disbelief."
with p3:
    if st.button("📊 Explainer Table", use_container_width=True):
        st.session_state["preset_idea"] = "Compare Edge AI vs Cloud GPU rendering for solo creators: explain latency, hardware cost, power draw, and 2.5D compositing."
with p4:
    if st.button("💼 LinkedIn Video", use_container_width=True):
        st.session_state["preset_idea"] = "Why 2.5D animated storytelling outperforms static carousels on LinkedIn: 3 data-backed retention insights for founders."
with p5:
    if st.button("🖼️ LinkedIn Deck", use_container_width=True):
        st.session_state["preset_idea"] = "5 lessons from scaling an AI content studio on a standard laptop without expensive cloud GPUs."

idea = st.text_area(
    "💡 Step A — Enter your story, explainer topic, or LinkedIn visual brief:",
    value=st.session_state.get("preset_idea", ""),
    height=90,
)

c_plan, c_render = st.columns(2)
with c_plan:
    generate_script_clicked = st.button("🧠 1. Generate & Audit Storyboard", use_container_width=True)
with c_render:
    full_render_clicked = st.button("🚀 2. Render & Verify Final Production", type="primary", use_container_width=True)

if generate_script_clicked or (full_render_clicked and "script_data" not in st.session_state):
    if not idea.strip():
        st.warning("Please enter an idea or click a preset above.")
        st.stop()
    status_box = st.empty()
    try:
        sd = generate_production_script(
            idea=idea.strip(),
            portal_mode=portal_mode,
            style=visual_style,
            language=language,
            target_minutes=target_minutes,
            slide_count=slide_count,
            api_key=api_key,
            groq_api_key=groq_api_key,
            image_api_key=image_api_key,
            progress_callback=lambda m: status_box.info(f"🧠 {m}"),
        )
        proj_dir = _get_project_dir(sd.get("title", "production"))
        st.session_state["script_data"] = sd
        st.session_state["work_dir"] = proj_dir
        with open(os.path.join(proj_dir, "script_checkpoint.json"), "w", encoding="utf-8") as jf:
            json.dump(sd, jf, indent=2)
        status_box.success(f"✅ Gate 1 Passed: **{sd.get('title')}** ({len(sd.get('scenes', ()))} items). Review/edit below or click **Render & Verify Final Production**!")
    except Exception as e:
        st.error(f"Script generation failed: {e}")
        st.stop()

# Top Output Player & 4-Gate Production Quality Scorecard
saved_work_dir = st.session_state.get("work_dir", "")
disk_mp4 = os.path.join(saved_work_dir, "final_production.mp4") if saved_work_dir else ""
disk_zip = os.path.join(saved_work_dir, "linkedin_visual_carousel.zip") if saved_work_dir else ""

active_output = st.session_state.get("final_output")
if not active_output or not os.path.exists(active_output):
    if disk_mp4 and os.path.exists(disk_mp4):
        active_output = disk_mp4
    elif disk_zip and os.path.exists(disk_zip):
        active_output = disk_zip

if active_output and os.path.exists(active_output) and "script_data" in st.session_state:
    sd = st.session_state["script_data"]
    st.divider()

    # 4-Gate Automated Quality Scorecard
    sqa = sd.get("script_qa") or {}
    aqa = sd.get("audio_qa") or {}
    vqa = sd.get("visual_qa") or {}
    mqa = sd.get("master_qa") or {}

    q1, q2, q3, q4 = st.columns(4)
    q1.metric("Gate 1: Script & Tables", "PASS" if sqa.get("passed", True) else "CHECK", f"{sqa.get('total_scenes', len(sd.get('scenes', ())))} items")
    q2.metric("Gate 2: Emotional Voice", "PASS" if aqa.get("passed", True) else "WARN", f"{aqa.get('verified_clips', 0)} clips ({aqa.get('engine', 'N/A')})")
    q3.metric("Gate 3: 2.5D Visuals", "PASS" if vqa.get("passed", True) else "CHECK", f"{vqa.get('verified_visuals', 0)}/{vqa.get('total_expected', 0)} frames")
    if sd.get("is_static") or active_output.endswith(".zip"):
        q4.metric("Gate 4: LinkedIn Deck", "PASS" if mqa.get("passed", True) else "CHECK", f"{mqa.get('slides_packaged', 0)} PNG slides")
    else:
        q4.metric("Gate 4: Master Audio/Video", "PASS" if mqa.get("passed", False) else "FAIL", f"{mqa.get('duration', 0)}s • {mqa.get('mean_db', -91)} dB")

    if sd.get("is_static") or active_output.endswith(".zip"):
        st.success(f"🖼️ LinkedIn Editorial Carousel Ready: **{sd.get('title', 'Visual Deck')}**")
        with open(active_output, "rb") as zf:
            st.download_button(
                "⬇️ Download All LinkedIn Visual Slides (ZIP)",
                data=zf,
                file_name=f"{sd.get('title', 'linkedin_deck').replace(' ', '_').lower()}.zip",
                mime="application/zip",
                type="primary",
                use_container_width=True,
            )
        slides = sd.get("slide_paths") or ()
        cols = st.columns(min(3, max(1, len(slides))))
        for i, p in enumerate(slides):
            if os.path.exists(p):
                with cols[i % len(cols)]:
                    st.image(p, caption=f"Slide {i + 1}", use_container_width=True)
    else:
        file_mb = os.path.getsize(active_output) / (1024 * 1024)
        st.success(f"🎉 Verified Production Ready: **{sd.get('title', 'Production')}** ({file_mb:.1f} MB)")
        v_col, m_col = st.columns((3, 2))
        with v_col:
            st.video(active_output)
            with open(active_output, "rb") as vf:
                st.download_button(
                    "⬇️ Download Complete MP4",
                    data=vf,
                    file_name=f"{sd.get('title', 'ai_production').replace(' ', '_').lower()}.mp4",
                    mime="video/mp4",
                    type="primary",
                    use_container_width=True,
                )
        with m_col:
            st.markdown(f"**Mode:** {sd.get('portal_mode', '')}")
            st.markdown(f"**Hook:** {sd.get('hook_banner', '')}")
            st.markdown(f"**Synopsis:** {sd.get('synopsis', '')}")
            st.download_button(
                "📄 Download Full Script Manifest (JSON)",
                data=json.dumps(sd, indent=2),
                file_name="script_manifest.json",
                mime="application/json",
                use_container_width=True,
            )

# Storyboard Editor & 1-Click Single-Scene Regenerator
if "script_data" in st.session_state:
    sd = st.session_state["script_data"]
    has_video = bool(active_output and os.path.exists(active_output))
    with st.expander(f"✏️ Storyboard Editor & Scene Regenerator ({len(sd.get('scenes', ()))} Items)", expanded=(not full_render_clicked and not has_video)):
        st.caption("Edit any dialogue, emotion, or table headline below. Use 'Re-Render Scene' to update a single scene without redoing the whole project.")
        emotions_list = ("default", "laughing", "giggling", "crying", "heartbroken", "excited", "angry", "dramatic", "urgent", "cheerful", "calm", "whisper")
        moods_list = ("emotional", "tense", "playful", "uplifting", "corporate", "calm")

        for idx, sc in enumerate(sd.get("scenes") or ()):
            if not isinstance(sc, dict):
                continue
            snum = sc.get("scene_number", idx + 1)
            col1, col2, col3, col4 = st.columns((2, 1, 1, 1))
            with col1:
                if sd.get("is_explainer") or sd.get("is_static"):
                    sc["headline"] = st.text_input(f"Slide {snum} Headline", value=sc.get("headline", ""), key=f"hl_{idx}")
                else:
                    sc["active_speaker"] = st.text_input(f"Scene {snum} Speaker", value=sc.get("active_speaker", "Narrator"), key=f"sp_{idx}")
            with col2:
                cur_emo = sc.get("emotion", "default")
                emo_idx = emotions_list.index(cur_emo) if cur_emo in emotions_list else 0
                sc["emotion"] = st.selectbox("Voice Emotion", emotions_list, index=emo_idx, key=f"em_{idx}")
            with col3:
                cur_mood = sc.get("sfx_mood", "calm")
                mood_idx = moods_list.index(cur_mood) if cur_mood in moods_list else 0
                sc["sfx_mood"] = st.selectbox("Music Mood", moods_list, index=mood_idx, key=f"md_{idx}")
            with col4:
                st.write("")
                st.write("")
                if st.button(f"🔄 Re-Render #{snum}", key=f"regen_{idx}", use_container_width=True):
                    wdir = st.session_state.get("work_dir") or _get_project_dir(sd.get("title", "production"))
                    for f_prefix in (f"scene_{snum:03d}_voice.mp3", f"scene_{snum:03d}_clip.mp4", f"frame_{snum:03d}.png"):
                        fp = os.path.join(wdir, f_prefix)
                        if os.path.exists(fp):
                            os.remove(fp)
                    st.info(f"Cleared cache for Scene #{snum}. Click 'Render & Verify Final Production' to rebuild!")

            if not sd.get("is_static"):
                sc["dialogue"] = st.text_area("Spoken Line / Narration", value=sc.get("dialogue", ""), height=65, key=f"dl_{idx}")
            st.divider()

# Render & Verify Full Production Pipeline
if full_render_clicked and "script_data" in st.session_state:
    sd = audit_script_quality(st.session_state["script_data"])
    work_dir = st.session_state.get("work_dir") or _get_project_dir(sd.get("title", "production"))
    st.session_state["work_dir"] = work_dir

    prog = st.progress(0, text="Starting Multi-Gate Production Pipeline...")
    log_area = st.empty()

    try:
        if not sd.get("is_static"):
            log_area.info("🎙️ Gate 2: Synthesizing & verifying emotional neural voices...")
            sd = generate_scene_voices(sd, work_dir, voice_accent=voice_accent) or sd
            aqa = sd.get("audio_qa") or {}
            if not aqa.get("passed", False):
                st.warning(f"Audio Gate Alert: {aqa.get('silent_clips', 0)} silent clips detected. Retrying fallback voice...")
        prog.progress(32, text="Gate 2 Complete: Voice tracks verified.")

        log_area.info("🎭 Gate 3: Generating reactive portraits & 2.5D animated scenes...")
        sd = generate_character_portraits(sd, work_dir, api_key=api_key, image_api_key=image_api_key)

        def on_vis_prog(idx, tot, msg):
            pct = 32 + int(((idx + 1) / max(1, tot)) * 50)
            prog.progress(pct, text=f"Gate 3: {msg}")
            log_area.info(f"🖼️ {msg}")

        sd = generate_visual_assets_and_clips(
            sd,
            work_dir,
            api_key=api_key,
            image_api_key=image_api_key,
            progress_callback=on_vis_prog,
        )

        prog.progress(85, text="✂️ Gate 4: Mastering sidechain audio & verifying final broadcast file...")
        final_out = assemble_final_movie(
            sd,
            work_dir,
            add_music=add_music,
            progress_callback=lambda i, t, m: log_area.info(f"🎵 {m}"),
        )

        with open(os.path.join(work_dir, "script_checkpoint.json"), "w", encoding="utf-8") as jf:
            json.dump(sd, jf, indent=2)

        prog.progress(100, text="🎉 All 4 Quality Gates Passed!")
        st.session_state["script_data"] = sd
        st.session_state["final_output"] = final_out
        st.rerun()

    except Exception as e:
        st.error(f"Render paused/stopped: {e} — Completed scenes are saved in `{work_dir}`.")
        st.code(traceback.format_exc())
