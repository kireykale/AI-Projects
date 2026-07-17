import streamlit as st
import cv2
import tempfile
import os
import random
import time
from ultralytics import YOLO

# ============================================================
# STEP 1: Page setup
# ============================================================
st.set_page_config(
    page_title="Vehicle & Plate Detection | AI Computer Vision",
    page_icon="🚗",
    layout="centered",
    initial_sidebar_state="expanded",
)

# ------------------------------------------------------------
# Global CSS — visual polish only, no logic changes
# ------------------------------------------------------------
st.markdown("""
<style>
    /* ---- Page background & base font ---- */
    .stApp {
        background: linear-gradient(180deg, #0f172a 0%, #111827 100%);
        color: #e5e7eb;
    }
    html, body, [class*="css"] {
        font-family: 'Segoe UI', 'Inter', -apple-system, sans-serif;
    }

    /* ---- Hide default Streamlit chrome ---- */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    header {visibility: hidden;}

    /* ---- Hero header ---- */
    .hero-title {
        text-align: center;
        font-size: 2.4rem;
        font-weight: 800;
        background: linear-gradient(90deg, #38bdf8, #818cf8, #c084fc);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 0.2rem;
        letter-spacing: -0.5px;
    }
    .hero-subtitle {
        text-align: center;
        color: #94a3b8;
        font-size: 1rem;
        margin-bottom: 1.8rem;
    }

    /* ---- Badge row ---- */
    .badge-row {
        display: flex;
        justify-content: center;
        gap: 0.5rem;
        flex-wrap: wrap;
        margin-bottom: 1.8rem;
    }
    .badge {
        background: rgba(56, 189, 248, 0.12);
        border: 1px solid rgba(56, 189, 248, 0.35);
        color: #7dd3fc;
        padding: 0.25rem 0.75rem;
        border-radius: 999px;
        font-size: 0.75rem;
        font-weight: 600;
        letter-spacing: 0.3px;
    }

    /* ---- Card container ---- */
    div[data-testid="stVerticalBlockBorderWrapper"] {
        background: rgba(255, 255, 255, 0.03);
        border: 1px solid rgba(148, 163, 184, 0.15);
        border-radius: 18px;
        padding: 0.5rem;
        box-shadow: 0 8px 30px rgba(0,0,0,0.25);
    }

    .section-heading {
        text-align: center;
        font-size: 1.15rem;
        font-weight: 700;
        color: #f1f5f9;
        margin-bottom: 0.3rem;
    }
    .section-caption {
        text-align: center;
        color: #94a3b8;
        font-size: 0.85rem;
        margin-bottom: 1.2rem;
    }

    /* ---- Buttons ---- */
    .stButton > button, .stDownloadButton > button {
        background: linear-gradient(90deg, #0ea5e9, #6366f1);
        color: white;
        border: none;
        border-radius: 10px;
        padding: 0.6rem 1rem;
        font-weight: 600;
        transition: all 0.2s ease-in-out;
        box-shadow: 0 4px 14px rgba(99, 102, 241, 0.35);
    }
    .stButton > button:hover, .stDownloadButton > button:hover {
        transform: translateY(-1px);
        box-shadow: 0 6px 18px rgba(99, 102, 241, 0.5);
    }

    /* ---- File uploader ---- */
    [data-testid="stFileUploaderDropzone"] {
        background: rgba(15, 23, 42, 0.4);
        border: 1.5px dashed rgba(99, 102, 241, 0.5);
        border-radius: 14px;
    }

    /* ---- Progress bar ---- */
    .stProgress > div > div > div > div {
        background: linear-gradient(90deg, #38bdf8, #818cf8);
    }

    /* ---- Joke / info box ---- */
    div[data-testid="stAlert"] {
        border-radius: 12px;
        border: 1px solid rgba(129, 140, 248, 0.3);
        background: rgba(129, 140, 248, 0.08);
    }

    /* ---- Sidebar ---- */
    section[data-testid="stSidebar"] {
        background: #0b1120;
        border-right: 1px solid rgba(148, 163, 184, 0.12);
    }
    .sidebar-name {
        font-size: 1.15rem;
        font-weight: 800;
        color: #f1f5f9;
        margin-bottom: 0.1rem;
    }
    .sidebar-role {
        color: #7dd3fc;
        font-size: 0.85rem;
        margin-bottom: 1rem;
    }
    .sidebar-heading {
        color: #f1f5f9;
        font-size: 0.9rem;
        font-weight: 700;
        margin-top: 1.2rem;
        margin-bottom: 0.4rem;
        border-bottom: 1px solid rgba(148,163,184,0.15);
        padding-bottom: 0.3rem;
    }
    .skill-pill {
        display: inline-block;
        background: rgba(56, 189, 248, 0.1);
        border: 1px solid rgba(56, 189, 248, 0.3);
        color: #bae6fd;
        padding: 0.15rem 0.6rem;
        border-radius: 999px;
        font-size: 0.72rem;
        margin: 0.15rem 0.2rem 0.15rem 0;
    }

    /* ---- Footer ---- */
    .app-footer {
        text-align: center;
        color: #64748b;
        font-size: 0.8rem;
        margin-top: 2rem;
        padding-top: 1rem;
        border-top: 1px solid rgba(148, 163, 184, 0.12);
    }
</style>
""", unsafe_allow_html=True)

# ============================================================
# Sidebar — HR-friendly project summary
# ============================================================
with st.sidebar:
    st.markdown('<div class="sidebar-name">🎯 Vehicle & Plate Detection</div>', unsafe_allow_html=True)
    st.markdown('<div class="sidebar-role">AI / Computer Vision Portfolio Project</div>', unsafe_allow_html=True)

    st.markdown('<div class="sidebar-heading">📌 About This Project</div>', unsafe_allow_html=True)
    st.write(
        "A real-time computer vision pipeline that detects vehicles in video, "
        "tracks them across frames, locates their number plates, and overlays "
        "the sharpest captured plate crop back onto the vehicle — automatically "
        "selecting the clearest reading from multiple frames."
    )

    st.markdown('<div class="sidebar-heading">🛠️ Tech Stack</div>', unsafe_allow_html=True)
    st.markdown(
        '<span class="skill-pill">Python</span>'
        '<span class="skill-pill">YOLO (Ultralytics)</span>'
        '<span class="skill-pill">OpenCV</span>'
        '<span class="skill-pill">Object Tracking</span>'
        '<span class="skill-pill">Streamlit</span>'
        '<span class="skill-pill">Computer Vision</span>',
        unsafe_allow_html=True
    )

    st.markdown('<div class="sidebar-heading">✨ Key Features</div>', unsafe_allow_html=True)
    st.markdown(
        "- Multi-class detection (vehicles + plates)\n"
        "- Persistent multi-object tracking with unique IDs\n"
        "- Overlap-based plate-to-vehicle matching\n"
        "- Sharpness scoring to auto-select the best plate frame\n"
        "- Live progress feedback during processing\n"
        "- One-click video download"
    )

    st.markdown('<div class="sidebar-heading">👤 Contact</div>', unsafe_allow_html=True)
    st.write("📧 your.email@example.com")
    st.write("🔗 linkedin.com/in/yourprofile")
    st.write("💻 github.com/yourusername")

# ============================================================
# Hero header
# ============================================================
st.markdown('<div class="hero-title">🚗 Vehicle &amp; Number Plate Detection</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="hero-subtitle">Real-time detection, tracking &amp; automatic plate clarity selection powered by YOLO</div>',
    unsafe_allow_html=True
)
st.markdown(
    """
    <div class="badge-row">
        <span class="badge">🧠 YOLO Object Detection</span>
        <span class="badge">🎥 Multi-Object Tracking</span>
        <span class="badge">🔍 Auto Sharpness Selection</span>
        <span class="badge">⚡ Streamlit UI</span>
    </div>
    """,
    unsafe_allow_html=True
)

# ============================================================
# STEP 2: Load the YOLO model
# ============================================================
@st.cache_resource
def load_model():
    model_path = r"first version yolo26n\detect\custom_yolo26\weights\best.pt"
    return YOLO(model_path)

model = load_model()

vehicle_classes = [0, 1, 2]
plate_class = 4

# ============================================================
# STEP 3: Overlap score helper
# ============================================================
def overlap_score(plate_box, vehicle_box):
    px1, py1, px2, py2 = plate_box
    vx1, vy1, vx2, vy2 = vehicle_box
    inter_x1 = max(px1, vx1)
    inter_y1 = max(py1, vy1)
    inter_x2 = min(px2, vx2)
    inter_y2 = min(py2, vy2)
    inter_w = max(0, inter_x2 - inter_x1)
    inter_h = max(0, inter_y2 - inter_y1)
    inter_area = inter_w * inter_h
    plate_area = (px2 - px1) * (py2 - py1)
    if plate_area == 0:
        return 0
    return inter_area / plate_area

# ============================================================
# STEP 4: Jokes to show while processing
# ============================================================
JOKES = [
    "😈 My AI has trust issues. Every pixel looks suspicious.",
    "😈 The model works perfectly... until someone starts recording.",
    "😈 Another false positive. Another therapy session.",
    "😈 The GPU is carrying this project harder than I am.",
    "😈 Debugging: teaching the AI what I forgot to teach it yesterday.",
    "😈 My dataset has more issues than my life.",
    "😈 It's not a bug. It's undocumented intelligence.",
    "😈 The AI classified a bus as 'emotional support vehicle.'",
    "😈 Every frame is innocent until the model says otherwise.",
    "😈 Accuracy is temporary. Bugs are forever.",
    "😈 This model runs on CUDA, caffeine, and bad decisions.",
    "😈 The optimizer gave up. Honestly, same.",
    "😈 My confidence interval is wider than this highway.",
    "😈 The code passed the tests. The demo disagreed.",
    "😈 The AI blinked first. The camera didn't.",
    "😈 Nothing humbles an engineer like production data.",
    "😈 YOLO: You Obviously Labeled it Once.",
    "😈 Every blurry plate is a personal attack.",
    "😈 Runtime: 20 FPS. Heart rate: 200 BPM.",
    "😈 My GPU fan sounds legally classified as a jet engine.",
    "😈 The AI isn't hallucinating. It's being... creatively confident.",
    "😈 Detecting vehicles is easy. Explaining false positives isn't.",
    "😈 Plate not found. Existential crisis detected.",
    "😈 If it works on the first try, check the logs.",
    "😈 My code has two modes: broken and suspiciously working.",
    "😈 The AI is learning. I'm forgetting.",
    "😈 Every successful detection costs one year of my lifespan.",
    "😈 This project is held together by zip ties and stack overflow.",
    "😈 The only thing overfitting here is my anxiety.",
    "😈 I trained an AI to recognize cars. It recognized my mistakes instead.",
]
## Calculating the sharpness of Plate
def calculate_sharpness(image):
    """
    Higher value = sharper/clearer image.
    Lower value = blurrier image.
    """
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    return cv2.Laplacian(gray, cv2.CV_64F).var()
# ============================================================
# STEP 5: Video processing function
# ============================================================
def process_video(input_path, output_path, progress_bar, joke_placeholder, conf_threshold=0.5):
    cap = cv2.VideoCapture(input_path)
    fps = int(cap.get(cv2.CAP_PROP_FPS))
    frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    fourcc = cv2.VideoWriter_fourcc(*'avc1')
    out = cv2.VideoWriter(output_path, fourcc, fps, (frame_width, frame_height))

    best_plates = {}
    frame_count = 0
    last_joke_frame = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frame_count += 1

        results = model.track(frame, persist=True, verbose=False)
        result = results[0]

        vehicle_boxes = []
        plate_boxes = []

        if result.boxes.id is not None:
            for box in result.boxes:
                cls_id = int(box.cls[0])
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                conf = float(box.conf[0])

                if cls_id in vehicle_classes:
                    track_id = int(box.id[0])
                    vehicle_boxes.append((track_id, x1, y1, x2, y2))
                elif cls_id == plate_class and conf >= conf_threshold:
                    plate_boxes.append((conf, x1, y1, x2, y2))

        for track_id, vx1, vy1, vx2, vy2 in vehicle_boxes:
            vehicle_width = vx2 - vx1
            vehicle_height = vy2 - vy1

            cv2.rectangle(frame, (vx1, vy1), (vx2, vy2), (255, 255, 0), 2)

            best_match_score = 0
            best_match_plate = None
            for conf, px1, py1, px2, py2 in plate_boxes:
                score = overlap_score((px1, py1, px2, py2), (vx1, vy1, vx2, vy2))
                if score > best_match_score:
                    best_match_score = score
                    best_match_plate = (conf, px1, py1, px2, py2)

            if best_match_plate is not None and best_match_score > 0:
                conf, px1, py1, px2, py2 = best_match_plate
                plate_crop = frame[py1:py2, px1:px2].copy()

                sharpness = calculate_sharpness(plate_crop)

                existing = best_plates.get(track_id)
                if existing is None or sharpness > existing["sharpness"]:
                    best_plates[track_id] = {
                        "crop": plate_crop,
                        "conf": conf,
                        "sharpness": sharpness
                    }

            if track_id in best_plates:
                plate_crop = best_plates[track_id]["crop"]
                new_width = max(vehicle_width // 2, 1)
                new_height = max(vehicle_height // 7, 1)
                plate_resized = cv2.resize(plate_crop, (new_width, new_height))

                paste_x1 = vx1
                paste_y2 = vy1
                paste_y1 = paste_y2 - new_height
                paste_x2 = paste_x1 + new_width

                if paste_y1 < 0:
                    paste_y1 = 0
                    paste_y2 = new_height
                if paste_x2 > frame.shape[1]:
                    paste_x2 = frame.shape[1]
                    plate_resized = plate_resized[:, 0:(paste_x2 - paste_x1)]

                frame[paste_y1:paste_y2, paste_x1:paste_x2] = plate_resized
                cv2.rectangle(frame, (paste_x1, paste_y1), (paste_x2, paste_y2), (0, 0, 255), 2)

        out.write(frame)

        if total_frames > 0:
            progress_bar.progress(min(frame_count / total_frames, 1.0))

        # ---- Show a new joke every ~50 frames ----
        if frame_count - last_joke_frame > 50:
            joke_placeholder.info(random.choice(JOKES))
            last_joke_frame = frame_count

    cap.release()
    out.release()
    

# ============================================================
# STEP 6: Session state to control the flow
# ============================================================
if "stage" not in st.session_state:
    st.session_state.stage = "upload"   # upload -> processing -> done
if "output_path" not in st.session_state:
    st.session_state.output_path = None

# ============================================================
# STEP 7: The central box (upload / processing / done)
# ============================================================
box = st.container(border=True)

with box:
    # ---------------- STAGE 1: Upload ----------------
    if st.session_state.stage == "upload":
        st.markdown('<div class="section-heading">📤 Upload Video for Detection</div>', unsafe_allow_html=True)
        st.markdown('<div class="section-caption">Supported formats: MP4, AVI, MOV, MKV</div>', unsafe_allow_html=True)
        uploaded_file = st.file_uploader(" ", type=["mp4", "avi", "mov", "mkv"], label_visibility="collapsed")

        if uploaded_file is not None:
            st.markdown(
                f"<p style='text-align:center; color:#94a3b8; font-size:0.85rem;'>"
                f"✅ <b>{uploaded_file.name}</b> ready — {round(uploaded_file.size / (1024*1024), 2)} MB</p>",
                unsafe_allow_html=True
            )
            if st.button("🚀 Start Detection", use_container_width=True):
                input_temp = tempfile.NamedTemporaryFile(delete=False, suffix=".mp4")
                input_temp.write(uploaded_file.read())
                input_temp.close()

                st.session_state.input_path = input_temp.name
                st.session_state.stage = "processing"
                st.rerun()

    # ---------------- STAGE 2: Processing ----------------
    elif st.session_state.stage == "processing":
        st.markdown('<div class="section-heading">⚙️ Detecting Vehicles &amp; Plates...</div>', unsafe_allow_html=True)
        st.markdown('<div class="section-caption">Sit tight — tracking objects and picking the clearest plates frame by frame</div>', unsafe_allow_html=True)
        progress_bar = st.progress(0)
        joke_placeholder = st.empty()

        output_path = os.path.join(tempfile.gettempdir(), "output_video.mp4")
        process_video(st.session_state.input_path, output_path, progress_bar, joke_placeholder)

        st.session_state.output_path = output_path
        st.session_state.stage = "done"
        st.rerun()

    # ---------------- STAGE 3: Done ----------------
    elif st.session_state.stage == "done":
        st.markdown('<div class="section-heading">✅ Detection Complete!</div>', unsafe_allow_html=True)
        st.markdown('<div class="section-caption">Your processed video is ready to preview and download</div>', unsafe_allow_html=True)
        st.video(st.session_state.output_path)

        with open(st.session_state.output_path, "rb") as f:
            st.download_button(
                label="⬇️ Download Processed Video",
                data=f,
                file_name="processed_video.mp4",
                mime="video/mp4",
                use_container_width=True
            )

# ============================================================
# STEP 8: Start New Detection button (only shown after done)
# ============================================================
if st.session_state.stage == "done":
    st.markdown("---")
    if st.button("🔄 Start New Detection", use_container_width=True):
        st.session_state.stage = "upload"
        st.session_state.output_path = None
        st.rerun()

# ============================================================
# Footer
# ============================================================
st.markdown(
    '<div class="app-footer">Built with YOLO, OpenCV &amp; Streamlit · '
    'Computer Vision Portfolio Project</div>',
    unsafe_allow_html=True
)