import streamlit as st
from PIL import Image
import tempfile
import os

from image_predictor import predict_image
from audio_predictor import predict_audio


# ============================================================
# PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="DeepShield AI",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ============================================================
# CUSTOM CSS
# ============================================================

st.markdown("""
<style>

.main {
    background-color: #0b1120;
}

/* ============================================================
   SIDEBAR
   ============================================================ */

[data-testid="stSidebar"] {
    background-color: #111827;
    min-width: 290px;
    max-width: 290px;
}

[data-testid="stSidebar"] > div:first-child {
    padding: 28px 18px;
}

[data-testid="stSidebar"] * {
    color: white;
}

.sidebar-title {
    font-size: 27px;
    font-weight: 800;
    margin-bottom: 5px;
    color: white;
}

.sidebar-subtitle {
    color: #9ca3af;
    font-size: 14px;
    margin-bottom: 30px;
}

[data-testid="stSidebar"] .stRadio label {
    font-size: 17px !important;
    font-weight: 600 !important;
    padding: 13px 8px !important;
    margin: 5px 0 !important;
}


/* ============================================================
   LOGIN PAGE
   ============================================================ */

.login-container {
    max-width: 470px;
    margin: 70px auto;
    padding: 45px 45px 40px 45px;

    background: #111827;

    border-radius: 22px;

    border: 1px solid #263244;

    box-shadow:
        0 20px 60px rgba(0, 0, 0, 0.45);
}

.login-logo {
    text-align: center;
    font-size: 58px;
    margin-bottom: 5px;
}

.login-title {
    text-align: center;
    font-size: 32px;
    font-weight: 800;
    color: white;
    margin-bottom: 5px;
}

.login-subtitle {
    text-align: center;
    color: #9ca3af;
    font-size: 15px;
    margin-bottom: 35px;
}

.login-info {
    text-align: center;
    color: #6b7280;
    font-size: 13px;
    margin-top: 25px;
}


/* ============================================================
   DASHBOARD CARDS
   ============================================================ */

.dashboard-card {
    background: #111827;

    padding: 28px;

    border-radius: 18px;

    border: 1px solid #263244;

    margin-bottom: 20px;

    min-height: 180px;
}

.result-card {
    background: #111827;

    padding: 30px;

    border-radius: 18px;

    border: 1px solid #263244;

    text-align: center;
}

.result-title {
    font-size: 30px;
    font-weight: 700;
}

.metric {
    font-size: 40px;
    font-weight: 800;
}


/* ============================================================
   RESULT LABELS
   ============================================================ */

.real-result {
    font-size: 42px;
    font-weight: 800;
    text-align: center;
    color: #22c55e;
    margin: 15px 0;
}

.fake-result {
    font-size: 42px;
    font-weight: 800;
    text-align: center;
    color: #ef4444;
    margin: 15px 0;
}


/* ============================================================
   FOOTER
   ============================================================ */

.footer {
    text-align: center;

    color: #6b7280;

    margin-top: 50px;

    padding-bottom: 20px;
}

</style>
""", unsafe_allow_html=True)


# ============================================================
# SESSION STATE
# ============================================================

if "logged_in" not in st.session_state:
    st.session_state.logged_in = False


# ============================================================
# LOGIN PAGE
# ============================================================

if not st.session_state.logged_in:

    st.markdown(
        '<div class="login-container">',
        unsafe_allow_html=True
    )

    # Logo

    st.markdown(
        '<div class="login-logo">🛡️</div>',
        unsafe_allow_html=True
    )

    # Title

    st.markdown(
        '<div class="login-title">'
        'DeepShield AI'
        '</div>',
        unsafe_allow_html=True
    )

    # Subtitle

    st.markdown(
        '<div class="login-subtitle">'
        'Multimodal Deepfake Detection System'
        '</div>',
        unsafe_allow_html=True
    )

    # Username

    username = st.text_input(
        "Username",
        placeholder="Enter your username"
    )

    # Password

    password = st.text_input(
        "Password",
        type="password",
        placeholder="Enter your password"
    )

    st.write("")

    # Login button

    if st.button(
        "🔐  Sign In",
        use_container_width=True
    ):

        if username == "admin" and password == "admin123":

            st.session_state.logged_in = True

            st.rerun()

        else:

            st.error(
                "Invalid username or password."
            )

    # Login information

    st.markdown(
        '<div class="login-info">'
        'Secure access to your AI media analysis dashboard'
        '</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="login-info">'
        'Demo Login: admin / admin123'
        '</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '</div>',
        unsafe_allow_html=True
    )

    st.stop()


# ============================================================
# SIDEBAR NAVIGATION
# ============================================================

with st.sidebar:

    st.markdown(
        '<div class="sidebar-title">'
        '🛡️ DeepShield AI'
        '</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="sidebar-subtitle">'
        'Multimodal Deepfake Detection'
        '</div>',
        unsafe_allow_html=True
    )

    st.divider()

    page = st.radio(
        "Navigation",
        [
            "🏠 Dashboard",
            "🖼️ Image Analysis",
            "🎙️ Audio Analysis",
            "🎥 Video Analysis"
        ],
        label_visibility="collapsed"
    )

    st.divider()

    if st.button(
        "Logout",
        use_container_width=True
    ):

        st.session_state.logged_in = False

        st.rerun()


# ============================================================
# DASHBOARD
# ============================================================

if page == "🏠 Dashboard":

    st.title("Welcome to DeepShield AI")

    st.write(
        "A multimodal system for detecting "
        "AI-generated and manipulated digital media."
    )

    st.divider()

    col1, col2, col3 = st.columns(3)

    # IMAGE

    with col1:

        st.markdown(
            """
            <div class="dashboard-card">

            <h2>🖼️ Image</h2>

            <p>
            Detect AI-generated, edited and
            real images.
            </p>

            <h3>ONLINE</h3>

            </div>
            """,
            unsafe_allow_html=True
        )

    # AUDIO

    with col2:

        st.markdown(
            """
            <div class="dashboard-card">

            <h2>🎙️ Audio</h2>

            <p>
            Analyze audio for synthetic
            or deepfake speech.
            </p>

            <h3>ONLINE</h3>

            </div>
            """,
            unsafe_allow_html=True
        )

    # VIDEO

    with col3:

        st.markdown(
            """
            <div class="dashboard-card">

            <h2>🎥 Video</h2>

            <p>
            Video analysis module.
            </p>

            <h3>COMING SOON</h3>

            </div>
            """,
            unsafe_allow_html=True
        )

    st.divider()

    st.subheader("System Overview")

    col1, col2, col3, col4 = st.columns(4)

    with col1:

        st.metric(
            "Modalities",
            "3"
        )

    with col2:

        st.metric(
            "Active Models",
            "2"
        )

    with col3:

        st.metric(
            "Image Classes",
            "3"
        )

    with col4:

        st.metric(
            "Audio Classes",
            "2"
        )


# ============================================================
# IMAGE ANALYSIS
# ============================================================

elif page == "🖼️ Image Analysis":

    st.title("🖼️ Image Analysis")

    st.write(
        "Upload an image to classify it as "
        "**AI-generated, Edited, or Real**."
    )

    st.divider()

    uploaded_file = st.file_uploader(
        "Choose an image",
        type=[
            "jpg",
            "jpeg",
            "png",
            "webp"
        ],
        key="image_upload"
    )

    if uploaded_file:

        image = Image.open(uploaded_file)

        col1, col2 = st.columns([1, 1])

        # IMAGE PREVIEW

        with col1:

            st.image(
                image,
                caption="Uploaded Image",
                use_container_width=True
            )

        # IMAGE RESULT

        with col2:

            st.markdown(
                '<div class="result-card">',
                unsafe_allow_html=True
            )

            if st.button(
                "🔍 Analyze Image",
                use_container_width=True
            ):

                try:

                    with st.spinner(
                        "Analyzing image..."
                    ):

                        result = predict_image(image)

                    st.success(
                        "Analysis completed"
                    )

                    # MAIN PREDICTION

                    st.markdown(
                        '<div class="result-title">'
                        f'{result["label"]}'
                        '</div>',
                        unsafe_allow_html=True
                    )

                    # CONFIDENCE

                    st.markdown(
                        '<div class="metric">'
                        f'{result["confidence"] * 100:.2f}%'
                        '</div>',
                        unsafe_allow_html=True
                    )

                    st.caption(
                        "Prediction confidence"
                    )

                except Exception as e:

                    st.error(
                        f"Image analysis failed: {e}"
                    )

            st.markdown(
                '</div>',
                unsafe_allow_html=True
            )


# ============================================================
# AUDIO ANALYSIS
# ============================================================

elif page == "🎙️ Audio Analysis":

    st.title("🎙️ Audio Analysis")

    st.write(
        "Upload an audio recording to determine "
        "whether it is **REAL or FAKE**."
    )

    st.divider()

    uploaded_file = st.file_uploader(
        "Choose an audio file",
        type=[
            "wav",
            "mp3",
            "mpeg",
            "ogg",
            "m4a"
        ],
        key="audio_upload"
    )

    if uploaded_file:

        # AUDIO PLAYER

        st.audio(uploaded_file)

        st.write("")

        if st.button(
            "🔍 Analyze Audio",
            use_container_width=True
        ):

            suffix = os.path.splitext(
                uploaded_file.name
            )[1]

            temp_path = None

            try:

                # SAVE TEMPORARY AUDIO

                with tempfile.NamedTemporaryFile(
                    delete=False,
                    suffix=suffix
                ) as temp:

                    temp.write(
                        uploaded_file.getbuffer()
                    )

                    temp_path = temp.name

                # AUDIO DETECTION

                with st.spinner(
                    "Analyzing audio..."
                ):

                    result = predict_audio(
                        temp_path
                    )

                st.success(
                    "Audio analysis completed"
                )

                # ==================================================
                # GET SYNTHETIC SCORE
                # ==================================================

                score = float(
                    result["synthetic_score"]
                )

                # ==================================================
                # REAL / FAKE CLASSIFICATION
                # ==================================================

                if score >= 0.5:

                    audio_result = "FAKE"

                    result_class = "fake-result"

                else:

                    audio_result = "REAL"

                    result_class = "real-result"

                # ==================================================
                # MAIN RESULT
                # ==================================================

                st.markdown(
                    '<div class="result-card">',
                    unsafe_allow_html=True
                )

                st.subheader(
                    "Detection Result"
                )

                st.markdown(
                    f'<div class="{result_class}">'
                    f'{audio_result}'
                    f'</div>',
                    unsafe_allow_html=True
                )

                st.markdown(
                    '</div>',
                    unsafe_allow_html=True
                )

                st.write("")

                # ==================================================
                # DETAILS
                # ==================================================

                col1, col2, col3 = st.columns(3)

                with col1:

                    st.metric(
                        "Detection Score",
                        f"{score * 100:.2f}%"
                    )

                with col2:

                    st.metric(
                        "Duration",
                        f'{result["duration"]:.2f}s'
                    )

                with col3:

                    st.metric(
                        "Segments",
                        result["segments"]
                    )

                # ==================================================
                # SCORE BAR
                # ==================================================

                st.write("Synthetic Speech Score")

                st.progress(
                    min(
                        max(score, 0.0),
                        1.0
                    )
                )

                # ==================================================
                # EXPLANATION
                # ==================================================

                if score >= 0.5:

                    st.error(
                        "The audio has a high synthetic-speech "
                        "score and is classified as FAKE."
                    )

                else:

                    st.success(
                        "The audio has a low synthetic-speech "
                        "score and is classified as REAL."
                    )

                # ==================================================
                # DISCLAIMER
                # ==================================================

                st.caption(
                    "Note: The model score is uncalibrated. "
                    "REAL/FAKE is determined using a 50% "
                    "application threshold."
                )

            except Exception as e:

                st.error(
                    f"Audio analysis failed: {e}"
                )

            finally:

                # DELETE TEMPORARY FILE

                if (
                    temp_path
                    and os.path.exists(temp_path)
                ):

                    os.remove(temp_path)


# ============================================================
# VIDEO ANALYSIS
# ============================================================

elif page == "🎥 Video Analysis":

    st.title("🎥 Video Analysis")

    st.write(
        "Video deepfake analysis module."
    )

    st.divider()

    uploaded_file = st.file_uploader(
        "Choose a video",
        type=[
            "mp4",
            "avi",
            "mov",
            "mkv"
        ],
        key="video_upload"
    )

    if uploaded_file:

        st.video(uploaded_file)

        st.info(
            "Video detection is currently "
            "under development."
        )

        st.button(
            "🔍 Analyze Video",
            disabled=True,
            use_container_width=True
        )

    else:

        st.info(
            "Upload a video file to preview it."
        )


# ============================================================
# FOOTER
# ============================================================

st.markdown(
    """
    <div class="footer">
        DeepShield AI • Multimodal Deepfake Detection System
    </div>
    """,
    unsafe_allow_html=True
)