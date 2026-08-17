import streamlit as st
import pickle
import pandas as pd
import re

# Translation & language detection
from langdetect import detect, DetectorFactory
from deep_translator import GoogleTranslator

# Consistent language detection
DetectorFactory.seed = 0


# =========================================================
# PAGE CONFIGURATION
# =========================================================

st.set_page_config(
    page_title="TruthLens AI",
    page_icon="📰",
    layout="wide"
)


# =========================================================
# CUSTOM CSS
# =========================================================

st.markdown("""
<style>

.stApp {
    background: linear-gradient(135deg, #f7f3ff, #eee7ff);
}

/* Main title */
.main-title {
    text-align: center;
    color: #5424a8;
    font-size: 58px;
    font-weight: 800;
    margin-top: 20px;
}

/* Subtitle */
.subtitle {
    text-align: center;
    color: #7435df;
    font-size: 26px;
    margin-bottom: 35px;
}

/* Description */
.description {
    text-align: center;
    color: #444;
    font-size: 19px;
    margin-bottom: 35px;
}

/* Section heading */
.section-title {
    color: #5424a8;
    font-size: 27px;
    font-weight: 700;
    margin-top: 20px;
}

/* Button */
.stButton > button {
    background: linear-gradient(90deg, #7b2ff7, #9b51ff);
    color: white;
    border: none;
    border-radius: 14px;
    padding: 12px 30px;
    font-size: 17px;
    font-weight: 600;
    width: 100%;
}

.stButton > button:hover {
    background: linear-gradient(90deg, #6420d8, #8739e8);
    color: white;
}

/* Result cards */
.result-card {
    background: white;
    padding: 30px;
    border-radius: 20px;
    margin-top: 30px;
    text-align: center;
    box-shadow: 0px 8px 25px rgba(90, 50, 150, 0.15);
}

/* Fake result */
.fake-result {
    border-left: 10px solid #e11d48;
}

.fake-title {
    color: #e11d48;
    font-size: 32px;
    font-weight: 800;
}

/* Real result */
.real-result {
    border-left: 10px solid #16a34a;
}

.real-title {
    color: #16a34a;
    font-size: 32px;
    font-weight: 800;
}

/* Probability cards */
.prob-card {
    background: white;
    border-radius: 20px;
    padding: 30px;
    text-align: center;
    box-shadow: 0px 8px 25px rgba(90, 50, 150, 0.12);
}

.prob-title {
    color: #5424a8;
    font-size: 20px;
    font-weight: 600;
}

.prob-value {
    color: #5424a8;
    font-size: 38px;
    font-weight: 800;
    margin-top: 10px;
}

/* Footer */
.footer {
    text-align: center;
    color: #666;
    margin-top: 50px;
    padding: 20px;
}

</style>
""", unsafe_allow_html=True)


# =========================================================
# LOAD MODEL & VECTORIZER
# =========================================================

@st.cache_resource
def load_assets():
    with open("fake_news_model.pkl", "rb") as file:
        loaded_model = pickle.load(file)

    with open("tfidf_vectorizer.pkl", "rb") as file:
        loaded_vectorizer = pickle.load(file)

    return loaded_model, loaded_vectorizer


try:
    model, vectorizer = load_assets()
except Exception as e:
    st.error(
        "❌ Model files load nahi ho pa rahe hain. "
        "Check karein ki fake_news_model.pkl aur "
        "tfidf_vectorizer.pkl same folder mein hain."
    )
    st.error(str(e))
    st.stop()


# =========================================================
# HEADER
# =========================================================

st.markdown('<div class="main-title">📰 TruthLens AI</div>', unsafe_allow_html=True)
st.markdown('<div class="subtitle">Multilingual Fake News Detection System</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="description">🌐 AI-powered system that analyzes news and predicts whether it is Fake or Real.</div>',
    unsafe_allow_html=True
)


# =========================================================
# NEWS INPUT
# =========================================================

st.markdown('<div class="section-title">📝 Enter News Article / Headline</div>', unsafe_allow_html=True)

news_text = st.text_area(
    "",
    placeholder="Paste your news article or headline here...",
    height=220
)

check_news = st.button("🔍 CHECK NEWS")


# =========================================================
# OPTIMIZED ENGLISH DETECTION FUNCTION
# =========================================================

def looks_like_english(text):
    words = re.findall(r"[A-Za-z]+", text)
    if not words:
        return False

    english_words = {
        "is", "are", "was", "were", "has", "have", "had", "the", "a", "an",
        "and", "or", "of", "to", "in", "on", "for", "with", "from", "news",
        "said", "says", "will", "this", "that", "new", "government", "india",
        "married", "launch", "launched", "tested", "testing", "successfully",
        "success", "students", "country", "people", "minister", "president",
        "scheme", "school", "college", "university"
    }

    matches = sum(1 for word in words if word.lower() in english_words)

    # Short English headlines
    if len(words) <= 8 and matches >= 1:
        return True

    # English alphabet ratio optimization
    non_space_count = len(re.sub(r"\s+", "", text))
    if non_space_count > 0:
        letters_count = sum(len(w) for w in words)
        if (letters_count / non_space_count) > 0.80:
            return True

    return False


# =========================================================
# PREDICTION LOGIC
# =========================================================

if check_news:

    clean_input = news_text.strip()

    if not clean_input:
        st.warning("⚠️ Please enter some news text first.")
        st.stop()

    # Language Detection
    if looks_like_english(clean_input):
        detected_language = "en"
        language_name = "English"
    else:
        try:
            detected_language = detect(clean_input)
            language_names = {
                "hi": "Hindi", "en": "English", "fr": "French", "de": "German",
                "es": "Spanish", "it": "Italian", "pt": "Portuguese", "ru": "Russian",
                "ar": "Arabic", "bn": "Bengali", "gu": "Gujarati", "mr": "Marathi",
                "pa": "Punjabi", "ta": "Tamil", "te": "Telugu", "kn": "Kannada", "ml": "Malayalam"
            }
            language_name = language_names.get(detected_language, detected_language.upper())
        except Exception:
            detected_language = "en"
            language_name = "English"

    st.info(f"🌍 Detected Language: **{language_name}**")

    # Translation
    text_for_model = clean_input
    if detected_language != "en":
        try:
            with st.spinner("🌐 Translating news into English..."):
                truncated_text = clean_input[:4500]
                text_for_model = GoogleTranslator(source="auto", target="en").translate(truncated_text)

            st.success("🔤 News translated into English for analysis.")
            with st.expander("📖 View English Translation"):
                st.write(text_for_model)

        except Exception as e:
            st.warning("⚠️ Translation could not be completed. Original text will be analyzed.")
            text_for_model = clean_input

    # Vectorization
    try:
        news_vector = vectorizer.transform([text_for_model])
    except Exception as e:
        st.error("❌ Text vectorization error.")
        st.error(str(e))
        st.stop()

    # Model Prediction
    try:
        prediction = model.predict(news_vector)[0]
    except Exception as e:
        st.error("❌ Machine Learning prediction error.")
        st.error(str(e))
        st.stop()

    # Robust Probability Calculation
    fake_probability = None
    real_probability = None

    if hasattr(model, "predict_proba"):
        try:
            probs = model.predict_proba(news_vector)[0]
            classes = [str(c).lower().strip() for c in list(model.classes_)]

            fake_idx = next((i for i, c in enumerate(classes) if c in ["0", "fake", "false"]), None)
            real_idx = next((i for i, c in enumerate(classes) if c in ["1", "real", "true"]), None)

            if fake_idx is not None and real_idx is not None:
                fake_probability = probs[fake_idx] * 100
                real_probability = probs[real_idx] * 100
            elif len(probs) >= 2:
                # Default 0 index as Fake and 1 index as Real if labels are unknown
                fake_probability = probs[0] * 100
                real_probability = probs[1] * 100

        except Exception as e:
            st.warning("⚠️ Probability calculation could not be completed.")

    # Final Result Mapping
    is_fake = str(prediction).lower().strip() in ["0", "fake", "false"]

    # Result Display
    if is_fake:
        st.markdown(
            """
            <div class="result-card fake-result">
                <div class="fake-title">🚨 FAKE NEWS</div>
                <p>The machine learning model classified this news as potentially fake or misleading.</p>
            </div>
            """,
            unsafe_allow_html=True
        )
    else:
        st.markdown(
            """
            <div class="result-card real-result">
                <div class="real-title">✅ REAL NEWS</div>
                <p>The machine learning model classified this news as potentially authentic.</p>
            </div>
            """,
            unsafe_allow_html=True
        )

    # Probability Cards & Chart Display
    if fake_probability is not None and real_probability is not None:
        st.markdown('<div class="section-title">📊 Prediction Confidence</div>', unsafe_allow_html=True)

        col1, col2 = st.columns(2)

        with col1:
            st.markdown(
                f"""
                <div class="prob-card">
                    <div class="prob-title">🚨 Fake Probability</div>
                    <div class="prob-value">{fake_probability:.2f}%</div>
                </div>
                """,
                unsafe_allow_html=True
            )

        with col2:
            st.markdown(
                f"""
                <div class="prob-card">
                    <div class="prob-title">✅ Real Probability</div>
                    <div class="prob-value">{real_probability:.2f}%</div>
                </div>
                """,
                unsafe_allow_html=True
            )

        # Graph
        st.markdown('<div class="section-title">📈 Prediction Probability Graph</div>', unsafe_allow_html=True)

        chart_df = pd.DataFrame(
            {
                "Category": ["Fake News", "Real News"],
                "Probability (%)": [fake_probability, real_probability]
            }
        )

        st.bar_chart(chart_df, x="Category", y="Probability (%)")

    # Disclaimer
    st.info(
        "ℹ️ Note: This result is an ML-based prediction. "
        "A high probability does not guarantee that a news "
        "claim is factually true or false."
    )


# =========================================================
# FOOTER
# =========================================================

st.markdown(
    """
    <div class="footer">
        📰 TruthLens AI &nbsp; | &nbsp; AI-Based Fake News Detection System
    </div>
    """,
    unsafe_allow_html=True
)