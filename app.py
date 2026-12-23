import numpy as np
import joblib
import streamlit as st
import matplotlib.pyplot as plt
from preprocess import preprocess, SAMPLE_RATE
from features import get_mfcc

WINDOW = 5 * SAMPLE_RATE
TEAL, TEAL_BG = "#0F766E", "#CCFBF1"
AMBER, AMBER_BG = "#B45309", "#FEF3C7"

st.set_page_config(page_title="Lung Sound Analysis", page_icon="🫁", layout="wide")

st.markdown("""
<style>
.block-container {padding-top: 3.5rem; max-width: 1100px;}
.banner {background: linear-gradient(90deg, #0F766E, #115E59); color: white;
         padding: 1.4rem 1.8rem; border-radius: 14px; margin-bottom: 1rem;}
.banner h1 {color: white; margin: 0; font-size: 1.8rem;}
.banner p {margin: .3rem 0 0; opacity: .9;}
.notice {background: #FEF3C7; border-left: 5px solid #B45309; padding: .8rem 1rem;
         border-radius: 8px; color: #78350F; margin-bottom: 1rem;}
.card {border: 1px solid #E5E7EB; border-radius: 14px; padding: 1.2rem 1.4rem;
       background: white; color: #111827; height: 100%; min-height: 120px;}
.label {font-size: .8rem; color: #6B7280; text-transform: uppercase; letter-spacing: .05em;}
.big {font-size: 2.6rem; font-weight: 700; line-height: 1.1;}
.bar {height: 12px; border-radius: 6px; background: #E5E7EB; overflow: hidden; margin-top: .6rem;}
.bar > div {height: 100%;}
.head {display: flex; align-items: center; gap: 1rem;}
.icon-circle {width: 76px; height: 76px; border-radius: 50%; display: flex;
              align-items: center; justify-content: center; font-size: 2.3rem;
              animation: breathe 4s ease-in-out infinite;}
.breathe {display: inline-block; animation: breathe 4s ease-in-out infinite;}
.pill {display: inline-block; padding: .2rem .7rem; border-radius: 999px;
       font-size: .75rem; font-weight: 700; letter-spacing: .04em;}
.dot {display: inline-block; width: 14px; height: 14px; border-radius: 50%; margin-right: 6px;}
@keyframes breathe {0%, 100% {transform: scale(1);} 50% {transform: scale(1.12);}}
</style>
""", unsafe_allow_html=True)

@st.cache_resource
def load_model():
    return joblib.load("copd_model.joblib")

model = load_model()

with st.sidebar:
    st.header("ℹ️ About")
    st.write("Research prototype that compares a lung sound recording with "
             "patterns learned from a public dataset (ICBHI 2017).")
    st.subheader("⚠️ Limitations")
    st.write("- Trained on 86 patients\n"
             "- About 54% of COPD patients found in cross-validation\n"
             "- Expects stethoscope recordings, not phone audio\n"
             "- Cannot detect exacerbation or severity")

st.markdown("""
<div class="banner">
<h1><span class="breathe">🫁</span> Lung Sound Analysis</h1>
<p>Experimental COPD screening support using respiratory sound and machine learning</p>
</div>
<div class="notice"><b>Research prototype, not a medical device.</b>
It cannot diagnose COPD. Any result must be reviewed by a qualified doctor.</div>
""", unsafe_allow_html=True)

uploaded = st.file_uploader("Upload a lung sound recording (.wav, at least 5 seconds)",
                            type=["wav"])
st.caption("Please don't upload real patient recordings. This app does not save uploaded files.")

if uploaded is None:
    steps = [("📤", "1. Upload", "Add a .wav lung sound recording."),
             ("🎛️", "2. Process", "Noise is filtered and the audio is split into 5-second windows."),
             ("📊", "3. Review", "Each window is scored, then the scores are averaged.")]
    for column, (icon, title, text) in zip(st.columns(3), steps):
        column.markdown(
            f'<div class="card"><div style="font-size:1.9rem;">{icon}</div>'
            f'<b>{title}</b><br>{text}</div>', unsafe_allow_html=True)
    st.stop()

with st.spinner("Analysing recording..."):
    sound = preprocess(uploaded)
    starts = list(range(0, len(sound) - WINDOW + 1, WINDOW))
    if len(starts) == 0:
        st.error("The recording is shorter than 5 seconds.")
        st.stop()
    mfccs = [get_mfcc(sound[s:s + WINDOW]) for s in starts]
    rows = [np.concatenate([m.mean(axis=1), m.std(axis=1)]) for m in mfccs]
    scores = model.predict_proba(np.array(rows))[:, 1]

score = scores.mean()
leaning = int((scores >= 0.5).sum())
copd_like = score >= 0.5

colour = AMBER if copd_like else TEAL
tint = AMBER_BG if copd_like else TEAL_BG
icon = "🩺" if copd_like else "🫁"
badge = "COPD-LIKE PATTERN" if copd_like else "NON-COPD-LIKE PATTERN"
message = ("Pattern more similar to COPD recordings in the training data. "
           "A doctor can assess this properly."
           if copd_like else
           "Pattern more similar to non-COPD recordings in the training data.")
dots = "".join(
    f'<span class="dot" style="background:{AMBER if s >= 0.5 else TEAL};"></span>'
    for s in scores)

tab_result, tab_signal, tab_features = st.tabs(["📋 Result", "〰️ Signal", "🧮 Features"])

with tab_result:
    left, right = st.columns([3, 2])
    left.markdown(f"""
<div class="card" style="border-left: 6px solid {colour};">
<div class="head">
<div class="icon-circle" style="background:{tint};">{icon}</div>
<div>
<span class="pill" style="background:{tint}; color:{colour};">{badge}</span>
<div class="label" style="margin-top:.4rem;">COPD-like score (average of windows)</div>
<div class="big" style="color:{colour};">{score:.0%}</div>
</div>
</div>
<div class="bar"><div style="width:{score*100:.0f}%; background:{colour};"></div></div>
<p style="margin-top:.8rem;"><b>{message}</b><br>This is a pattern similarity, not a diagnosis.</p>
<div class="label" style="margin-bottom:.3rem;">Each 5-second window</div>
<div>{dots}</div>
</div>""", unsafe_allow_html=True)
    right.markdown(f"""
<div class="card">
<div class="label">Recording summary</div>
<p style="margin:.6rem 0 0; line-height:1.9;">
⏱️ Duration: <b>{len(sound)/SAMPLE_RATE:.1f} s</b><br>
🎞️ Windows analysed: <b>{len(starts)}</b><br>
🟠 Windows leaning COPD-like: <b>{leaning}</b></p>
</div>""", unsafe_allow_html=True)

    st.subheader("Score for each 5-second window")
    fig, ax = plt.subplots(figsize=(9, 2.8))
    ax.bar(range(1, len(scores) + 1), scores, color=colour)
    ax.axhline(0.5, color="grey", linestyle="--", linewidth=1)
    ax.set_ylim(0, 1)
    ax.set_xlabel("Window")
    ax.set_xticks(range(1, len(scores) + 1))
    ax.set_ylabel("Score")
    ax.spines[["top", "right"]].set_visible(False)
    st.pyplot(fig)
    st.caption("Scores that jump around between windows mean the model is unsure. "
               "Please seek professional medical assessment for any health concern.")

with tab_signal:
    st.audio(uploaded.getvalue())
    fig, ax = plt.subplots(figsize=(10, 3))
    ax.plot(np.arange(len(sound)) / SAMPLE_RATE, sound, color=TEAL, linewidth=0.6)
    ax.set_xlabel("Time (seconds)")
    ax.spines[["top", "right"]].set_visible(False)
    st.pyplot(fig)
    st.caption("Filtered (100 to 1800 Hz) and scaled signal that the model sees.")

with tab_features:
    fig, ax = plt.subplots(figsize=(10, 3.5))
    image = ax.imshow(mfccs[0][1:], aspect="auto", origin="lower", cmap="viridis",
                      extent=[0, 157, 0.5, 19.5])
    ax.set_xlabel("Time slice")
    ax.set_ylabel("MFCC number")
    fig.colorbar(image, ax=ax)
    st.pyplot(fig)
    st.caption("MFCC features of the first 5-second window.")  