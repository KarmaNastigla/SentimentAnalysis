import streamlit as st
import requests
import matplotlib.pyplot as plt

# Page config
st.set_page_config(page_title="BERT Sentiment Analyzer", layout="wide")

# Custom CSS
st.markdown("""
<style>
    .positive {color: green; font-weight: bold;}
    .negative {color: red; font-weight: bold;}
    .header {font-size: 2.5rem; color: #1f77b4;}
</style>
""", unsafe_allow_html=True)

# App title
st.markdown('<h1 class="header">🧠 BERT Sentiment Analysis</h1>', unsafe_allow_html=True)

API_URL = "http://backend:8000"


def get_health():
    try:
        response = requests.get(f"{API_URL}/health", timeout=5)
        return response.json()
    except:
        return None


def get_prediction(text):
    try:
        response = requests.post(
            f"{API_URL}/predict",
            json={"text": text},
            timeout=10
        )
        return response.json()
    except Exception as e:
        st.error(f"API Error: {e}")
        return None


# Sidebar with health status
with st.sidebar:
    st.header("System Status")
    health = get_health()
    if health:
        st.success(f"✅ API: {health['status']}")
        st.info(f"🤖 Model: {'Loaded' if health['model_loaded'] else 'Not loaded'}")
    else:
        st.error("❌ API unavailable")

# Main input
text_input = st.text_area(
    "Enter text for sentiment analysis:",
    height=150,
    placeholder="Type your text here...",
    help="Enter any text to analyze its sentiment"
)

if st.button("Analyze Sentiment", type="primary"):
    if text_input.strip():
        with st.spinner("Analyzing sentiment..."):
            result = get_prediction(text_input)

        if result:
            # Display results
            col1, col2 = st.columns(2)

            with col1:
                st.subheader("📊 Results")
                sentiment = result["sentiment"]
                st.markdown(f"**Sentiment**: <span class='{sentiment}'>{sentiment.upper()}</span>",
                            unsafe_allow_html=True)
                st.write(f"**Confidence**: {result['confidence']:.3f}")
                st.write(f"**Text length**: {result['text_length']} characters")
                st.progress(result["confidence"])

            with col2:
                # Probability chart
                fig, ax = plt.subplots(figsize=(8, 4))
                sentiments = list(result["probabilities"].keys())
                probs = list(result["probabilities"].values())
                colors = ['red' if s == 'negative' else 'green' for s in sentiments]

                bars = ax.bar(sentiments, probs, color=colors, alpha=0.7)
                ax.set_ylabel('Probability')
                ax.set_ylim(0, 1)

                for bar, prob in zip(bars, probs):
                    height = bar.get_height()
                    ax.text(bar.get_x() + bar.get_width() / 2., height + 0.01,
                            f'{prob:.3f}', ha='center', va='bottom')

                st.pyplot(fig)

            # Additional info
            with st.expander("📝 Text Details"):
                st.write(f"**Original**: {text_input}")
                st.write(f"**Cleaned**: {result['cleaned_text']}")

            with st.expander("📋 Raw Response"):
                st.json(result)
    else:
        st.warning("Please enter some text to analyze.")

# Footer
st.markdown("---")
st.caption("Powered by BERT • FastAPI • Streamlit • Docker")