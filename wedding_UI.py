import requests
import streamlit as st


# =========================================================
# PAGE CONFIGURATION
# =========================================================

st.set_page_config(
    page_title="AI Wedding Planner",
    page_icon="💍",
    layout="wide"
)


# =========================================================
# CUSTOM CSS
# =========================================================

st.markdown(
    """
    <style>

    .main-title {
        text-align: center;
        font-size: 45px;
        font-weight: bold;
        margin-bottom: 5px;
    }

    .subtitle {
        text-align: center;
        font-size: 18px;
        margin-bottom: 35px;
    }

    .feature-card {
        padding: 20px;
        border-radius: 15px;
        text-align: center;
        border: 1px solid #eeeeee;
        background-color: #fff8fb;
        height: 140px;
    }

    .feature-icon {
        font-size: 35px;
    }

    .feature-title {
        font-size: 18px;
        font-weight: bold;
    }

    </style>
    """,
    unsafe_allow_html=True
)


# =========================================================
# TITLE
# =========================================================

st.markdown(
    '<div class="main-title">💍 AI Wedding Planner</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">Plan your perfect wedding with AI, MCP and LangGraph</div>',
    unsafe_allow_html=True
)


# =========================================================
# FEATURES
# =========================================================

col1, col2, col3, col4, col5 = st.columns(5)


with col1:

    st.markdown(
        """
        <div class="feature-card">
            <div class="feature-icon">📋</div>
            <div class="feature-title">Requirements</div>
            <p>Understand your needs</p>
        </div>
        """,
        unsafe_allow_html=True
    )


with col2:

    st.markdown(
        """
        <div class="feature-card">
            <div class="feature-icon">🏛️</div>
            <div class="feature-title">Venues</div>
            <p>Find wedding venues</p>
        </div>
        """,
        unsafe_allow_html=True
    )


with col3:

    st.markdown(
        """
        <div class="feature-card">
            <div class="feature-icon">📸</div>
            <div class="feature-title">Vendors</div>
            <p>Find wedding vendors</p>
        </div>
        """,
        unsafe_allow_html=True
    )


with col4:

    st.markdown(
        """
        <div class="feature-card">
            <div class="feature-icon">💰</div>
            <div class="feature-title">Budget</div>
            <p>Plan your budget</p>
        </div>
        """,
        unsafe_allow_html=True
    )


with col5:

    st.markdown(
        """
        <div class="feature-card">
            <div class="feature-icon">📅</div>
            <div class="feature-title">Timeline</div>
            <p>Organize preparation</p>
        </div>
        """,
        unsafe_allow_html=True
    )


st.divider()


# =========================================================
# USER INPUT
# =========================================================

st.subheader("💐 Tell us about your wedding")


query = st.text_area(
    "Wedding Requirements",
    placeholder="""
Example:

I am planning a traditional wedding in Hyderabad
on December 20, 2026 for 300 guests.

My budget is 15 lakhs.

I prefer vegetarian food,
an indoor venue and traditional decorations.
""",
    height=180
)


# =========================================================
# API CONFIGURATION
# =========================================================

API_URL = "http://127.0.0.1:8001/plan"


# =========================================================
# GENERATE PLAN
# =========================================================

if st.button(
    "✨ Generate Wedding Plan",
    use_container_width=True
):

    if not query.strip():

        st.warning(
            "Please enter your wedding requirements."
        )

    else:

        with st.spinner(
            "🤖 Creating your personalized wedding plan..."
        ):

            try:

                response = requests.post(
                    API_URL,
                    json={
                        "query": query
                    },
                    timeout=300
                )


                if response.status_code == 200:

                    data = response.json()

                    plan = data["plan"]


                    st.success(
                        "🎉 Your wedding plan is ready!"
                    )


                    # =================================================
                    # DISPLAY PLAN
                    # =================================================

                    st.markdown(
                        "## 💍 Your Wedding Plan"
                    )

                    st.markdown(
                        plan
                    )


                else:

                    try:

                        error_message = response.json().get(
                            "detail",
                            "Unknown API error"
                        )

                    except Exception:

                        error_message = response.text


                    st.error(
                        f"❌ API Error: {error_message}"
                    )


            except requests.exceptions.ConnectionError:

                st.error(
                    "❌ Could not connect to FastAPI. "
                    "Make sure client.py is running."
                )


            except requests.exceptions.Timeout:

                st.error(
                    "⏳ Request timed out. "
                    "The AI agent is taking too long."
                )


            except Exception as e:

                st.error(
                    f"❌ Something went wrong: {str(e)}"
                )


# =========================================================
# FOOTER
# =========================================================

st.divider()

st.caption(
    "AI Wedding Planner • FastAPI + LangGraph + MCP + Streamlit"
)