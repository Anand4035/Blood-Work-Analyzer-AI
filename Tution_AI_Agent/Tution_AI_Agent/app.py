"""
Blood Work Analyzer — Refactored
---------------------------------
Key improvements over the original:
  • Multi-provider LLM support (Google Gemini, OpenAI, Anthropic)
  • Streaming responses with live token-by-token display
  • Robust section parsing with regex + fallback
  • Session state — results survive reruns
  • Configurable cuisine/diet style
  • Graceful error handling with user-friendly messages
  • No raw HTML injection of LLM output (uses st.markdown natively)
  • .env loading with clear missing-key guidance
"""

import os
import re
import streamlit as st
from dotenv import load_dotenv

load_dotenv()

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Blood Work Analyzer",
    page_icon="🩸",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Session state defaults ────────────────────────────────────────────────────
for key, default in {
    "health_summary": "",
    "diet_plan": "",
    "extracted_values": "",
    "last_report": "",
}.items():
    if key not in st.session_state:
        st.session_state[key] = default


# ── LLM factory — swap providers without touching business logic ──────────────
def build_llm(provider: str, model: str, temperature: float):
    """Return a LangChain chat model for the chosen provider."""
    if provider == "Google Gemini":
        from langchain_google_genai import ChatGoogleGenerativeAI
        api_key = os.getenv("GOOGLE_API_KEY")
        if not api_key:
            st.error("GOOGLE_API_KEY not found. Add it to your .env file.")
            st.stop()
        return ChatGoogleGenerativeAI(model=model, temperature=temperature, google_api_key=api_key)

    elif provider == "OpenAI":
        from langchain_openai import ChatOpenAI
        api_key = os.getenv("OPENAI_API_KEY")
        if not api_key:
            st.error("OPENAI_API_KEY not found. Add it to your .env file.")
            st.stop()
        return ChatOpenAI(model=model, temperature=temperature, openai_api_key=api_key)

    elif provider == "Anthropic":
        from langchain_anthropic import ChatAnthropic
        api_key = os.getenv("ANTHROPIC_API_KEY")
        if not api_key:
            st.error("ANTHROPIC_API_KEY not found. Add it to your .env file.")
            st.stop()
        return ChatAnthropic(model=model, temperature=temperature, anthropic_api_key=api_key)

    raise ValueError(f"Unknown provider: {provider}")


# ── Prompt builders ───────────────────────────────────────────────────────────
def extraction_prompt(blood_report: str) -> str:
    return f"""You are a medical data extraction assistant.

From the blood report below, extract ALL test values and classify each one as HIGH, LOW, or NORMAL
based on the reference ranges provided in the report.

Format each line exactly as:
- Test Name: <value> | Status: HIGH/LOW/NORMAL | Reference: <range>

If no reference range is given, use standard clinical ranges and note that.

Blood Report:
{blood_report}
"""


def summary_and_diet_prompt(extracted_values: str, cuisine: str) -> str:
    return f"""You are a clinical nutritionist.

Based on the blood work analysis below, write two clearly separated sections.

===SECTION_HEALTH_SUMMARY===
Write 4–5 sentences explaining the patient's overall condition in plain, non-technical language.
Mention which values are notably abnormal and what they might indicate.

===SECTION_DIET_PLAN===
List practical dietary recommendations using foods common in {cuisine} cuisine.
Structure it as:
  ✅ EAT MORE: (5–7 bullet points)
  ❌ LIMIT OR AVOID: (5–7 bullet points)
  💧 LIFESTYLE TIP: (1–2 sentences)

Blood Work Analysis:
{extracted_values}
"""


# ── Response parser — regex-based, resilient to minor LLM formatting drift ───
def parse_sections(text: str) -> tuple[str, str]:
    """
    Splits LLM output on the sentinel headers.
    Falls back gracefully: if only one section is found, puts everything in health_summary.
    """
    health_pattern = re.search(
        r"===SECTION_HEALTH_SUMMARY===(.*?)(?:===SECTION_DIET_PLAN===|$)",
        text, re.DOTALL | re.IGNORECASE
    )
    diet_pattern = re.search(
        r"===SECTION_DIET_PLAN===(.*?)$",
        text, re.DOTALL | re.IGNORECASE
    )

    health = health_pattern.group(1).strip() if health_pattern else ""
    diet = diet_pattern.group(1).strip() if diet_pattern else ""

    # Fallback: if parsing failed entirely, dump everything into health summary
    if not health and not diet:
        health = text.strip()

    return health, diet


# ── Sidebar — configuration ───────────────────────────────────────────────────
with st.sidebar:
    st.header("⚙️ Settings")

    provider = st.selectbox(
        "LLM Provider",
        ["Google Gemini", "OpenAI", "Anthropic"],
        help="Choose which AI provider to use."
    )

    model_map = {
        "Google Gemini": ["gemma-4-31b-it", "gemini-2.5-flash", "gemini-1.5-flash"],
        "OpenAI": ["gpt-4o", "gpt-4o-mini", "gpt-3.5-turbo"],
        "Anthropic": ["claude-opus-4-5", "claude-sonnet-4-5", "claude-haiku-4-5"],
    }
    model = st.selectbox("Model", model_map[provider])

    temperature = st.slider(
        "Temperature",
        min_value=0.0, max_value=1.0, value=0.2, step=0.05,
        help="Lower = more consistent/clinical. Higher = more creative."
    )

    cuisine = st.selectbox(
        "Diet Plan Style",
        ["Indian", "Mediterranean", "East Asian", "Western", "Middle Eastern"],
        help="Tailors the food recommendations to your regional preferences."
    )

    stream_output = st.toggle("Stream responses", value=True)

    st.divider()
    st.caption("Results are stored in your session and survive reruns until you click Analyze again.")

    if st.button("🗑️ Clear Results", use_container_width=True):
        for key in ["health_summary", "diet_plan", "extracted_values", "last_report"]:
            st.session_state[key] = ""
        st.rerun()


# ── Main UI ───────────────────────────────────────────────────────────────────
st.title("🩸 Blood Work Analyzer")
st.caption("Paste your lab report, get a plain-language health summary and personalized diet plan.")

left_col, right_col = st.columns([1, 1], gap="large")

with left_col:
    st.subheader("📋 Blood Work Report")
    blood_report = st.text_area(
        label="Paste your report below",
        height=420,
        placeholder="Paste your blood work report here...\n\nExample:\nHemoglobin: 10.2 g/dL  (Normal: 13.5–17.5)\nBlood Sugar (Fasting): 126 mg/dL  (Normal: 70–100)\n...",
        label_visibility="collapsed",
        value=st.session_state.get("last_report", ""),
    )
    analyze_clicked = st.button("🔬 Analyze", type="primary", use_container_width=True)

with right_col:
    tab1, tab2, tab3 = st.tabs(["🏥 Health Summary", "🥗 Diet Plan", "🔍 Extracted Values"])

    with tab1:
        if st.session_state["health_summary"]:
            st.markdown(st.session_state["health_summary"])
        else:
            st.info("Your health summary will appear here after analysis.")

    with tab2:
        if st.session_state["diet_plan"]:
            st.markdown(st.session_state["diet_plan"])
        else:
            st.info("Your personalized diet plan will appear here after analysis.")

    with tab3:
        if st.session_state["extracted_values"]:
            st.markdown(st.session_state["extracted_values"])
        else:
            st.info("Extracted test values will appear here after analysis.")


# ── Analysis logic ────────────────────────────────────────────────────────────
if analyze_clicked:
    if not blood_report.strip():
        st.warning("⚠️ Please paste a blood work report before analyzing.")
        st.stop()

    # Persist the report so it survives reruns
    st.session_state["last_report"] = blood_report

    try:
        llm = build_llm(provider, model, temperature)
    except ImportError as e:
        st.error(f"Missing dependency: {e}. Install the required LangChain package for {provider}.")
        st.stop()

    # ── Stage 1: Extract values ───────────────────────────────────────────────
    with right_col:
        with st.status("Extracting test values…", expanded=True) as status:
            try:
                if stream_output:
                    extraction_chunks = []
                    extraction_placeholder = st.empty()
                    for chunk in llm.stream(extraction_prompt(blood_report)):
                        extraction_chunks.append(chunk.content)
                        extraction_placeholder.markdown("".join(extraction_chunks))
                    extracted_values = "".join(extraction_chunks)
                else:
                    resp = llm.invoke(extraction_prompt(blood_report))
                    extracted_values = resp.content
                    st.markdown(extracted_values)

                st.session_state["extracted_values"] = extracted_values
                status.update(label="✅ Values extracted", state="complete")
            except Exception as e:
                status.update(label="❌ Extraction failed", state="error")
                st.error(f"Error during extraction: {e}")
                st.stop()

    # ── Stage 2: Health summary + diet plan ───────────────────────────────────
    with right_col:
        with st.status("Generating health summary and diet plan…", expanded=True) as status:
            try:
                if stream_output:
                    full_chunks = []
                    summary_placeholder = st.empty()
                    for chunk in llm.stream(summary_and_diet_prompt(extracted_values, cuisine)):
                        full_chunks.append(chunk.content)
                        summary_placeholder.markdown("".join(full_chunks))
                    full_response = "".join(full_chunks)
                else:
                    resp = llm.invoke(summary_and_diet_prompt(extracted_values, cuisine))
                    full_response = resp.content

                health_summary, diet_plan = parse_sections(full_response)
                st.session_state["health_summary"] = health_summary
                st.session_state["diet_plan"] = diet_plan

                status.update(label="✅ Analysis complete", state="complete")
            except Exception as e:
                status.update(label="❌ Analysis failed", state="error")
                st.error(f"Error during analysis: {e}")
                st.stop()

    st.rerun()  # Refresh tabs to show populated session state content