# Blood-Work-Analyzer-AI
AI-powered Blood Work Analyzer using Streamlit, LangChain, Gemini, OpenAI, and Anthropic to generate health summaries and personalized diet recommendations from blood reports.

# 🩸 Blood Work Analyzer

An AI-powered Blood Work Analyzer that extracts laboratory test values from blood reports, identifies abnormal results, generates an easy-to-understand health summary, and provides personalized diet recommendations.

Built using Streamlit, LangChain, and multiple Large Language Models (LLMs) including Google Gemini, OpenAI, and Anthropic.

---

## 🚀 Features

### 📊 Blood Test Value Extraction
- Extracts all blood test parameters from uploaded reports.
- Identifies whether values are:
  - HIGH
  - LOW
  - NORMAL
- Displays corresponding reference ranges.

### 🏥 AI Health Summary
- Converts complex blood test results into simple language.
- Highlights abnormal values.
- Explains potential health implications.

### 🥗 Personalized Diet Recommendations
- Generates nutrition guidance based on blood report findings.
- Supports multiple cuisine styles:
  - Indian
  - Mediterranean
  - East Asian
  - Western
  - Middle Eastern

### 🤖 Multi-LLM Support
Choose between:
- Google Gemini
- OpenAI GPT Models
- Anthropic Claude Models

### ⚡ Streaming Responses
- Real-time AI response generation.
- Live token-by-token display.

### 🔄 Session Persistence
- Results remain available during reruns.
- Users can clear and reset results anytime.

### 🛡️ Error Handling
- Handles missing API keys gracefully.
- Provides user-friendly error messages.

---

## 🏗️ Tech Stack

| Technology | Purpose |
|------------|----------|
| Streamlit | Frontend UI |
| LangChain | LLM Orchestration |
| Google Gemini | AI Analysis |
| OpenAI GPT | AI Analysis |
| Anthropic Claude | AI Analysis |
| Python | Backend Logic |
| dotenv | Environment Variables |

---

## 📂 Project Structure

```bash
Blood-Work-Analyzer/
│
├── app.py
├── main.py
├── .env
├── pyproject.toml
├── uv.lock
├── README.md
│
└── assets/

