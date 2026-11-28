# Deep Research Agent
A Streamlit app that turns a research question into a structured report. It plans research questions, searches the web with Tavily, and can incorporate relevant passages from uploaded PDF and TXT documents. Reports include source IDs for their supporting evidence and can optionally be emailed as HTML.

### Add a question and index source documents

![Research question and document upload screen](screenshots/Deep%20Research%20Agent%20SS1.png)

### Review the generated report

![Generated research report with evidence references](screenshots/Deep%20Research%20Agent%20SS2.png)

### Inspect evidence and email the report

![Report conclusion, evidence panels, and email action](screenshots/Deep%20Research%20Agent%20SS3.png)

## Features

- Creates a research plan with focused questions and web search queries.
- Searches the web using Tavily.
- Accepts multiple PDF and TXT source documents.
- Extracts document text, splits it into overlapping chunks, and stores embeddings in ChromaDB.
- Retrieves relevant document passages for a research question.
- Generates a report with an executive summary, sections, and a conclusion.
- Shows the research plan, web evidence, and uploaded-document evidence in the UI.
- Can send the report to the configured email address as HTML with a plain-text alternative.

## How it works

1. Enter a research question in the Streamlit interface.
2. Optionally upload PDF or TXT documents and select **Index uploaded sources**.
3. Select **Start research**.
4. The research planner generates focused questions and search queries.
5. The app retrieves relevant passages from indexed documents and gathers web evidence through Tavily.
6. The report writer creates a structured report using the collected evidence.
7. Review the report and evidence in the app. If email settings are configured, you can send the report to your configured address.

Web searches are limited in the current implementation to at most two queries per research run, with up to two results per query.

## Requirements

- Python 3.12 or later
- [uv](https://docs.astral.sh/uv/)
- A Gemini API key
- A Tavily API key
- SMTP credentials if you want to use the email feature

The app uses Gemini through the OpenAI-compatible API endpoint configured in the source code. Groq, OpenRouter, and Ollama settings exist in the project configuration, but the current research workflow uses Gemini.

## Setup

### 1. Clone the Repository
Clone the repository and open its directory:

```bash
git clone https://github.com/divyanshSingh41/deep-research-agent.git
cd deep_research_agent
```

### 2. Environment Configuration
Create a local environment file named `.env` in the project root:

```env
GEMINI_API_KEY=your_gemini_api_key
TAVILY_API_KEY=your_tavily_api_key

# Optional: required only for sending email
EMAIL_SMTP_SERVER=smtp.example.com
EMAIL_SMTP_PORT=587
EMAIL_ADDRESS=you@example.com
EMAIL_PASSWORD=your_smtp_password
```

### 3. Install Dependencies
Install the project dependencies using `uv`:

```bash
uv sync
```

### 4. Run the Application
Start the Streamlit app:

```bash
uv run streamlit run app.py
```

Streamlit will print a local URL in the terminal. Open that URL in your browser.

---

## Configuration

Settings are loaded from environment variables or a root-level `.env` file.

| Variable | Required | Description |
| :--- | :--- | :--- |
| `GEMINI_API_KEY` | Yes | API key used by the research agents. |
| `TAVILY_API_KEY` | Yes | API key used for web searches. |
| `EMAIL_SMTP_SERVER` | For email | SMTP server hostname. |
| `EMAIL_SMTP_PORT` | For email | SMTP port; defaults to `587`. |
| `EMAIL_ADDRESS` | For email | Configured sender and report recipient address. |
| `EMAIL_PASSWORD` | For email | SMTP account password or app password. |
| `GROQ_API_KEY` | No | Optional setting currently unused by the research workflow. |
| `OPENROUTER_API_KEY` | No | Optional setting currently unused by the research workflow. |
| `OLLAMA_BASE_URL` | No | Optional setting; defaults to `http://localhost:11434/v1`. |

> **Security Note:** Keep `.env` and API credentials private. Do not commit secrets to version control.

---

## Source Documents and Storage

### Supported File Formats
* **PDF & TXT:** The uploader accepts `.pdf` and `.txt` files.
* **Text Extraction:** PDFs are processed by extracting selectable text; scanned PDFs without a text layer may not produce usable content.

### Embedding & Vector Database
* Uploaded document text is split into overlapping chunks and embedded using the `all-MiniLM-L6-v2` sentence-transformers model.
* Chunks and metadata are stored in a persistent **ChromaDB** collection under `src/chroma_db`.

---

## Project Structure

```text
.
├── app.py                         # Streamlit interface
├── pyproject.toml                 # Project metadata and dependencies
├── uv.lock                        # Locked dependency versions
├── screenshots/                   # App screenshots used above
└── src/
    └── deep_research_agent/
        ├── config.py              # Environment-based settings
        ├── main.py                # Research workflow, agents, and document retrieval
        ├── messenger.py           # SMTP email delivery
        └── check_config.py        # Displays which settings are configured
```
