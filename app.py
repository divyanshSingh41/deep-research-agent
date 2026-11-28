import asyncio
import streamlit as st
import pymupdf as fitz
from deep_research_agent.main import run_research, send_report_email, index_documents

def extract_text(uploaded_file) -> str:
    """Extract text from an uploaded PDF or TXT file."""
    file_bytes = uploaded_file.getvalue()
    filename = uploaded_file.name.lower()

    if filename.endswith(".pdf"):
        pages = []
        with fitz.open(stream=file_bytes, filetype="pdf") as pdf:
            for page_number, page in enumerate(pdf, start=1):
                page_text = page.get_text("text").strip()
                if page_text:
                    pages.append(f"[Page: {page_number}]\n{page_text}")
        return "\n\n".join(pages)
    
    if filename.endswith(".txt"):
        return file_bytes.decode("utf-8", errors="replace").strip()
    raise ValueError("Unsupported file type. Upload a PDF or TXT file.")

st.set_page_config(
    page_title="Deep Research Agent",
    page_icon="🔎",
    layout="wide",
)

st.title("🔎 Deep Research Agent")
st.write("Research a topic, review the report, and optionally email it.")

question = st.text_area(
    "Research question",
    placeholder="What are the latest advancements in quantum computing?",
    height=100,
)

st.subheader("Add source documents")

uploaded_files = st.file_uploader(
    "Upload PDF or TXT files",
    type=["pdf", "txt"],
    accept_multiple_files=True,
    help="Add documents to use as research sources.",
)

if "indexed_sources" not in st.session_state:
    st.session_state["indexed_sources"] = []

if "indexed_file_keys" not in st.session_state:
    st.session_state["indexed_file_keys"] = set()


if uploaded_files:
    if st.button("Index uploaded sources"):
        indexed_count = 0

        for uploaded_file in uploaded_files:
            file_key = (
                uploaded_file.name,
                uploaded_file.size,
            )

            if file_key in st.session_state["indexed_file_keys"]:
                continue

            try:
                extracted_text = extract_text(uploaded_file)

                if not extracted_text:
                    st.warning(
                        f"No selectable text found in {uploaded_file.name}. "
                        "Scanned PDFs may require OCR."
                    )
                    continue

                source_info = index_documents(
                    source_name=uploaded_file.name,
                    text=extracted_text,
                )

                st.session_state["indexed_sources"].append(source_info)
                st.session_state["indexed_file_keys"].add(file_key)
                indexed_count += 1

            except Exception as exc:
                st.error(f"Could not index {uploaded_file.name}: {exc}")

        if indexed_count:
            st.success(f"Indexed {indexed_count} source(s).")
        else:
            st.info("No new sources were indexed.")


if st.session_state["indexed_sources"]:
    st.subheader("Available sources")

    for source in st.session_state["indexed_sources"]:
        st.write(
            f"**{source['source_name']}** — "
            f"{source['chunk_count']} chunks "
            f"({source['source_id']})"
        )

if st.button("Start research", type="primary"):
    if not question.strip():
        st.warning("Enter a research question first.")
    else:
        with st.spinner("Planning, searching, and writing your report..."):
            try:
                plan, web_evidence, document_evidence, report = asyncio.run(run_research(question.strip()))
                st.session_state["plan"] = plan
                st.session_state["web_evidence"] = web_evidence
                st.session_state["document_evidence"] = document_evidence
                st.session_state["report"] = report
                st.session_state["research_question"] = question.strip()

            except Exception as exc:
                st.error(f"Research failed: {exc}")


report = st.session_state.get("report")

if report:
    st.divider()
    st.header(report.title)

    st.subheader("Executive summary")
    st.write(report.executive_summary)

    for section in report.sections:
        with st.expander(section.heading, expanded=True):
            st.write(section.content)

            if section.source_ids:
                st.caption("Sources: " + ", ".join(section.source_ids))

    st.subheader("Conclusion")
    st.write(report.conclusion)

    with st.expander("View research plan"):
        st.json(st.session_state["plan"].model_dump())

    with st.expander("View web evidence"):
        st.json(st.session_state["web_evidence"].model_dump())

    with st.expander("View uploaded-document evidence"):
        st.json(st.session_state["document_evidence"])

    st.divider()
    st.subheader("Email this report")

    if st.button("Send HTML email to my configured address"):
        with st.spinner("Preparing and sending email..."):
            try:
                email_result = asyncio.run(send_report_email(report))
                st.success(email_result.final_output)
            except Exception as exc:
                st.error(f"Email failed: {exc}")