import asyncio
import streamlit as st

from deep_research_agent.main import run_research, send_report_email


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

if st.button("Start research", type="primary"):
    if not question.strip():
        st.warning("Enter a research question first.")
    else:
        with st.spinner("Planning, searching, and writing your report..."):
            try:
                plan, evidence, report = asyncio.run(
                    run_research(question.strip())
                )

                st.session_state["plan"] = plan
                st.session_state["evidence"] = evidence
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

    with st.expander("View extracted evidence"):
        st.json(st.session_state["evidence"].model_dump())

    st.divider()
    st.subheader("Email this report")

    if st.button("Send HTML email to my configured address"):
        with st.spinner("Preparing and sending email..."):
            try:
                email_result = asyncio.run(send_report_email(report))
                st.success(email_result.final_output)
            except Exception as exc:
                st.error(f"Email failed: {exc}")