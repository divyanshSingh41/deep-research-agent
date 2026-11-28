from agents import Agent, trace, Runner, function_tool, OpenAIChatCompletionsModel
from openai import AsyncOpenAI
import json
from tavily import TavilyClient
from .config import settings
from pydantic import BaseModel, Field
import asyncio
from .messenger import send_email

GEMINI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/openai/"
gemini_api_key = settings.gemini_api_key
gemini_client = AsyncOpenAI(api_key=gemini_api_key, base_url=GEMINI_BASE_URL)
gemini_model = OpenAIChatCompletionsModel(model="gemini-3.5-flash-lite", openai_client=gemini_client)

tavily_client = TavilyClient(api_key=settings.tavily_api_key)

class ResearchPlan(BaseModel):
    topic: str = Field(..., description="The research topic or question.")
    objectives: str = Field(..., description="The objectives of the research.")
    research_questions: list[str] = Field(description="Questions that need to be investigated")
    search_queries: list[str] = Field(description="Queries to search on the web")

class SearchEvidence(BaseModel):
    source_id: str
    title: str
    url: str
    excerpt: str

class SearchResults(BaseModel):
    evidence: list[SearchEvidence]

class ReportSection(BaseModel):
    heading: str
    content: str
    source_ids: list[str] = Field(description="IDs of evidence sources supporting this section.")

class ResearchReport(BaseModel):
    title: str
    executive_summary: str
    sections: list[ReportSection]
    conclusion: str


instructions = """You are a research planning assistant.

    Given a research question:
    1. Identify the main topic.
    2. Break it into focused research questions.
    3. Generate useful web search queries.

    Return a structured research plan. """

planner_agent = Agent(name = "Research Planner", model=gemini_model, instructions=instructions, output_type=ResearchPlan)

@function_tool
def web_search(queries: list[str]) -> list[dict]:
    """Search the web using a bounded number of queries."""
    all_results = []

    # Limit the number of queries to control API usage.
    for query in queries[:2]:
        response = tavily_client.search(
            query=query,
            max_results=2,
            search_depth="basic",
        )
        for result in response.get("results", []):
            all_results.append({
                "query": query,
                "title": result.get("title", ""),
                "url": result.get("url", ""),
                "content": result.get("content", "")[:1500],
                "source_id": f"S{len(all_results) + 1}"
            })

    return all_results

@function_tool
def send_research_email(subject: str, body: str, html_body: str) -> str:
    """Send a research report as an HTML email with a plain-text fallback."""
    send_email(subject=subject, body=body, html_body=html_body)
    return "Research report emailed successfully."

search_agent_instructions = """
You are a research evidence extraction assistant.

You will receive a research question, research plan, and search queries.

1. Call the web_search tool exactly once, passing the provided search queries.
2. Review the returned web results.
3. Remove duplicate and irrelevant sources.
4. Preserve source IDs, titles, and original URLs.
5. Extract concise factual excerpts from the returned content.
6. Never invent sources, URLs, or evidence.

Return structured evidence records matching the SearchResults schema.
"""

search_agent = Agent(name="Search Agent", model=gemini_model, instructions=search_agent_instructions, output_type=SearchResults, tools=[web_search])

writer_instructions = """
You are a careful research report writer.

You will receive a research question, a research plan, and extracted web evidence.

Your responsibilities:
1. Write a clear, well-organized report that answers the research question.
2. Use the research plan to organize the report.
3. Base factual claims only on the provided evidence.
4. Do not invent facts, statistics, sources, or URLs.
5. If the evidence is insufficient for a claim, acknowledge the limitation.
6. Add source_ids to each section using only IDs present in the evidence.
7. Keep the executive summary concise and the sections informative.

Return a structured research report.
"""

writer_agent = Agent(name="Report Writer", model=gemini_model, instructions=writer_instructions, output_type=ResearchReport)

email_agent_instructions="""
    You are an email assistant.

    You will receive a completed research report.
    Create a professional HTML email containing the report title,
    executive summary, section headings, section content, and conclusion.

    Include a readable HTML structure using elements such as
    <h1>, <h2>, <p>, and <ul> where appropriate.
    Keep the plain-text body readable as well.

    Call send_research_email with the subject, plain-text body,
    and HTML body. Do not claim the email was sent unless the tool
    reports success.
    """

email_agent = Agent(name="Email Agent", model=gemini_model, instructions=email_agent_instructions, output_type=str, tools=[send_research_email])

async def run_research(research_question: str):
    with trace("Research Process"):
        planner_result = await Runner.run(
            planner_agent,
            research_question,
        )
        plan = planner_result.final_output

        search_input = {
            "research_question": research_question,
            "research_plan": plan.model_dump(),
            "search_queries": plan.search_queries,
        }

        search_result = await Runner.run(
            search_agent,
            json.dumps(search_input),
        )
        evidence = search_result.final_output

        writer_input = {
            "research_question": research_question,
            "research_plan": plan.model_dump(),
            "evidence": evidence.model_dump(),
        }

        writer_result = await Runner.run(
            writer_agent,
            json.dumps(writer_input),
        )
        report = writer_result.final_output

    return plan, evidence, report


async def send_report_email(report: ResearchReport):
    email_input = {
        "research_report": report.model_dump(),
    }

    return await Runner.run(email_agent, json.dumps(email_input))