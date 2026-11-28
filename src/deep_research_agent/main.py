from agents import Agent, trace, Runner, function_tool, OpenAIChatCompletionsModel
from openai import AsyncOpenAI
import json
from tavily import TavilyClient
from .config import settings
from pydantic import BaseModel, Field
import asyncio
from .messenger import send_email
from pathlib import Path
from uuid import uuid4
import chromadb
from sentence_transformers import SentenceTransformer

CHROMA_PATH = Path(__file__).resolve().parent.parent / "chroma_db"
chroma_client = chromadb.PersistentClient(path=str(CHROMA_PATH))
document_collection = chroma_client.get_or_create_collection(name="uploaded_research_sources")
embedding_model = SentenceTransformer("all-MiniLM-L6-v2")

def chunk_text(text : str, chunk_size : int = 1000, overlap : int = 150) -> list[str]:
    """Split text into overlapping chunks."""
    text = text.strip()
    if not text:
        return []
    if overlap >= chunk_size:
        raise ValueError("Overlap must be smaller than chunk size.")
    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        if end >= len(text):
            break
        start = end - overlap
    return chunks


def index_documents(source_name: str, text: str) -> dict:
    """Chunk a document, embed its chunks, and store them in Chroma."""
    chunks = chunk_text(text)
    if not chunks:
         raise ValueError(f"No text could be extracted from {source_name}")
    source_id = f"D-{uuid4().hex[:8]}"
    embeddings = embedding_model.encode(chunks, normalize_embeddings=True).tolist()
    chunk_ids = [f"{source_id}-C{index}" for index in range(len(chunks))]
    metadatas = [
        {
            "source_id": source_id,
            "source_name": source_name,
            "chunk_index": index,
        }
        for index in range(len(chunks))]
    document_collection.add(ids=chunk_ids, documents=chunks, embeddings=embeddings, metadatas=metadatas)
    return {
        "source_id": source_id,
        "source_name": source_name,
        "chunk_count": len(chunks),
    }

def retrieve_document(research_question : str, research_questions: list[str], top_k : int = 2) -> list[dict]:
    """Retrieve relevant uploaded-document chunks for the research."""
    if document_collection.count() == 0:
        return []
    queries = [research_question, *research_questions]
    query_embeddings = embedding_model.encode(queries, normalize_embeddings=True).tolist()
    evidence = []
    seen_chunk_ids = set()
    for query_embedding in query_embeddings:
        results = document_collection.query(query_embeddings=[query_embedding], n_results=top_k, include=["documents", "metadatas"])
        ids = results["ids"][0]
        documents = results["documents"][0]
        metadatas = results["metadatas"][0]
        for chunk_id, document, metadata in zip(ids, documents, metadatas):
            if chunk_id in seen_chunk_ids:
                continue
            seen_chunk_ids.add(chunk_id)
            evidence.append({
                "source_id": metadata["source_id"],
                "source_name": metadata["source_name"],
                "chunk_id": chunk_id,
                "excerpt": document,
            })
    return evidence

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

You will receive:
- A research question
- A research plan
- web_evidence from Tavily
- document_evidence from user-uploaded PDF or TXT files

Your responsibilities:
1. Write a clear, well-organized report that answers the research question.
2. Use the research plan to organize the report.
3. Base factual claims only on the provided evidence.
4. Do not invent facts, statistics, sources, or URLs.
5. If evidence is insufficient, acknowledge the limitation.
6. Use web evidence and uploaded-document evidence where relevant.
7. Preserve the source IDs exactly as provided.
8. In each section, include source IDs for the evidence supporting its claims.
9. Clearly distinguish uploaded-document sources from web sources.
10. Do not describe uploaded documents as web sources, or web sources as uploaded documents.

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

        document_evidence = retrieve_document(research_question=research_question, research_questions=plan.research_questions)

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
            "document_evidence": document_evidence
        }

        writer_result = await Runner.run(
            writer_agent,
            json.dumps(writer_input),
        )
        report = writer_result.final_output

    return plan, evidence, document_evidence, report


async def send_report_email(report: ResearchReport):
    email_input = {
        "research_report": report.model_dump(),
    }

    return await Runner.run(email_agent, json.dumps(email_input))