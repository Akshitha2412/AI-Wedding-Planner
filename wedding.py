import os

from contextlib import asynccontextmanager
from typing import TypedDict, Annotated, List

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse, FileResponse
from pydantic import BaseModel
from dotenv import load_dotenv

from langchain_openai import ChatOpenAI
from langchain_mcp_adapters.client import MultiServerMCPClient

from langgraph.graph import StateGraph, START
from langgraph.prebuilt import ToolNode, tools_condition
from langgraph.graph.message import add_messages


load_dotenv()

OPENAI_API_KEY=os.environ['OPENAI_API_KEY']




# =========================================================
# MCP SERVER
# =========================================================

SERVER = {

    "wedding_planner": {

        "url": "http://127.0.0.1:8000/mcp",

        "transport": "http",

    }
}


# =========================================================
# SYSTEM PROMPT
# =========================================================

SYSTEM_PROMPT = """

You are an AI Wedding Planning Agent.

You have access to the following MCP tools:

1. wedding_requirements(query)
   -> Extract wedding requirements.

2. venue_search(location, guest_count, budget)
   -> Search for suitable wedding venues.

3. vendor_search(location, vendor_type)
   -> Search for wedding vendors.

4. budget_planner(total_budget, guest_count, wedding_style)
   -> Create a wedding budget.

5. wedding_timeline(wedding_date, wedding_style)
   -> Create a wedding preparation timeline.

6. final_wedding_plan(
       query,
       requirements,
       venues,
       vendors,
       budget_plan,
       timeline
   )
   -> Generate the final wedding plan.


FOLLOW THIS ORDER:

STEP 1:
Call wedding_requirements using the exact user query.

STEP 2:
Use the requirements returned by step 1.

Call venue_search using:

location
guest_count
budget

STEP 3:
Call vendor_search using the location.

Search for these vendor types:

- Photographer
- Decorator
- Makeup Artist
- Caterer
- Music / DJ

STEP 4:
Call budget_planner using:

total budget
guest count
wedding style

STEP 5:
Call wedding_timeline using:

wedding date
wedding style

STEP 6:
Call final_wedding_plan.

Pass the exact results returned by the previous tools.

Do not skip steps.

Do not invent tool inputs.

Do not invent vendor information.

Once final_wedding_plan returns,
present its result as the final answer.

"""


# =========================================================
# LANGGRAPH STATE
# =========================================================

class AgentState(TypedDict):

    messages: Annotated[
        List,
        add_messages
    ]


# =========================================================
# APPLICATION STATE
# =========================================================

app_state = {}


# =========================================================
# FASTAPI LIFESPAN
# =========================================================

@asynccontextmanager
async def lifespan(app: FastAPI):

    # Create MCP client
    client = MultiServerMCPClient(SERVER)

    # Get tools from MCP server
    tools = await client.get_tools()

    print("MCP tools loaded:")
    for tool in tools:
        print("-", tool.name)


    # Create LLM
    llm = ChatOpenAI(
        model="gpt-4o-mini",
        temperature=0
    )

    # Bind MCP tools to LLM
    llm_tools = llm.bind_tools(tools)


    # -----------------------------------------------------
    # AGENT NODE
    # -----------------------------------------------------

    def call_node(state: AgentState):

        result = llm_tools.invoke(
            state["messages"]
        )

        return {
            "messages": [result]
        }


    # -----------------------------------------------------
    # LANGGRAPH
    # -----------------------------------------------------

    graph = StateGraph(AgentState)

    graph.add_node(
        "agent",
        call_node
    )

    graph.add_node(
        "tools",
        ToolNode(tools)
    )


    # START
    graph.add_edge(
        START,
        "agent"
    )


    # Agent decides whether tool is needed
    graph.add_conditional_edges(
        "agent",
        tools_condition
    )


    # Tool result goes back to agent
    graph.add_edge(
        "tools",
        "agent"
    )


    # Compile graph
    app_state["wedding_agent"] = graph.compile()


    yield


    # Shutdown
    app_state.clear()


# =========================================================
# FASTAPI APP
# =========================================================

app = FastAPI(
    title="AI Wedding Planner",
    description="AI Wedding Planner using FastAPI, LangGraph and MCP",
    lifespan=lifespan
)


# =========================================================
# REQUEST MODEL
# =========================================================

class WeddingRequest(BaseModel):

    query: str


# =========================================================
# RESPONSE MODEL
# =========================================================

class WeddingResponse(BaseModel):

    plan: str


@app.get("/")
async def root():

    return {
        "message": "AI Wedding Planner API is running"
    }

# =========================================================
# API ENDPOINT
# =========================================================

@app.post(
    "/plan",
    response_model=WeddingResponse
)
async def create_wedding_plan(
    req: WeddingRequest
):

    wedding_agent = app_state.get(
        "wedding_agent"
    )


    if wedding_agent is None:

        raise HTTPException(
            status_code=503,
            detail="Wedding agent is not initialized"
        )


    messages = [

        (
            "system",
            SYSTEM_PROMPT
        ),

        (
            "user",
            req.query
        )
    ]


    try:

        result = await wedding_agent.ainvoke(
            {
                "messages": messages
            }
        )

    except Exception as e:

        raise HTTPException(
            status_code=500,
            detail=f"Wedding agent execution failed: {e}"
        )


    return WeddingResponse(
        plan=result["messages"][-1].content
    )


# =========================================================
# FRONTEND
# =========================================================
import os
import json
from dotenv import load_dotenv

from fastmcp import FastMCP
from langchain_groq import ChatGroq
from langchain_openai import ChatOpenAI
from langchain_community.tools import DuckDuckGoSearchResults

load_dotenv()

OPENAI_API_KEY = os.environ["OPENAI_API_KEY"]

mcp = FastMCP(name="AI Wedding Planner")
llm = llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)   # deterministic, cheap, good-quality model



search = DuckDuckGoSearchResults(
    output_format="list",
    num_results=5
)


# ---------------------------------------------------------
# 1. WEDDING REQUIREMENTS
# ---------------------------------------------------------

@mcp.tool
def wedding_requirements(query: str) -> dict:
    """
    Extract wedding requirements from the user's request.
    """

    prompt = f"""
    Extract the wedding requirements from the following user request.

    Return ONLY valid JSON with these fields:

    location
    wedding_date
    guest_count
    budget
    wedding_style
    food_preference
    venue_preference

    If something is not provided, use "Not specified".

    User request:
    {query}
    """

    result = llm.invoke(prompt).content.strip()

    try:
        return json.loads(result)
    except Exception:
        return {
            "requirements": result
        }


# ---------------------------------------------------------
# 2. VENUE SEARCH
# ---------------------------------------------------------

@mcp.tool
def venue_search(location: str, guest_count: str, budget: str) -> list:
    """
    Search for wedding venues based on location, guests and budget.
    """

    query = f"""
    wedding venues in {location}
    suitable for {guest_count} guests
    budget {budget}
    """

    try:
        results = search.invoke(query)
        return results
    except Exception as e:
        return [
            {
                "error": f"Venue search failed: {str(e)}"
            }
        ]


# ---------------------------------------------------------
# 3. VENDOR SEARCH
# ---------------------------------------------------------

@mcp.tool
def vendor_search(location: str, vendor_type: str) -> list:
    """
    Search for wedding vendors in the selected location.
    """

    query = f"""
    {vendor_type} wedding vendors in {location}
    """

    try:
        results = search.invoke(query)
        return results
    except Exception as e:
        return [
            {
                "error": f"Vendor search failed: {str(e)}"
            }
        ]


# ---------------------------------------------------------
# 4. BUDGET PLANNER
# ---------------------------------------------------------

@mcp.tool
def budget_planner(
    total_budget: str,
    guest_count: str,
    wedding_style: str
) -> dict:
    """
    Create a wedding budget allocation.
    """

    prompt = f"""
    Create a realistic wedding budget allocation.

    Total Budget: {total_budget}
    Guest Count: {guest_count}
    Wedding Style: {wedding_style}

    Divide the budget into:

    Venue
    Catering
    Decoration
    Photography
    Videography
    Makeup
    Mehendi
    Music
    Invitations
    Transportation
    Accommodation
    Miscellaneous

    Return ONLY valid JSON.

    Include:
    category
    estimated_amount
    percentage

    Make sure the total approximately equals the given budget.
    """

    result = llm.invoke(prompt).content.strip()

    try:
        return json.loads(result)
    except Exception:
        return {
            "budget_plan": result
        }


# ---------------------------------------------------------
# 5. WEDDING TIMELINE
# ---------------------------------------------------------

@mcp.tool
def wedding_timeline(
    wedding_date: str,
    wedding_style: str
) -> list:
    """
    Generate a wedding planning timeline.
    """

    prompt = f"""
    Create a wedding preparation timeline.

    Wedding Date:
    {wedding_date}

    Wedding Style:
    {wedding_style}

    Include important activities such as:

    6 months before
    3 months before
    2 months before
    1 month before
    2 weeks before
    1 week before
    Wedding day

    Return a clear structured list.
    """

    result = llm.invoke(prompt).content.strip()

    return [
        {
            "timeline": result
        }
    ]


# ---------------------------------------------------------
# 6. FINAL WEDDING PLAN
# ---------------------------------------------------------

@mcp.tool
def final_wedding_plan(
    query: str,
    requirements: dict,
    venues: list,
    vendors: list,
    budget_plan: dict,
    timeline: list
) -> str:
    """
    Generate the final wedding planning report.
    """

    prompt = f"""
    You are an expert wedding planning assistant.

    User Request:
    {query}

    WEDDING REQUIREMENTS:
    {json.dumps(requirements, indent=2)}

    VENUE OPTIONS:
    {json.dumps(venues, indent=2)}

    VENDOR OPTIONS:
    {json.dumps(vendors, indent=2)}

    BUDGET PLAN:
    {json.dumps(budget_plan, indent=2)}

    TIMELINE:
    {json.dumps(timeline, indent=2)}

    Create a detailed wedding plan using exactly this structure:

    **Wedding Overview**
    Explain the wedding requirements.

    **Recommended Venue Options**
    Provide suitable venue options from the supplied results.

    **Vendor Recommendations**
    Discuss photographers, decorators, makeup artists,
    catering, music and other vendors.

    **Budget Breakdown**
    Show the budget allocation.

    **Wedding Preparation Timeline**
    Show the important preparation milestones.

    **Wedding Day Plan**
    Give a practical wedding-day schedule.

    **Recommendations**
    Give useful recommendations based only on the supplied
    information.

    IMPORTANT:
    - Do not invent vendor names, prices or URLs.
    - Use only the supplied search results.
    - Clearly mention when information is unavailable.
    """

    return llm.invoke(prompt).content.strip()


# ---------------------------------------------------------
# RUN MCP SERVER
# ---------------------------------------------------------

if __name__ == "__main__":
    mcp.run(
        transport="http",
        host="127.0.0.1",
        port=8000)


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
