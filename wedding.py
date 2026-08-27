import os
import json
import threading
import time
import asyncio

import streamlit as st
from dotenv import load_dotenv

from fastmcp import FastMCP

from langchain_openai import ChatOpenAI
from langchain_community.tools import DuckDuckGoSearchResults
from langchain_mcp_adapters.client import MultiServerMCPClient

from langgraph.graph import StateGraph, START
from langgraph.prebuilt import ToolNode, tools_condition
from langgraph.graph.message import add_messages

from typing import TypedDict, Annotated, List


# =========================================================
# ENVIRONMENT
# =========================================================

load_dotenv()

OPENAI_API_KEY = os.environ["OPENAI_API_KEY"]


# =========================================================
# STREAMLIT PAGE
# =========================================================

st.set_page_config(
    page_title="AI Wedding Planner",
    page_icon="💍",
    layout="wide"
)


# =========================================================
# MCP SERVER
# =========================================================

mcp = FastMCP(
    name="AI Wedding Planner"
)


# =========================================================
# LLM
# =========================================================

llm = ChatOpenAI(
    model="gpt-4o-mini",
    temperature=0
)


# =========================================================
# SEARCH
# =========================================================

search = DuckDuckGoSearchResults(
    output_format="list",
    num_results=5
)


# =========================================================
# MCP TOOL 1
# WEDDING REQUIREMENTS
# =========================================================

@mcp.tool
def wedding_requirements(query: str) -> dict:
    """
    Extract wedding requirements from the user's request.
    """

    prompt = f"""
    Extract the wedding requirements from the following user request.

    Return ONLY valid JSON.

    Fields:

    location
    wedding_date
    guest_count
    budget
    wedding_style
    food_preference
    venue_preference

    If something is not provided,
    use "Not specified".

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


# =========================================================
# MCP TOOL 2
# VENUE SEARCH
# =========================================================

@mcp.tool
def venue_search(
    location: str,
    guest_count: str,
    budget: str
) -> list:
    """
    Search for wedding venues.
    """

    query = f"""
    wedding venues in {location}
    suitable for {guest_count} guests
    budget {budget}
    """

    try:

        return search.invoke(query)

    except Exception as e:

        return [
            {
                "error": f"Venue search failed: {str(e)}"
            }
        ]


# =========================================================
# MCP TOOL 3
# VENDOR SEARCH
# =========================================================

@mcp.tool
def vendor_search(
    location: str,
    vendor_type: str
) -> list:
    """
    Search for wedding vendors.
    """

    query = f"""
    {vendor_type} wedding vendors in {location}
    """

    try:

        return search.invoke(query)

    except Exception as e:

        return [
            {
                "error": f"Vendor search failed: {str(e)}"
            }
        ]


# =========================================================
# MCP TOOL 4
# BUDGET PLANNER
# =========================================================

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

    Total Budget:
    {total_budget}

    Guest Count:
    {guest_count}

    Wedding Style:
    {wedding_style}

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

    Format:

    {{
        "budget": [
            {{
                "category": "Venue",
                "estimated_amount": "...",
                "percentage": "..."
            }}
        ],
        "total": "..."
    }}

    Make sure the total approximately equals
    the given budget.
    """

    result = llm.invoke(prompt).content.strip()

    try:

        return json.loads(result)

    except Exception:

        return {
            "budget_plan": result
        }


# =========================================================
# MCP TOOL 5
# WEDDING TIMELINE
# =========================================================

@mcp.tool
def wedding_timeline(
    wedding_date: str,
    wedding_style: str
) -> list:
    """
    Generate a wedding preparation timeline.
    """

    prompt = f"""
    Create a wedding preparation timeline.

    Wedding Date:
    {wedding_date}

    Wedding Style:
    {wedding_style}

    Include:

    6 months before
    3 months before
    2 months before
    1 month before
    2 weeks before
    1 week before
    Wedding day

    Return a clear structured timeline.
    """

    result = llm.invoke(prompt).content.strip()

    return [
        {
            "timeline": result
        }
    ]


# =========================================================
# MCP TOOL 6
# FINAL WEDDING PLAN
# =========================================================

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

    Create a detailed wedding plan using exactly
    this structure:

    **Wedding Overview**

    **Recommended Venue Options**

    **Vendor Recommendations**

    **Budget Breakdown**

    **Wedding Preparation Timeline**

    **Wedding Day Plan**

    **Recommendations**

    IMPORTANT:

    - Do not invent vendor names.
    - Do not invent prices.
    - Do not invent URLs.
    - Use only the supplied search results.
    - Clearly mention when information is unavailable.
    """

    return llm.invoke(prompt).content.strip()


# =========================================================
# START MCP SERVER IN BACKGROUND
# =========================================================

@st.cache_resource
def start_mcp_server():

    def run_server():

        mcp.run(
            transport="http",
            host="127.0.0.1",
            port=8000
        )

    server_thread = threading.Thread(
        target=run_server,
        daemon=True
    )

    server_thread.start()

    # Give server time to start
    time.sleep(3)

    return True


# =========================================================
# MCP SERVER CONFIG
# =========================================================

SERVER = {

    "wedding_planner": {

        "url": "http://127.0.0.1:8000/mcp",

        "transport": "streamable_http"

    }

}


# =========================================================
# LANGGRAPH STATE
# =========================================================

class AgentState(TypedDict):

    messages: Annotated[
        List,
        add_messages
    ]


# =========================================================
# CREATE LANGGRAPH AGENT
# =========================================================

@st.cache_resource
def create_agent():

    async def initialize():

        # MCP client
        client = MultiServerMCPClient(
            SERVER
        )

        # Load MCP tools
        tools = await client.get_tools()

        # LLM
        agent_llm = ChatOpenAI(
            model="gpt-4o-mini",
            temperature=0
        )

        # Bind MCP tools
        llm_tools = agent_llm.bind_tools(
            tools
        )

        # =============================================
        # AGENT NODE
        # =============================================

        def call_agent(
            state: AgentState
        ):

            result = llm_tools.invoke(
                state["messages"]
            )

            return {
                "messages": [result]
            }

        # =============================================
        # GRAPH
        # =============================================

        graph = StateGraph(
            AgentState
        )

        graph.add_node(
            "agent",
            call_agent
        )

        graph.add_node(
            "tools",
            ToolNode(tools)
        )

        graph.add_edge(
            START,
            "agent"
        )

        graph.add_conditional_edges(
            "agent",
            tools_condition
        )

        graph.add_edge(
            "tools",
            "agent"
        )

        return graph.compile()

    return asyncio.run(
        initialize()
    )


# =========================================================
# SYSTEM PROMPT
# =========================================================

SYSTEM_PROMPT = """

You are an AI Wedding Planning Agent.

You have access to these MCP tools:

1. wedding_requirements
2. venue_search
3. vendor_search
4. budget_planner
5. wedding_timeline
6. final_wedding_plan


FOLLOW THIS ORDER EXACTLY.

STEP 1:

Call wedding_requirements using
the exact user query.


STEP 2:

Use the requirements returned by step 1.

Call venue_search using:

location
guest_count
budget


STEP 3:

Call vendor_search using the location.

Search for:

Photographer
Decorator
Makeup Artist
Caterer
Music / DJ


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

Pass the exact results returned
by the previous tools.

Do not skip steps.

Do not invent tool inputs.

Do not invent vendor information.

Once final_wedding_plan returns,
present its result as the final answer.

"""


# =========================================================
# UI CSS
# =========================================================

st.markdown(
    """
    <style>

    .title {
        text-align: center;
        font-size: 45px;
        font-weight: 700;
        margin-bottom: 5px;
    }

    .subtitle {
        text-align: center;
        font-size: 18px;
        margin-bottom: 30px;
    }

    .feature {
        padding: 15px;
        border-radius: 15px;
        text-align: center;
        border: 1px solid #eeeeee;
        background-color: #fff8fb;
        min-height: 120px;
    }

    </style>
    """,
    unsafe_allow_html=True
)


# =========================================================
# TITLE
# =========================================================

st.markdown(
    '<div class="title">💍 AI Wedding Planner</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">Plan your perfect wedding with AI, MCP and LangGraph</div>',
    unsafe_allow_html=True
)


# =========================================================
# FEATURES
# =========================================================

c1, c2, c3, c4, c5 = st.columns(5)


with c1:

    st.markdown(
        """
        <div class="feature">
        📋<br>
        <b>Requirements</b><br>
        <small>Understand your needs</small>
        </div>
        """,
        unsafe_allow_html=True
    )


with c2:

    st.markdown(
        """
        <div class="feature">
        🏛️<br>
        <b>Venues</b><br>
        <small>Find suitable venues</small>
        </div>
        """,
        unsafe_allow_html=True
    )


with c3:

    st.markdown(
        """
        <div class="feature">
        📸<br>
        <b>Vendors</b><br>
        <small>Find wedding vendors</small>
        </div>
        """,
        unsafe_allow_html=True
    )


with c4:

    st.markdown(
        """
        <div class="feature">
        💰<br>
        <b>Budget</b><br>
        <small>Plan your budget</small>
        </div>
        """,
        unsafe_allow_html=True
    )


with c5:

    st.markdown(
        """
        <div class="feature">
        📅<br>
        <b>Timeline</b><br>
        <small>Organize preparation</small>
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
I am planning a traditional wedding in Hyderabad
on November 26, 2026 for 300 guests.

My budget is 50 lakhs.

I prefer vegetarian food and
a traditional indoor venue.
""",

    height=180
)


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

        try:

            # =============================================
            # START MCP SERVER
            # =============================================

            with st.spinner(
                "🔌 Starting MCP server..."
            ):

                start_mcp_server()


            # =============================================
            # LOAD LANGGRAPH AGENT
            # =============================================

            with st.spinner(
                "🤖 Connecting to wedding planning agent..."
            ):

                agent = create_agent()


            # =============================================
            # RUN AGENT
            # =============================================

            messages = [

                (
                    "system",
                    SYSTEM_PROMPT
                ),

                (
                    "user",
                    query
                )

            ]


            with st.spinner(
                "💍 Creating your personalized wedding plan..."
            ):

                result = asyncio.run(
                    agent.ainvoke(
                        {
                            "messages": messages
                        }
                    )
                )


            # =============================================
            # FINAL RESULT
            # =============================================

            final_message = result[
                "messages"
            ][-1]


            st.success(
                "🎉 Your wedding plan is ready!"
            )


            st.markdown(
                "## 💐 Your Wedding Plan"
            )

            st.markdown(
                final_message.content
            )


        except Exception as e:

            st.error(
                f"❌ Application error: {str(e)}"
            )

            st.exception(e)


# =========================================================
# FOOTER
# =========================================================

st.divider()

st.caption(
    "AI Wedding Planner • MCP + LangGraph + Streamlit"
)
