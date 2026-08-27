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

