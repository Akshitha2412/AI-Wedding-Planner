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