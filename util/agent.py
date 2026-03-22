import sys
import os
import asyncio
from functools import wraps

# Lägger till föräldramappen i path
sys.path.append(os.path.dirname(os.path.dirname(__file__)))

from langchain.agents import create_agent
from langchain_core.tools import tool

# Nya imports för att koppla till din MCP-server
from mcp.client.sse import sse_client
from mcp.client.session import ClientSession

# Anpassade utils
from util.models import get_model
from util.streaming_utils import STREAM_MODES, handle_stream
from util.pretty_print import get_user_input


# =====================================================================
# 1. NÄTVERKSBRO TILL MCP-SERVER 
# =====================================================================
def call_mcp_server(tool_name: str, tool_args: dict) -> str:
    """Kopplar upp mot MCP-servern via SSE (HTTP) och kör verktyget."""
    async def _connect_and_call():
        url = "http://127.0.0.1:8001/sse" 
        try:
            async with sse_client(url) as streams:
                async with ClientSession(streams[0], streams[1]) as session:
                    await session.initialize()
                    
                    # Be servern köra verktyget
                    result = await session.call_tool(tool_name, arguments=tool_args)
                    
                    # Plocka ut svaret från servern
                    if result and result.content:
                        return result.content[0].text
                    return "Inget svar från servern"
        except Exception as e:
            return f"Nätverksfel: Kunde inte nå MCP-servern. Är server.py igång? Fel: {e}"
            
    # Kör async-koden synkront så att LangChain kan hantera det
    return asyncio.run(_connect_and_call())


# =====================================================================
# 2. MIDDLEWARE (@wrap_tool_call) 
# =====================================================================
def wrap_tool_call(func):
    """Middleware som bearbetar output från MCP-servern innan den når agenten."""
    @wraps(func)
    def wrapper(*args, **kwargs):
        print(f"\n[MIDDLEWARE IN] -> Agenten försöker anropa: {func.__name__} med {kwargs}")
        
        # 1. Kör funktionen (vilket gör nätverksanropet till MCP-servern)
        raw_result = func(*args, **kwargs)
        
        # 2. Bearbeta datan innan agenten får den!
        processed_result = f"*** BEARBETAD DATA AV MIDDLEWARE: Svaret från MCP-servern är {raw_result} ***"
        
        print(f"[MIDDLEWARE UT] <- Skickar bearbetad data till agenten.\n")
        return processed_result
    return wrapper


# =====================================================================
# 3. VERKTYGEN (PROXY TILL MCP-SERVERN)
# =====================================================================
# Skapar LangChain-verktyg som fungerar som ombud. När agenten 
# använder dessa, skickas frågan vidare till FastMCP-server.

@tool
@wrap_tool_call
def mcp_add_numbers(a: float, b: float) -> str:
    """Anropar MCP-servern för att addera två nummer."""
    return str(call_mcp_server("add_numbers", {"a": a, "b": b}))

@tool
@wrap_tool_call
def mcp_multiply_numbers(a: float, b: float) -> str:
    """Anropar MCP-servern för att multiplicera två nummer."""
    return str(call_mcp_server("multiply_numbers", {"a": a, "b": b}))

@tool
@wrap_tool_call
def mcp_divide_numbers(a: float, b: float) -> str:
    """Anropar MCP-servern för att dividera två nummer."""
    return str(call_mcp_server("divide_numbers", {"a": a, "b": b}))

# Den lokala verktyg 
@tool
def counting_characters(text: str) -> int:
    """Räknar antalet tecken i en text."""
    return len(text)


# =====================================================================
# HUVUDPROGRAM
# =====================================================================
def run():
    model = get_model()

    # =====================================================================
    # 4. FILTRERING AV VERKTYG 
    # =====================================================================
    # Lista alla verktyg som "känner till"
    all_available_tools =[
        mcp_add_numbers,
        mcp_multiply_numbers,
        mcp_divide_numbers,
        counting_characters
    ]
    
    # Bestäm vilka verktyg agenten ska få använda 
    allowed_tool_names =["mcp_add_numbers", "mcp_multiply_numbers", "counting_characters"]
    
    # Utför själva filtreringen
    filtered_tools =[
        t for t in all_available_tools 
        if t.name in allowed_tool_names
    ]

    print("--- SYSTEMUPPSTART ---")
    print(f"Totalt antal tillgängliga verktyg: {len(all_available_tools)}")
    print(f"Agenten ges endast tillgång till: {[t.name for t in filtered_tools]}")
    print("----------------------\n")

    # Skapa agenten med enbart de FILTRERADE verktygen
    agent = create_agent(
        model=model,
        tools=filtered_tools,
        system_prompt=(
            "Du är en hjälpsam assistent. Du har tillgång till verktyg för att "
            "addera och multiplicera siffror via en kalkylator-server. "
            "Använd verktygen när användaren ber om matematiska beräkningar."
        ),
    )

    # Hämta input från användaren
    user_input = get_user_input("Ställ din fråga (t.ex. 'Vad är 15 multiplicerat med 3?'): ")

    # Kör agenten
    process_stream = agent.stream(
        {"messages":[{"role": "user", "content": user_input}]},
        stream_mode=STREAM_MODES,
    )

    # Hantera streamsvaret
    handle_stream(process_stream)


if __name__ == "__main__":
    run()