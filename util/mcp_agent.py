import asyncio
from agents import Agent, Runner
from agents.mcp import MCPServerHTTP


async def main():
    # 🔗 MCP-server
    mcp_server = MCPServerHTTP(
        base_url="http://localhost:8001"
    )

    # 🤖 Agent
    agent = Agent(
        name="MCP Math Agent",
        instructions="You are a helpful assistant that uses MCP tools to solve math problems.",
        mcp_servers=[mcp_server],
    )

    result = await Runner.run(
        agent,
        "What is 10 divided by 2?"
    )

    print(result.final_output)


if __name__ == "__main__":
    asyncio.run(main())
