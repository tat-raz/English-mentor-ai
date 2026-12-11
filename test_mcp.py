import asyncio
from fastmcp import Client
from fastmcp.client.transports import SSETransport


async def main():
    transport = SSETransport(
        "https://showdown-acronym-spinout.ngrok-free.dev/sse"
    )

    async with Client(transport) as client:

        tools = await client.list_tools()

        print("Доступные инструменты:")
        for tool in tools:
            print(tool.name, tool.description)

        result = await client.call_tool(
            "lookup_word",
            {"word": "accomplish"}
        )

        print("\nРезультат поиска:")
        print(result)


if __name__ == "__main__":
    asyncio.run(main())