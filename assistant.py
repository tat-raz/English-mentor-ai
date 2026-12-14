import json
from pydantic import BaseModel

import asyncio
import os
from fastmcp import Client


class LookupWord(BaseModel):
    """Получить из английского словаря определение, транскрипцию и примеры слова."""

    word: str

    def process(self, session_id):
        return asyncio.run(self._call_mcp())

    async def _call_mcp(self):
        server_url = os.getenv(
            "MCP_LOCAL_URL",
            "http://127.0.0.1:8000/sse"
        )

        async with Client(server_url) as mcp_client:
            result = await mcp_client.call_tool(
                "lookup_word",
                {"word": self.word}
            )

        if result.is_error:
            error_text = "\n".join(
                item.text
                for item in result.content
                if hasattr(item, "text")
            )
            return f"Ошибка словаря: {error_text}"

        data = result.structured_content

        if data is None:
            data = result.data

        if data is not None:
            return json.dumps(data, ensure_ascii=False, indent=2)

        return "\n".join(
            item.text
            for item in result.content
            if hasattr(item, "text")
        )

class Agent:
    def __init__(
        self,
        client,
        instruction,
        tools=None,
        model=None,
        tool_choice="auto",
        max_tool_rounds=5,
        streaming=False
    ):
        self.client = client
        self.instruction = instruction
        self.model = model
        self.tool_choice = tool_choice
        self.max_tool_rounds = max_tool_rounds
        self.streaming = streaming

        tools = tools or []

        self.tool_map = {
            tool.__name__: tool
            for tool in tools
            if isinstance(tool, type)
            and issubclass(tool, BaseModel)
        }

        self.tools = [
            self._create_tool_annot(tool)
            for tool in tools
        ]

        self.user_sessions = {}

    @staticmethod
    def _create_tool_annot(tool):
        if isinstance(tool, dict):
            return tool

        if isinstance(tool, type) and issubclass(tool, BaseModel):
            return {
                "type": "function",
                "name": tool.__name__,
                "description": tool.__doc__ or "",
                "parameters": tool.model_json_schema()
            }

        raise TypeError(f"Неподдерживаемый инструмент: {tool}")

    def _create_response(self, input_data, previous_response_id=None):
        params = {
            "model": self.model,
            "instructions": self.instruction,
            "input": input_data,
            "tools": self.tools,
            "tool_choice": self.tool_choice,
            "previous_response_id": previous_response_id,
            "store": True
        }

        # Обычный режим
        if not self.streaming:
            return self.client.responses.create(**params)

        # Режим стриминга
        stream = self.client.responses.create(
            **params,
            stream=True
        )

        response_id = None
        final_response = None
        has_text = False

        try:
            for event in stream:

                if event.type in (
                    "response.created",
                    "response.in_progress"
                ):
                    response_id = event.response.id

                elif event.type == "response.output_text.delta":
                    print(event.delta, end="", flush=True)
                    has_text = True

                elif event.type in (
                    "response.completed",
                    "response.done",
                    "response.incomplete",
                    "response.failed"
                ):
                    final_response = getattr(event, "response", None)

                    if final_response is not None:
                        response_id = final_response.id

                elif event.type == "error":
                    raise RuntimeError(str(event))

        finally:
            stream.close()

        if has_text:
            print()

        # Если получили готовый объект Response из событий
        if final_response is not None:
            return final_response

        # Иначе получаем полный объект по ID
        if response_id:
            return self.client.responses.retrieve(response_id)

        raise RuntimeError("Не удалось получить ответ модели.")

    def __call__(self, message, session_id="default"):
        previous_response_id = self.user_sessions.get(session_id)

        response = self._create_response(
            input_data=message,
            previous_response_id=previous_response_id
        )

        print("\n[DEBUG: Response output]")

        for item in response.output:
            print(item.type)

        # Обработка вызовов инструментов
        for _ in range(self.max_tool_rounds):

            if response.status in ("failed", "cancelled", "incomplete"):
                break

            tool_calls = [
                item for item in response.output
                if item.type == "function_call"
            ]

            if not tool_calls:
                break

            outputs = []

            for call in tool_calls:
                print(f"\n[Вызов инструмента: {call.name}]")

                try:
                    tool_class = self.tool_map[call.name]

                    arguments = json.loads(
                        call.arguments or "{}"
                    )

                    obj = tool_class.model_validate(arguments)

                    result = obj.process(session_id)

                except Exception as error:
                    result = f"Ошибка выполнения инструмента: {error}"

                outputs.append({
                    "type": "function_call_output",
                    "call_id": call.call_id,
                    "output": str(result)
                })

            # Передаём результаты инструментов обратно модели
            response = self._create_response(
                input_data=outputs,
                previous_response_id=response.id
            )

        pending_calls = any(
            item.type == "function_call"
            for item in response.output
        )

        if response.status != "completed":
            print(f"\n[Статус ответа: {response.status}]")

        elif pending_calls:
            print("\n[Достигнут лимит вызовов инструментов]")

        else:
            self.user_sessions[session_id] = response.id

        return response