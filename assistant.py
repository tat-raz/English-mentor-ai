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
        max_tool_rounds=5
    ):
        self.client = client
        self.instruction = instruction
        self.model = model
        self.tool_choice = tool_choice
        self.max_tool_rounds = max_tool_rounds

        tools = tools or []

        # Словарь: имя инструмента -> Pydantic-класс
        self.tool_map = {
            tool.__name__: tool
            for tool in tools
            if isinstance(tool, type)
            and issubclass(tool, BaseModel)
        }

        # Преобразуем инструменты в формат Responses API
        self.tools = [
            self._create_tool_annot(tool)
            for tool in tools
        ]

        # Храним previous_response_id для каждой сессии
        self.user_sessions = {}

    @staticmethod
    def _create_tool_annot(tool):
        """Создаёт описание инструмента для Responses API."""

        # Обычный словарь, например file_search,
        # передаём без изменений
        if isinstance(tool, dict):
            return tool

        # Pydantic-класс преобразуем в описание функции
        if isinstance(tool, type) and issubclass(tool, BaseModel):
            return {
                "type": "function",
                "name": tool.__name__,
                "description": tool.__doc__ or "",
                "parameters": tool.model_json_schema()
            }

        raise TypeError(f"Неподдерживаемый инструмент: {tool}")

    def __call__(self, message, session_id="default"):
        """Обрабатывает сообщение пользователя."""

        previous_response_id = self.user_sessions.get(session_id)

        # Первый запрос к модели
        response = self.client.responses.create(
            model=self.model,
            instructions=self.instruction,
            input=message,
            tools=self.tools,
            tool_choice=self.tool_choice,
            previous_response_id=previous_response_id,
            store=True
        )

        # Обрабатываем вызовы Python-функций
        for _ in range(self.max_tool_rounds):

            tool_calls = [
                item
                for item in response.output
                if item.type == "function_call"
            ]

            # Если модель не вызвала Python-инструменты,
            # значит, можно завершить обработку
            if not tool_calls:
                break

            outputs = []

            for call in tool_calls:
                print(f"Обработка: {call.name} ({call.arguments})")

                try:
                    # Находим нужный Pydantic-класс
                    tool_class = self.tool_map[call.name]

                    # Преобразуем JSON-аргументы в Python-словарь
                    arguments = json.loads(call.arguments or "{}")

                    # Создаём Pydantic-объект и проверяем данные
                    obj = tool_class.model_validate(arguments)

                    # Выполняем бизнес-логику инструмента
                    result = obj.process(session_id)

                except Exception as error:
                    result = f"Ошибка выполнения инструмента: {error}"

                # Формируем результат для Responses API
                outputs.append({
                    "type": "function_call_output",
                    "call_id": call.call_id,
                    "output": str(result)
                })

            # Отправляем результаты инструментов обратно модели
            response = self.client.responses.create(
                model=self.model,
                instructions=self.instruction,
                input=outputs,
                tools=self.tools,
                tool_choice=self.tool_choice,
                previous_response_id=response.id,
                store=True
            )

        # Не сохраняем незавершённый ответ как состояние сессии
        if response.status == "incomplete":
            print(
                "WARNING: Incomplete response status. "
                f"Reason={response.incomplete_details.reason}"
            )
        else:
            self.user_sessions[session_id] = response.id

        return response
