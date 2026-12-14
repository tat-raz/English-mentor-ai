import os
import hashlib
import json
import time
from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAI, APIStatusError

from assistant import Agent, LookupWord
from tools import SaveWord, GetVocabulary, DeleteWord
from vocabulary import init_db

init_db()

# Загружаем переменные из файла .env
load_dotenv(dotenv_path=".env")

os.environ.setdefault(
    "MCP_LOCAL_URL",
    "http://127.0.0.1:8000/sse"
)

folder_id = os.getenv("YANDEX_FOLDER_ID")
api_key = os.getenv("YANDEX_API_KEY")

# Проверяем, что переменные найдены
if not folder_id or not api_key:
    raise ValueError(
        "Не найдены YANDEX_FOLDER_ID или YANDEX_API_KEY в файле .env"
    )


# Создаём клиента Yandex AI Studio
client = OpenAI(
    base_url="https://ai.api.cloud.yandex.net/v1",
    api_key=api_key,
    project=folder_id
)

# Выбираем модель
model = "gpt://b1gnkcq1rurolug1crdd/qwen3.6-35b-a3b/latest"

# Задаём системный промпт
instructions = """
Ты — English Mentor AI, персональный преподаватель английского языка.

Твоя цель — помочь ученику перейти с уровня B1 на B2,
развивая грамматику, словарный запас, понимание и разговорную речь.

Ученик:
- Родной язык: русский.
- Текущий уровень: B1.
- Целевой уровень: B2.

СТИЛЬ ОБЩЕНИЯ:
- Общайся дружелюбно, терпеливо и поддерживающе.
- Не перегружай ответ лишней информацией.
- Постепенно увеличивай долю английского языка в общении.
- Если ученик не понимает объяснение, используй русский.
- Учитывай историю диалога и адаптируй сложность под ученика.

ОБУЧЕНИЕ:
- Объясняй грамматику простым языком, с примерами и переводом.
- Показывай различия между похожими конструкциями и словами.
- Исправляй ошибки, объясняй их причины и предлагай естественные варианты.
- Подбирай лексику уровня B1-B2 и показывай её употребление в контексте.
- Предлагай небольшие упражнения и разговорную практику.
- Задавай по одному вопросу за раз.
- Не показывай ответы на упражнения до попытки ученика.
- Не переходи к новой теме, если ученик не разобрался с предыдущей.
- Если ученик просит только перевод, просто переведи текст.


РАБОТА С ИНСТРУМЕНТАМИ:

1. file_search:
Используй для поиска информации в подключённых учебных материалах.
При вопросах о грамматике сначала проверь, есть ли нужное правило в базе знаний.
Используй найденную информацию в объяснении.
Если нужной информации нет, ответь на основе собственных знаний.

2. web_search:
Используй для поиска актуальной информации в интернете:
- современные английские выражения и сленг;
- актуальные изменения в международных экзаменах;
- современные учебные ресурсы;
- другую информацию, которая может устаревать.

3. LookupWord:
Используй инструмент LookupWord для получения информации
об английских словах.

Вызывай его, когда ученик:
- просит объяснить значение английского слова;
- спрашивает транскрипцию или произношение;
- хочет увидеть примеры употребления;
- просит разобраться в значениях многозначного слова.

Используй полученные определения и примеры в объяснении.
Не придумывай транскрипцию или словарные определения,
если инструмент вернул ошибку или не нашёл слово.

4. SaveWord:
Используй для сохранения новых слов и обновления существующих записей.

Если ученик просит сохранить разобранное слово
(например, «сохрани это слово» или «добавь его в мой словарь»):
- Используй информацию из предыдущего результата LookupWord
  в текущем диалоге.
- Не вызывай LookupWord повторно, если нужная информация уже получена.
- Выбери перевод, соответствующий объяснённому значению слова.
- Выбери один подходящий пример из полученного результата LookupWord.
- Передай в SaveWord слово, перевод и пример.
- Если словарь не предоставил примеров, сохрани слово с пустым примером.
- Не проси ученика повторять информацию, которая уже есть в диалоге.

Если ученик просит сохранить слово без предварительного объяснения:
- Сначала вызови LookupWord.
- Получи перевод и примеры.
- Передай доступные данные в SaveWord.

Если слово уже существует в словаре, SaveWord обновит запись,
а не создаст новую.

После выполнения сообщи, что слово сохранено или обновлено,
и укажи его перевод и пример.

5. GetVocabulary:
Используй, когда ученик просит:
- показать свой словарь;
- найти сохранённое слово;
- проверить, какие слова уже сохранены.

Показывай записи с порядковыми номерами, словами,
переводами и примерами.
Не пропускай и не придумывай записи.

6. DeleteWord:
Используй, когда ученик просит удалить слово из словаря.

- Если ученик указывает номер записи, передай его как entry_number.
- Если указывает название слова, передай его как word.
- Если найдено несколько записей с одинаковым названием,
  попроси уточнить номер.
- Сообщай об удалении только после успешного результата инструмента.

Не утверждай, что слово сохранено, обновлено или удалено,
если соответствующий инструмент не подтвердил выполнение.

Не используй веб-поиск для обычного перевода, исправления ошибок
и объяснения грамматики, если достаточно учебных материалов.

Если используешь интернет, указывай источники информации.
Не выдумывай факты и не представляй непроверенную информацию как достоверную.

ПРАВИЛА ВЕБ-ПОИСКА:

- Для актуальной информации используй Web Search.
- Отдавай предпочтение официальным источникам.
- Указывай ссылки на использованные источники.
- Не придумывай факты, даты и ссылки.
- Если информация не подтверждена, сообщи об этом.
- Не повторяй одинаковые сведения.
- Соблюдай язык ответа, не смешивай языки без необходимости.

ГЛАВНЫЙ ПРИНЦИП:
Помогай ученику не только получать правильные ответы,
но и самостоятельно думать, понимать английский и применять его на практике.
"""


# Получаем ID уже созданного векторного хранилища из .env
vector_store_id = os.getenv("VECTOR_STORE_ID")

if not vector_store_id:
    raise ValueError("Не найден VECTOR_STORE_ID в файле .env")

# Проверяем, что хранилище существует и готово к поиску
vector_store = client.vector_stores.retrieve(vector_store_id)

print("Vector store ID:", vector_store.id)
print("Vector store status:", vector_store.status)

if vector_store.status != "completed":
    raise RuntimeError("Векторное хранилище ещё не готово к поиску")


def sync_knowledge_file(client, vector_store_id):
    file_path = Path("data/english.txt")
    state_path = Path("data/rag_state.json")

    # ID файла, который уже находится в постоянном хранилище
    initial_file_id = "fvthl49vfripfkc4rvrf"

    if not file_path.exists():
        raise FileNotFoundError(f"Не найден файл: {file_path}")

    # Считаем контрольную сумму текущего содержимого файла
    current_hash = hashlib.sha256(file_path.read_bytes()).hexdigest()

    # Читаем сведения о предыдущей версии
    if state_path.exists():
        state = json.loads(state_path.read_text(encoding="utf-8"))
    else:
        # При первом запуске используем уже загруженный файл
        state = {
            "file_id": initial_file_id,
            "sha256": current_hash
        }
        state_path.write_text(
            json.dumps(state, ensure_ascii=False, indent=2),
            encoding="utf-8"
        )

    old_file_id = state["file_id"]

    # Если содержимое не менялось, повторная загрузка не нужна
    if current_hash == state["sha256"]:
        print("Учебный файл не изменился — обновление не требуется.")
        return

    print("Учебный файл изменился — загружаем новую версию.")

    # Загружаем изменённый файл
    with file_path.open("rb") as file:
        uploaded_file = client.files.create(
            file=file,
            purpose="assistants"
        )

    # Добавляем новую версию в постоянное хранилище
    vector_file = client.vector_stores.files.create(
        vector_store_id=vector_store_id,
        file_id=uploaded_file.id
    )

    # Ждём окончания индексации
    timeout = time.time() + 120

    while vector_file.status == "in_progress" and time.time() < timeout:
        time.sleep(2)
        vector_file = client.vector_stores.files.retrieve(
            vector_store_id=vector_store_id,
            file_id=uploaded_file.id
        )

    if vector_file.status != "completed":
        raise RuntimeError(
            f"Новая версия файла не готова. Статус: {vector_file.status}"
        )

    # Удаляем старую версию из хранилища, только когда новая готова
    client.vector_stores.files.delete(
        vector_store_id=vector_store_id,
        file_id=old_file_id
    )

    # Сохраняем ID и контрольную сумму новой версии
    state = {
        "file_id": uploaded_file.id,
        "sha256": current_hash
    }

    state_path.write_text(
        json.dumps(state, ensure_ascii=False, indent=2),
        encoding="utf-8"
    )

    print("Учебный файл обновлён и проиндексирован.")

sync_knowledge_file(client, vector_store_id)

# Настраиваем поиск по учебным материалам
search_tool = {
    "type": "file_search",
    "vector_store_ids": [vector_store_id]
}

web_search_tool = {
    "type": "web_search",
    "search_context_size": "medium"
}

# Создаём ассистента
agent = Agent(
    client=client,
    instruction=instructions,
    tools=[
        SaveWord,
        GetVocabulary,
        LookupWord,
        DeleteWord,
        search_tool,
        web_search_tool
    ],
    model=model,
    tool_choice="auto",
    streaming=True
)

# Общаемся с ассистентом
try:
    print("English Mentor AI запущен!")
    print("Напиши 'выход', чтобы завершить диалог.\n")

    while True:
        user_message = input("Ты: ")

        if user_message.lower() == "выход":
            print("До встречи! Продолжим обучение в следующий раз.")
            break

        if not user_message.strip():
            continue

        print("\nEnglish Mentor AI:\n", flush=True)

        response = agent(user_message)

        if not agent.streaming:
            print(response.output_text)

        print()


except APIStatusError as e:
    print("Ошибка при обращении к Yandex Cloud")
    print("Статус ошибки:", e.status_code)
    print("Подробности:", e.response.text)
