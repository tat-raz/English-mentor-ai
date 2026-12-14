import os
import time
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

folder_id = os.getenv("YANDEX_FOLDER_ID")
api_key = os.getenv("YANDEX_API_KEY")

client = OpenAI(
    base_url="https://ai.api.cloud.yandex.net/v1",
    api_key=api_key,
    project=folder_id
)

model = f"gpt://{folder_id}/qwen3.6-35b-a3b/latest"

prompt = """
Объясни разницу между Present Perfect и Past Simple.
Приведи правила, примеры и небольшое упражнение.
"""

def regular_request():
    print("\n[Обычный запрос]\n")

    start_time = time.time()

    response = client.responses.create(
        model=model,
        input=prompt
    )

    print(response.output_text)

    print(f"\nВремя выполнения: {time.time() - start_time:.2f} сек.")

def streaming_request():
    print("\n[Стриминг]\n")

    start_time = time.time()

    stream = client.responses.create(
        model=model,
        input=prompt,
        stream=True
    )

    first_token = True
    full_text = ""

    for event in stream:
        if event.type == "response.output_text.delta":

            if first_token:
                print(
                    f"Время до первого фрагмента: "
                    f"{time.time() - start_time:.2f} сек.\n"
                )
                first_token = False

            print(event.delta, end="", flush=True)

            full_text += event.delta

    print("\n\n[Стриминг завершён]")

    print(f"Общее время: {time.time() - start_time:.2f} сек.")


def background_request():
    print("\n[Фоновый режим]\n")

    start_time = time.time()

    response = client.responses.create(
        model=model,
        input=prompt,
        background=True
    )

    task_id = response.id

    print(f"ID задачи: {task_id}")
    print("Задача запущена в фоне.")

    while True:
        response = client.responses.retrieve(task_id)

        print(f"Статус: {response.status}")

        if response.status == "completed":
            print("\nИтоговый ответ:\n")
            print(response.output_text)
            break

        elif response.status in [
            "failed",
            "cancelled",
            "incomplete"
        ]:
            print("Задача не была успешно завершена.")
            break

        time.sleep(3)

    print(f"\nОбщее время: {time.time() - start_time:.2f} сек.")

def mixed_request():
    print("\n[Стриминг + фоновый режим]\n")

    stream = client.responses.create(
        model=model,
        input=prompt,
        stream=True,
        background=True
    )

    task_id = None
    last_sequence = None
    start_time = time.time()

    try:
        for event in stream:

            if event.type in [
                "response.created",
                "response.in_progress"
            ]:
                task_id = event.response.id

            sequence = getattr(event, "sequence_number", None)

            if sequence is not None:
                last_sequence = sequence

            if event.type == "response.output_text.delta":
                print(event.delta, end="", flush=True)

            # Имитируем обрыв соединения
            if task_id and time.time() - start_time > 7:
                print("\n\n[Соединение прервано]")
                break

    finally:
        stream.close()

    print(f"\nID задачи: {task_id}")
    print(f"Последнее событие: {last_sequence}")

    if not task_id:
        print("Не удалось получить ID задачи.")
        return

    print("\n[Ожидаем завершения фоновой задачи]")

    while True:
        response = client.responses.retrieve(task_id)

        print(f"Статус: {response.status}")

        if response.status == "completed":
            print("\n[Задача успешно завершена]")
            print("\nПолный ответ:\n")
            print(response.output_text)
            break

        elif response.status in [
            "failed",
            "cancelled",
            "incomplete"
        ]:
            print("Задача не завершилась успешно.")
            break

        time.sleep(3)

if __name__ == "__main__":
    while True:
        print("\nВыбери режим:")
        print("1. Обычный запрос")
        print("2. Стриминг")
        print("3. Фоновый режим")
        print("4. Стриминг + фоновый режим")
        print("0. Выход")

        choice = input("\nТвой выбор: ").strip()

        try:
            if choice == "1":
                regular_request()

            elif choice == "2":
                streaming_request()

            elif choice == "3":
                background_request()

            elif choice == "4":
                mixed_request()

            elif choice == "0":
                break

            else:
                print("Неизвестная команда.")

        except Exception as error:
            print(f"Ошибка: {error}")