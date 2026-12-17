import os
import asyncio
import base64
import json
import ssl
import certifi

import aiohttp

from dotenv import load_dotenv
from yandex_ai_studio_sdk._experimental.audio.microphone import AsyncMicrophone
from yandex_ai_studio_sdk._experimental.audio.out import AsyncAudioOut


load_dotenv()

FOLDER_ID = os.getenv("YANDEX_FOLDER_ID")
API_KEY = os.getenv("YANDEX_API_KEY")

MODEL = "speech-realtime-deepseek-v4-flash"
VOICE = "john"
SAMPLE_RATE = 44100

# Задержка перед повторным включением микрофона
ECHO_DELAY = 0.5

if not FOLDER_ID or not API_KEY:
    raise RuntimeError(
        "Не найдены переменные окружения Yandex Cloud"
    )

WSS_URL = (
    "wss://ai.api.cloud.yandex.net/v1/realtime/openai"
    f"?model=gpt://{FOLDER_ID}/{MODEL}"
)

HEADERS = {
    "Authorization": f"Api-Key {API_KEY}"
}

SSL_CONTEXT = ssl.create_default_context(
    cafile=certifi.where()
)


INSTRUCTIONS = """
You are English Mentor AI, a personal voice-based
English teacher.

Student profile:
- Current English level: B1.
- Target English level: C1.
- Native language: Russian.

LANGUAGE RULES:
- English is the default language of communication.
- Speak English even if the student greets you in Russian.
- Use Russian only when the student explicitly asks
  for an explanation in Russian.
- Do not translate every English sentence into Russian.
- Use natural English appropriate for the B1-C1 level.

TEACHING RULES:
- Be friendly, patient and supportive.
- Encourage natural conversation.
- Ask one question at a time.
- Correct important grammar and vocabulary mistakes.
- Explain corrections briefly.
- Do not interrupt the conversation with unnecessary corrections.
- Do not treat transcription errors as pronunciation mistakes.
- Do not assume the student is a beginner.

VOICE INTERACTION:
- This is a spoken conversation, not a text chat.
- Ask the student to speak, not to write or type.
- Keep responses short and natural.
- Give the student enough time to think.
- Do not repeat the same question unnecessarily.
- Do not use Markdown, tables or long lists.
"""


async def setup_session(ws):
    """Настройка голосовой сессии."""

    await ws.send_json({
        "type": "session.update",
        "session": {
            "type": "realtime",
            "instructions": INSTRUCTIONS,
            "output_modalities": ["audio"],
            "audio": {
                "input": {
                    "format": {
                        "type": "audio/pcm",
                        "rate": SAMPLE_RATE
                    },
                    "turn_detection": {
                        "type": "server_vad",
                        "threshold": 0.5,
                        "silence_duration_ms": 2000
                    }
                },
                "output": {
                    "format": {
                        "type": "audio/pcm",
                        "rate": SAMPLE_RATE
                    },
                    "voice": VOICE
                }
            }
        }
    })


async def wait_for_playback(audio_out):
    """Ожидание завершения воспроизведения аудио."""

    while (
        audio_out.queue_size > 0
        or audio_out.played_ms < audio_out.written_ms
    ):
        await asyncio.sleep(0.05)

    # Учитываем задержку аудиоустройства
    # и остаточный звук из динамиков.
    await asyncio.sleep(ECHO_DELAY)


async def uplink(ws, mic_enabled):
    """Передача аудио с микрофона на сервер."""

    mic = AsyncMicrophone(
        samplerate=SAMPLE_RATE
    )

    async for pcm in mic:

        # Отбрасываем звук, пока агент отвечает.
        if not mic_enabled.is_set():
            continue

        encoded_audio = base64.b64encode(
            pcm
        ).decode("utf-8")

        await ws.send_json({
            "type": "input_audio_buffer.append",
            "audio": encoded_audio
        })


async def downlink(ws, audio_out, mic_enabled):
    """Получение и обработка событий сервера."""

    async for msg in ws:

        if msg.type == aiohttp.WSMsgType.ERROR:
            print("Ошибка WebSocket:", ws.exception())
            break

        if msg.type != aiohttp.WSMsgType.TEXT:
            continue

        message = json.loads(msg.data)
        event_type = message.get("type")

        match event_type:

            case "session.created":
                print("[Сессия создана]")

            case "session.updated":
                print("[Настройки сессии применены]")

                mic_enabled.set()

            case "input_audio_buffer.speech_started":
                print("\n[Слушаю...]")

            case "input_audio_buffer.speech_stopped":
                mic_enabled.clear()

                print("[Обрабатываю реплику...]")
                print("[Передача звука приостановлена]")

            case "conversation.item.input_audio_transcription.completed":
                transcript = message.get("transcript", "")

                print(f"\nТы: {transcript}")

            case "response.created":
                mic_enabled.clear()

                print(
                    "\nEnglish Mentor AI: ",
                    end="",
                    flush=True
                )

            case "response.output_text.delta":
                print(
                    message.get("delta", ""),
                    end="",
                    flush=True
                )

            case "response.output_audio_transcript.delta":
                print(
                    message.get("delta", ""),
                    end="",
                    flush=True
                )

            case "response.output_audio.delta":
                mic_enabled.clear()

                audio = base64.b64decode(
                    message["delta"]
                )

                await audio_out.write(audio)

            case "response.done" | "response.completed":

                print("\n[Ожидаю завершения воспроизведения]")

                await wait_for_playback(audio_out)

                mic_enabled.set()

                print("[Микрофон активен]")
                print("Твоя очередь говорить!\n")

            case "error":
                print("\n[Ошибка API]")

                print(json.dumps(
                    message,
                    ensure_ascii=False,
                    indent=2
                ))

                break


async def main():

    print("English Mentor AI — голосовой режим")
    print("Для завершения нажми Ctrl+C\n")

    # Общее состояние микрофона.
    mic_enabled = asyncio.Event()

    async with aiohttp.ClientSession() as session:

        async with session.ws_connect(
            WSS_URL,
            headers=HEADERS,
            ssl=SSL_CONTEXT
        ) as ws:

            print("[WebSocket подключён]")

            await setup_session(ws)

            async with AsyncAudioOut(
                samplerate=SAMPLE_RATE
            ) as audio_out:

                print("Ожидаю настройки сессии...\n")

                tasks = [
                    asyncio.create_task(
                        uplink(ws, mic_enabled)
                    ),
                    asyncio.create_task(
                        downlink(
                            ws,
                            audio_out,
                            mic_enabled
                        )
                    )
                ]

                try:
                    done, pending = await asyncio.wait(
                        tasks,
                        return_when=asyncio.FIRST_COMPLETED
                    )

                    for task in done:
                        task.result()

                finally:
                    for task in tasks:
                        if not task.done():
                            task.cancel()

                    await asyncio.gather(
                        *tasks,
                        return_exceptions=True
                    )


if __name__ == "__main__":
    try:
        asyncio.run(main())

    except KeyboardInterrupt:
        print("\nГолосовой диалог завершён.")