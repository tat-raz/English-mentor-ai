import requests
from urllib.parse import quote
from fastmcp import FastMCP

mcp = FastMCP("EnglishDictionary")


@mcp.tool(description="Найти английское слово и получить его определения, транскрипцию и примеры")
def lookup_word(word: str) -> dict:
    """
    Ищет английское слово во внешнем словаре.

    Args:
        word: Английское слово для поиска.
    """

    word = word.strip().lower()

    if not word:
        return {"error": "Слово не может быть пустым"}

    url = f"https://api.dictionaryapi.dev/api/v2/entries/en/{quote(word)}"

    try:
        response = requests.get(url, timeout=10)

        if response.status_code == 404:
            return {"error": f"Слово '{word}' не найдено"}

        response.raise_for_status()
        data = response.json()

        entry = data[0]

        phonetics = [
            {
                "text": item.get("text"),
                "audio": (
                    "https:" + item["audio"]
                    if item.get("audio", "").startswith("//")
                    else item.get("audio")
                )
            }
            for item in entry.get("phonetics", [])
            if item.get("text") or item.get("audio")
        ]

        meanings = []

        for meaning in entry.get("meanings", []):
            definitions = []

            for definition in meaning.get("definitions", [])[:5]:
                definitions.append({
                    "definition": definition.get("definition"),
                    "example": definition.get("example")
                })

            meanings.append({
                "part_of_speech": meaning.get("partOfSpeech"),
                "definitions": definitions
            })

        return {
            "word": entry.get("word"),
            "phonetic": entry.get("phonetic"),
            "phonetics": phonetics,
            "meanings": meanings,
            "origin": entry.get("origin")
        }

    except requests.RequestException as error:
        return {"error": f"Ошибка обращения к словарю: {str(error)}"}

    except (ValueError, IndexError, KeyError) as error:
        return {"error": f"Не удалось обработать ответ словаря: {str(error)}"}


if __name__ == "__main__":
    mcp.run(
        transport="sse",
        host="0.0.0.0",
        port=8000
    )
