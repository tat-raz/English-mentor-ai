import sqlite3
from pathlib import Path
from contextlib import closing


# Путь к существующей базе данных
DB_PATH = Path(__file__).resolve().parent / "vocabulary.db"


def init_db():
    """Создаёт таблицу словаря, если её ещё нет."""

    with closing(sqlite3.connect(DB_PATH)) as connection:
        with connection:
            connection.execute("""
                CREATE TABLE IF NOT EXISTS vocabulary (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    word TEXT NOT NULL,
                    translation TEXT NOT NULL,
                    example TEXT NOT NULL
                )
            """)


def save_word(word, translation, example=None):
    """Добавляет слово или обновляет уже существующую запись."""

    word = word.strip().lower()
    translation = translation.strip()
    example = (example or "").strip()

    if not word or not translation:
        return {
            "status": "error",
            "message": "Слово и перевод не могут быть пустыми."
        }

    with closing(sqlite3.connect(DB_PATH)) as connection:
        with connection:
            cursor = connection.execute(
                """
                SELECT id, example
                FROM vocabulary
                WHERE LOWER(TRIM(word)) = ?
                ORDER BY id
                LIMIT 1
                """,
                (word,)
            )

            existing = cursor.fetchone()

            if existing:
                word_id, old_example = existing

                # Не затираем существующий пример пустым значением
                if not example:
                    example = old_example

                connection.execute(
                    """
                    UPDATE vocabulary
                    SET translation = ?, example = ?
                    WHERE id = ?
                    """,
                    (translation, example, word_id)
                )

                return {
                    "status": "success",
                    "action": "updated",
                    "message": f"Слово {word} уже было в словаре. Запись обновлена."
                }

            connection.execute(
                """
                INSERT INTO vocabulary (word, translation, example)
                VALUES (?, ?, ?)
                """,
                (word, translation, example)
            )

    return {
        "status": "success",
        "action": "added",
        "message": f"Слово {word} добавлено в словарь."
    }


def get_vocabulary():
    """Получает все слова из словаря."""

    with closing(sqlite3.connect(DB_PATH)) as connection:
        connection.row_factory = sqlite3.Row

        cursor = connection.execute(
            """
            SELECT id, word, translation, example
            FROM vocabulary
            ORDER BY id
            """
        )

        vocabulary = [
            dict(row) for row in cursor.fetchall()
        ]

    return vocabulary


def delete_word(word=None, entry_number=None):
    """Удаляет слово по названию или порядковому номеру."""

    with closing(sqlite3.connect(DB_PATH)) as connection:
        with connection:
            if entry_number is not None:
                if entry_number < 1:
                    return {
                        "status": "error",
                        "message": "Номер записи должен быть больше нуля."
                    }

                cursor = connection.execute(
                    """
                    SELECT id, word
                    FROM vocabulary
                    ORDER BY id
                    LIMIT 1 OFFSET ?
                    """,
                    (entry_number - 1,)
                )

                entry = cursor.fetchone()

                if not entry:
                    return {
                        "status": "error",
                        "message": f"Запись номер {entry_number} не найдена."
                    }

                connection.execute(
                    "DELETE FROM vocabulary WHERE id = ?",
                    (entry[0],)
                )

                return {
                    "status": "success",
                    "message": f"Запись №{entry_number} ({entry[1]}) удалена."
                }

            if word:
                word = word.strip().lower()

                cursor = connection.execute(
                    """
                    SELECT id, word
                    FROM vocabulary
                    WHERE LOWER(TRIM(word)) = ?
                    ORDER BY id
                    """,
                    (word,)
                )

                entries = cursor.fetchall()

                if not entries:
                    return {
                        "status": "error",
                        "message": f"Слово {word} не найдено."
                    }

                if len(entries) > 1:
                    return {
                        "status": "error",
                        "message": (
                            f"Найдено несколько записей для {word}. "
                            "Уточни номер записи."
                        )
                    }

                connection.execute(
                    "DELETE FROM vocabulary WHERE id = ?",
                    (entries[0][0],)
                )

                return {
                    "status": "success",
                    "message": f"Слово {word} удалено из словаря."
                }

    return {
        "status": "error",
        "message": "Укажи слово или номер записи для удаления."
    }
