import json
from typing import Optional

from pydantic import BaseModel, Field
from vocabulary import save_word, get_vocabulary, delete_word


class SaveWord(BaseModel):
    """Сохраняет английское слово с переводом и примером в словарь пользователя."""

    word: str = Field(
        description="Английское слово"
    )

    translation: str = Field(
        description="Перевод английского слова на русский"
    )

    example: Optional[str] = Field(
        default=None,
        description=(
            "Пример предложения с этим английским словом. "
            "Если пример доступен в результате LookupWord, обязательно передай его."
        )
    )

    def process(self, session_id):
        """Добавляет слово или обновляет существующую запись."""

        return save_word(
            self.word,
            self.translation,
            self.example
        )


class GetVocabulary(BaseModel):
    """Возвращает список слов, сохранённых пользователем."""

    def process(self, session_id):
        """Получает сохранённые слова."""

        vocabulary = get_vocabulary()

        if not vocabulary:
            return "Твой словарь пока пуст."

        return json.dumps(
            vocabulary,
            ensure_ascii=False,
            indent=2
        )


class DeleteWord(BaseModel):
    """Удаляет слово из словаря по названию или порядковому номеру."""

    word: Optional[str] = Field(
        default=None,
        description="Английское слово, которое нужно удалить"
    )

    entry_number: Optional[int] = Field(
        default=None,
        description="Порядковый номер записи в показанном словаре"
    )

    def process(self, session_id):
        """Удаляет выбранную запись."""

        return delete_word(
            word=self.word,
            entry_number=self.entry_number
        )
