"""Поведение на нестандартном вводе
python -m nlp.stress_test
"""
from fastapi.testclient import TestClient

from backend.main import app

CASES = [
    ("Пустая строка", ""),
    ("Очень длинный текст (13 000 символов)", "Опыт работы в DS от 3 лет, Python, SQL. " * 325),
    ("Длинный, но допустимый (9 000 символов)", "Нужен аналитик, опыт работы с SQL, Python. Гибрид, ДМС. " * 150),
    ("Текст на другом языке", "We are looking for a data scientist with Python and SQL experience."),
    ("Только знаки препинания", "!!! ... ???"),
    ("Текст из другой предметной области", "Возьмите 200 г муки, 2 яйца и 300 мл молока, замесите тесто и жарьте блины."),
]


def main():
    client = TestClient(app)
    print("| Ввод | Что вернула модель | Приемлемо |\n|---|---|---|")
    for name, text in CASES:
        r = client.post("/extract", json={"text": text})
        d = r.json()
        if "error" in d:
            out = f"HTTP {r.status_code}, error={d['error']}"
        else:
            found = ", ".join(f"{e['text']} ({e['type']})" for e in d["entities"][:5])
            out = f"{len(d['entities'])} сущностей" + (f": {found}" if found else "")
        print(f"| {name} | {out} |  |")


if __name__ == "__main__":
    main()
