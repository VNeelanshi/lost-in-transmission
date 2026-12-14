import json

from pydantic import ValidationError

from lit import config
from lit.llm import chat
from lit.prompts import EXTRACT_SYSTEM
from lit.schemas import FactList


def _parse(raw: str) -> FactList:
    data = json.loads(raw)
    return FactList.model_validate(data)


def extract_facts(
    text: str,
    *,
    api_key: str | None = None,
    base_url: str | None = None,
    model: str | None = None,
) -> FactList:
    extract_model = model or config.JUDGE_MODEL
    messages = [
        {"role": "system", "content": EXTRACT_SYSTEM},
        {"role": "user", "content": f"<text>{text}</text>"},
    ]
    result = chat(
        messages,
        model=extract_model,
        temperature=0,
        json_mode=True,
        api_key=api_key,
        base_url=base_url,
    )
    try:
        return _parse(result.text)
    except (json.JSONDecodeError, ValidationError) as exc:
        repair = messages + [
            {"role": "assistant", "content": result.text},
            {
                "role": "user",
                "content": (
                    f"Your response was not valid JSON matching the required schema. "
                    f"Error: {exc}. "
                    "Return only the JSON object: "
                    '{"facts":[{"id":"f1","text":"...","type":"...","anchor":"..." or null}]}'
                ),
            },
        ]
        result2 = chat(
            repair,
            model=extract_model,
            temperature=0,
            json_mode=True,
            api_key=api_key,
            base_url=base_url,
        )
        return _parse(result2.text)
