import re
from datetime import date

from lit import config
from lit.llm import chat
from lit.prompts import HOP_SYSTEM, PROMPT_VERSION
from lit.schemas import Chain, Fact, HopResult


def _strip_text_tags(text: str) -> str:
    return re.sub(r"</?text>", "", text).strip()


def run_chain(
    original: str,
    facts: list[Fact],
    *,
    chain_id: str,
    api_key: str | None = None,
    base_url: str | None = None,
    n_hops: int | None = None,
    temperature: float | None = None,
    model: str | None = None,
    on_hop: "((int, str) -> None) | None" = None,
) -> Chain:
    n = n_hops if n_hops is not None else config.N_HOPS
    temp = temperature if temperature is not None else config.HOP_TEMPERATURE
    hop_model = model or config.HOP_MODEL
    hops: list[HopResult] = [
        HopResult(hop=0, text=original, similarity=1.0, survival=1.0)
    ]
    current = original
    for i in range(1, n + 1):
        messages = [
            {"role": "system", "content": HOP_SYSTEM},
            {"role": "user", "content": f"<text>{current}</text>"},
        ]
        result = chat(
            messages,
            model=hop_model,
            temperature=temp,
            api_key=api_key,
            base_url=base_url,
        )
        hop_text = _strip_text_tags(result.text)
        hops.append(HopResult(hop=i, text=hop_text))
        if on_hop is not None:
            on_hop(i, hop_text)
        current = hop_text

    return Chain(
        id=chain_id,
        original=original,
        facts=facts,
        hops=hops,
        meta={
            "hop_model": hop_model,
            "hop_temperature": temp,
            "prompt_version": PROMPT_VERSION,
            "date": date.today().isoformat(),
        },
    )
