"""
Fact-survival judge: one batched LLM call per chain, Pydantic-validated.
One repair retry on JSON/validation failure, then raises LLMError.
"""
import json

from pydantic import ValidationError

from lit import config
from lit.llm import LLMError, chat
from lit.prompts import JUDGE_SYSTEM
from lit.schemas import Chain, JudgeOutput


def _user_message(chain: Chain) -> str:
    facts_json = json.dumps([{"id": f.id, "text": f.text} for f in chain.facts])
    lines = [
        f"<original>{chain.original}</original>",
        f"<facts>{facts_json}</facts>",
    ]
    for hop in chain.hops:
        if hop.hop == 0:
            continue
        lines.append(f'<version hop="{hop.hop}">{hop.text}</version>')
    return "\n".join(lines)


def _parse(raw: str) -> JudgeOutput:
    return JudgeOutput.model_validate(json.loads(raw))


def _apply(chain: Chain, output: JudgeOutput) -> Chain:
    verdict_map = {hj.hop: {v.fact_id: v.verdict for v in hj.verdicts} for hj in output.hops}
    invented_map = {hj.hop: hj.invented for hj in output.hops}
    updated = []
    for hop in chain.hops:
        if hop.hop == 0:
            updated.append(hop)
        else:
            updated.append(hop.model_copy(update={
                "verdicts": verdict_map.get(hop.hop, {}),
                "invented": invented_map.get(hop.hop, []),
            }))
    return chain.model_copy(update={"hops": updated})


def judge_chain(
    chain: Chain,
    *,
    api_key: str | None = None,
    base_url: str | None = None,
) -> Chain:
    """Run the judge on all hops of *chain*. Returns an updated Chain with verdicts filled in."""
    messages = [
        {"role": "system", "content": JUDGE_SYSTEM},
        {"role": "user", "content": _user_message(chain)},
    ]
    result = chat(
        messages,
        model=config.JUDGE_MODEL,
        temperature=config.JUDGE_TEMPERATURE,
        json_mode=True,
        api_key=api_key,
        base_url=base_url,
    )
    try:
        return _apply(chain, _parse(result.text))
    except (json.JSONDecodeError, ValidationError) as exc:
        repair = messages + [
            {"role": "assistant", "content": result.text},
            {
                "role": "user",
                "content": (
                    f"Your response was not valid JSON matching the required schema. "
                    f"Error: {exc}. "
                    "Return only: "
                    '{"hops":[{"hop":1,"verdicts":[{"fact_id":"f1","verdict":"preserved"}],"invented":[]}]}'
                ),
            },
        ]
        result2 = chat(
            repair,
            model=config.JUDGE_MODEL,
            temperature=config.JUDGE_TEMPERATURE,
            json_mode=True,
            api_key=api_key,
            base_url=base_url,
        )
        return _apply(chain, _parse(result2.text))
