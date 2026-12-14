"""
Fact-survival judge: one batched LLM call per chain, Pydantic-validated.
One repair retry on JSON/validation failure, then raises LLMError.
If the first call returns fewer hops than expected, a second call covers
the missing hops and the results are merged (handles model truncation).
"""
import json

from pydantic import ValidationError

from lit import config
from lit.llm import LLMError, chat
from lit.prompts import JUDGE_SYSTEM
from lit.schemas import Chain, JudgeOutput

# Generous output budget: 8 hops × 8 facts × ~15 tokens/verdict + structure.
_JUDGE_MAX_TOKENS = 3000


def _user_message(chain: Chain, hop_nums: list[int] | None = None) -> str:
    """Build the judge user message, optionally restricted to *hop_nums*."""
    facts_json = json.dumps([{"id": f.id, "text": f.text} for f in chain.facts])
    lines = [
        f"<original>{chain.original}</original>",
        f"<facts>{facts_json}</facts>",
    ]
    hop_map = {h.hop: h.text for h in chain.hops if h.hop > 0}
    targets = hop_nums if hop_nums is not None else sorted(hop_map)
    for n in targets:
        if n in hop_map:
            lines.append(f'<version hop="{n}">{hop_map[n]}</version>')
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


def _chat_judge(messages: list[dict], *, json_mode: bool, api_key, base_url, judge_model: str | None = None) -> str:
    result = chat(
        messages,
        model=judge_model or config.JUDGE_MODEL,
        temperature=config.JUDGE_TEMPERATURE,
        json_mode=json_mode,
        max_tokens=_JUDGE_MAX_TOKENS,
        api_key=api_key,
        base_url=base_url,
    )
    return result.text


def _call_judge(messages: list[dict], *, api_key, base_url, judge_model: str | None = None) -> JudgeOutput:
    """Make one judge call with json_mode fallback and one repair retry."""
    try:
        raw = _chat_judge(messages, json_mode=True, api_key=api_key, base_url=base_url, judge_model=judge_model)
    except LLMError as exc:
        if exc.kind != "bad_request":
            raise
        raw = _chat_judge(messages, json_mode=False, api_key=api_key, base_url=base_url, judge_model=judge_model)

    try:
        return _parse(raw)
    except (json.JSONDecodeError, ValidationError) as exc:
        repair = messages + [
            {"role": "assistant", "content": raw},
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
        raw2 = _chat_judge(repair, json_mode=False, api_key=api_key, base_url=base_url, judge_model=judge_model)
        return _parse(raw2)


def judge_chain(
    chain: Chain,
    *,
    api_key: str | None = None,
    base_url: str | None = None,
    judge_model: str | None = None,
) -> Chain:
    """
    Run the judge on all hops of *chain*. Returns an updated Chain with verdicts filled in.
    If the first call returns fewer hops than expected (model truncation), a second targeted
    call covers the missing hops and the results are merged.
    """
    expected_hops = sorted(h.hop for h in chain.hops if h.hop > 0)
    messages = [
        {"role": "system", "content": JUDGE_SYSTEM},
        {"role": "user", "content": _user_message(chain)},
    ]
    output = _call_judge(messages, api_key=api_key, base_url=base_url, judge_model=judge_model)

    # Detect truncation: hops where the model returned no verdicts.
    judged = {hj.hop for hj in output.hops if hj.verdicts}
    missing = [n for n in expected_hops if n not in judged]

    if missing:
        messages2 = [
            {"role": "system", "content": JUDGE_SYSTEM},
            {"role": "user", "content": _user_message(chain, hop_nums=missing)},
        ]
        output2 = _call_judge(messages2, api_key=api_key, base_url=base_url, judge_model=judge_model)
        # Merge: take missing-hop judgements from output2, keep the rest from output.
        extra = {hj.hop: hj for hj in output2.hops}
        merged = [hj if hj.hop not in missing or hj.verdicts else extra.get(hj.hop, hj)
                  for hj in output.hops]
        # Also add any hops from output2 that were absent from output entirely.
        present = {hj.hop for hj in merged}
        for hj in output2.hops:
            if hj.hop not in present:
                merged.append(hj)
        output = JudgeOutput(hops=merged)

    return _apply(chain, output)
