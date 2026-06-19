from llm.router import generate

_FALLBACK_CRITIQUE = {
    "scores": {"clarity": 7, "depth": 7, "accuracy": 7, "structure": 7, "insight": 7},
    "overall": 7.0,
    "feedback": "Could not parse critic response — using default scores.",
    "approved": False,
}


def extract_json(text: str) -> dict:
    import json
    import re

    text = re.sub(r"```(?:json)?\s*", "", text).strip()

    # Try full parse first
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass

    # Try extracting the first {...} block
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if match:
        try:
            return json.loads(match.group())
        except json.JSONDecodeError:
            pass

    # Safe fallback — never crash the pipeline
    print(f"[critic] JSON parse failed, using fallback. Raw response:\n{text[:300]}")
    return _FALLBACK_CRITIQUE.copy()
        
def critic_agent(report: str) -> dict:
    """
    Evaluate report quality and decide if it needs revision
    """

    system_prompt = """
        You are a strict research critic.

        Return ONLY valid JSON.
        Do NOT include any explanation, text, or markdown.

        Evaluate the report based on:
        - Clarity
        - Depth
        - Accuracy
        - Structure
        - Insightfulness

        Return JSON:
        {
        "scores": {
            "clarity": 0-10,
            "depth": 0-10,
            "accuracy": 0-10,
            "structure": 0-10,
            "insight": 0-10
        },
        "overall": float,
        "feedback": "what to improve",
        "approved": true/false
        }

        Rules:
        - Score each category from 0 to 10, with 10 being the best. Do not give half scores, only integers.
        - Approve only if overall >= 7.5, DO NOT CONSIDER INDIVIDUAL SCORES for approval,if overall is >=7.5, APPROVE regardless of individual scores
        - Be critical, not nice
    """

    user_prompt = f"""
        Evaluate this report:

        {report}
    """

    response = generate([
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ])

    
    return extract_json(response)