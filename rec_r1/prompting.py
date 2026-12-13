"""Prompt copied verbatim from the pinned official sparse Amazon-C4 script."""
import json
import re

PROMPT = """You are an expert in query generation. Given a query, your task is to create query terms to retrieve retrieve the most relevant products, ensuring they best meet customer needs.
Below is the query:
```{user_query}```"""

def make_prefix(dp):
    input_str = PROMPT.format(user_query=dp['query'])
    input_str = """<|im_start|>system\nYou are a helpful AI assistant. You first think about the reasoning process in the mind and then provide the user with the answer.<|im_end|>\n<|im_start|>user\n""" + input_str
    input_str += """\nShow your work in <think> </think> tags. Your final response must be in JSON format within <answer> </answer> tags. The generated query should use Boolean operators (AND, OR) to structure your query logically. For example,
<answer>
{
    "query": xxx
}
</answer>.<|im_end|>
<|im_start|>assistant\nLet me solve this step by step.\n<think>"""

    return input_str


def assistant_body(text):
    """Accept a complete training sequence or just an assistant response."""
    for header in ("<|im_start|>assistant", "Assistant:"):
        if header in text:
            return text.rsplit(header, 1)[1].strip()
    return text.strip()


def parse_response(text):
    """Return (query, error); malformed outputs remain failures in evaluation."""
    if not isinstance(text, str):
        return None, "response_not_string"
    body = assistant_body(text)
    tags = ("<think>", "</think>", "<answer>", "</answer>")
    if any(body.count(tag) != 1 for tag in tags):
        return None, "missing_or_repeated_tags"
    positions = [body.index(tag) for tag in tags]
    if positions != sorted(positions):
        return None, "tag_order"
    answer = re.search(r"<answer>(.*?)</answer>", body, re.DOTALL).group(1)
    try:
        obj = json.loads(answer)
    except json.JSONDecodeError:
        return None, "invalid_json"
    if not isinstance(obj, dict) or not isinstance(obj.get("query"), str):
        return None, "query_not_string"
    query = obj["query"].strip()
    if not query:
        return None, "empty_query"
    return query, None
