"""Tool calling: the model ASKS, your code RUNS."""
import ast
import datetime as dt
import json
import operator

from common import MODEL, client

_OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv}


def _eval(n):
    if isinstance(n, ast.Constant) and isinstance(n.value, (int, float)):
        return n.value
    if isinstance(n, ast.BinOp) and type(n.op) in _OPS:
        return _OPS[type(n.op)](_eval(n.left), _eval(n.right))
    if isinstance(n, ast.UnaryOp) and isinstance(n.op, ast.USub):
        return -_eval(n.operand)
    raise ValueError("unsupported expression")


def calculator(expression: str):
    return _eval(ast.parse(expression, mode="eval").body)   # safe: no eval()


def get_time():
    return dt.datetime.now().strftime("%Y-%m-%d %H:%M")


FUNCS = {"calculator": calculator, "get_time": get_time}
TOOLS = [
    {"type": "function", "function": {
        "name": "calculator",
        "description": "Do exact arithmetic. Use for ANY math. Supports + - * / and parentheses.",
        "parameters": {"type": "object", "properties": {"expression": {"type": "string"}}, "required": ["expression"]}}},
    {"type": "function", "function": {
        "name": "get_time",
        "description": "Get the current local date and time.",
        "parameters": {"type": "object", "properties": {}}}},
]

messages = [{"role": "user", "content": "What is 4821 * 377, and what time is it right now?"}]

for step in range(5):                                       # the agent loop (ReAct)
    r = client.chat.completions.create(model=MODEL, messages=messages, tools=TOOLS)
    msg = r.choices[0].message
    if not msg.tool_calls:
        print("\nFINAL ANSWER:", msg.content)
        break
    messages.append(msg.model_dump(exclude_none=True))
    for tc in msg.tool_calls:
        args = json.loads(tc.function.arguments or "{}")
        result = FUNCS[tc.function.name](**args)           # YOUR code executes the tool
        print(f"[step {step}] model asked for {tc.function.name}({args}) -> {result}")
        messages.append({"role": "tool", "tool_call_id": tc.id, "content": str(result)})
