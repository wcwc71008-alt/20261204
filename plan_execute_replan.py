
import ast
import operator as op
from typing import Annotated, Literal, TypedDict

from pydantic import BaseModel, Field
from langchain_ollama import ChatOllama
from langchain_core.tools import tool
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.checkpoint.memory import InMemorySaver


# ---------------- 模型 ----------------
llm = ChatOllama(
    model="qwen3.5:4b",
    base_url="http://127.0.0.1:11434",
    temperature=0,
    reasoning=False,
)


def structured(schema, prompt: str, retries: int = 2):
    """带重试的结构化输出：本机 CUDA 偶发初始化失败，重试即可。"""
    last = None
    for _ in range(retries + 1):
        try:
            return llm.with_structured_output(schema).invoke(prompt)
        except Exception as e:  # noqa: BLE001
            last = e
    raise last


# ---------------- 工具 ----------------
_OPS = {
    ast.Add: op.add,
    ast.Sub: op.sub,
    ast.Mult: op.mul,
    ast.Div: op.truediv,
    ast.FloorDiv: op.floordiv,
    ast.Mod: op.mod,
    ast.Pow: op.pow,
}


def _eval_node(node):
    if isinstance(node, ast.Expression):
        return _eval_node(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
        return _OPS[type(node.op)](_eval_node(node.left), _eval_node(node.right))
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        return -_eval_node(node.operand)
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.UAdd):
        return _eval_node(node.operand)
    raise ValueError("不支持的表达式")


@tool
def calculator(expression: str) -> str:
    """计算数学表达式，支持加减乘除、括号和乘方，例如 23*17+45"""
    expr = expression.replace("×", "*").replace("÷", "/")
    try:
        return str(_eval_node(ast.parse(expr, mode="eval")))
    except Exception as e:  # noqa: BLE001
        return f"计算失败：{e}"


# 演示资料库
FACTS = {
    "冠军": "2025年NBA总冠军是俄克拉荷马城雷霆。",
    "球员": "2025年NBA总冠军雷霆的主力球员包括谢伊·吉尔杰斯-亚历山大、"
           "杰伦·威廉姆斯、切特·霍姆格伦。",
    "教练": "雷霆主教练是马克·戴格诺特。",
    "西部决赛对手": "2025年西部决赛，雷霆4-1淘汰明尼苏达森林狼。",
    "总决赛对手": "2025年总决赛，雷霆4-3击败印第安纳步行者夺冠。",
    "天气": "成都今天小雨，18°C。",
    "产品": "智能台灯：AI护眼、自动调色温、无线充电底座、语音控制。",
}


@tool
def search_info(keyword: str) -> str:
    """查询演示资料库，支持 NBA 2025、天气、产品信息；回答前先查，不要编造"""
    key = keyword.lower()
    for name, value in FACTS.items():
        if name in key or key in name:
            return value
    return "资料库暂未收录该信息，请如实说明，不要编造。"


TOOLS = {t.name: t for t in [calculator, search_info]}
llm_with_tools = llm.bind_tools(list(TOOLS.values()))


# ---------------- 结构化输出 ----------------
class Task(BaseModel):
    description: str = Field(description="一句话任务描述，动词开头")


class Plan(BaseModel):
    goal: str = Field(description="用户目标")
    tasks: list[Task] = Field(description="2 到 4 个可执行任务")


class ReplanDecision(BaseModel):
    action: Literal["continue", "rewrite", "finish"]
    reason: str = Field(description="判断理由，一句话")
    new_tasks: list[str] = Field(
        default_factory=list,
        description="仅 rewrite 时给出：替换未完成任务的新任务列表",
    )


# ---------------- 状态 ----------------
class State(TypedDict):
    messages: Annotated[list, add_messages]
    goal: str
    tasks: list[dict]          # [{id, description, status, result}]
    current_index: int
    step: int
    replans: int
    decision_action: str
    final_answer: str


MAX_STEPS = 8


def _next_pending(tasks: list[dict]):
    for i, task in enumerate(tasks):
        if task["status"] == "pending":
            return i
    return None


# ---------------- 节点 ----------------
def planner(state: State):
    """主 Agent：把目标拆成任务列表，并把第一个任务标为 in_progress。"""
    plan = structured(
        Plan,
        "你是任务规划器。把用户目标拆成 2 到 4 个可执行任务，每个任务一句话。\n"
        "任务必须直接服务于目标，不要扩展出目标没要求的内容。\n"
        "只拆信息查询/计算类任务，不要把“总结/汇报”列成任务，总结由系统收尾自动完成。\n"
        "如果目标里有“根据…再…”的条件判断，不要压缩成一个任务，先查条件，再查结果。\n"
        f"目标：{state['goal']}",
    )
    tasks = [
        {"id": i + 1, "description": t.description, "status": "pending", "result": ""}
        for i, t in enumerate(plan.tasks)
    ]
    idx = _next_pending(tasks)
    if idx is not None:
        tasks[idx]["status"] = "in_progress"
    return {
        "tasks": tasks,
        "current_index": idx if idx is not None else -1,
        "step": 0,
        "replans": 0,
        "decision_action": "continue",
        "final_answer": "",
    }


def executor(state: State):
    """子 Agent：只执行 current_index 指向的那一个任务。"""
    idx = state["current_index"]
    tasks = state["tasks"]
    if idx < 0 or idx >= len(tasks):
        return {}

    task = tasks[idx]
    task["status"] = "in_progress"
    messages = [
        SystemMessage(
            "你是任务执行者。优先调用工具获取事实，不要编造；"
            "一次能拿到的信息就一次拿完，最后用一两句话汇报结果。"
        ),
        HumanMessage(task["description"]),
    ]

    result = ""
    for _ in range(4):
        response = llm_with_tools.invoke(messages)
        messages.append(response)
        if not response.tool_calls:
            result = response.content
            break
        for call in response.tool_calls:
            tool = TOOLS.get(call["name"])
            if tool is None:
                content = f"工具不存在：{call['name']}"
            else:
                try:
                    content = str(tool.invoke(call["args"]))
                except Exception as e:  # noqa: BLE001
                    content = f"工具执行失败：{e}"
            messages.append(ToolMessage(content=content, tool_call_id=call["id"]))
    else:
        result = "工具循环超过上限，未能完成"

    task["status"] = "completed" if result else "failed"
    task["result"] = result
    return {
        "tasks": tasks,
        "step": state["step"] + 1,
        "messages": [AIMessage(content=f"[任务{task['id']} {task['status']}] {result}")],
    }


def replanner(state: State):
    """重规划器：根据执行结果决定继续、重写计划还是结束。"""
    # 保护：步数或重写次数超限就收尾，避免无限重写
    if state["step"] >= MAX_STEPS or state["replans"] >= 2:
        tasks = state["tasks"]
        for task in tasks:
            if task["status"] in ("pending", "in_progress"):
                task["status"] = "skipped"
        return {
            "tasks": tasks,
            "current_index": -1,
            "replans": state["replans"],
            "decision_action": "finish",
            "final_answer": "",
        }

    tasks = state["tasks"]
    done = [t for t in tasks if t["status"] == "completed"]
    pending = [t for t in tasks if t["status"] == "pending"]
    last = tasks[state["current_index"]] if state["current_index"] >= 0 else None

    prompt = (
        "你是重规划器。根据已执行任务的结果判断下一步：\n"
        f"目标：{state['goal']}\n"
        f"已完成：{[t['description'] + ' -> ' + t['result'] for t in done]}\n"
        f"未完成：{[t['description'] for t in pending]}\n"
        f"最近结果：{last['result'] if last else '无'}\n"
        "规则：如果最近结果已经包含后续任务需要的信息，或后续任务已没必要，"
        "选择 finish 或 rewrite；如果计划仍然合理，选择 continue。\n"
        "特别地：如果未完成任务里有“根据结果/根据分区/如果…则…”这类条件任务，"
        "而最近结果已经把条件确定下来，必须选择 rewrite，把条件任务改成具体任务，"
        "不能直接 continue 或 finish。\n"
        "rewrite 只在条件任务需要具体化时使用，最多一次；如果结果已经足够回答目标，"
        "选择 finish，不要为了总结再 rewrite。\n"
        "rewrite 时 new_tasks 只给出替换未完成任务所需的最少任务（通常 1~2 个），"
        "不要重复已完成的任务。\n"
        "rewrite 时必须在 new_tasks 里给出替换未完成任务的新列表。"
    )
    decision = structured(ReplanDecision, prompt)
    replans = state["replans"]

    if decision.action == "rewrite" and decision.new_tasks:
        # 已完成的保留，未完成的全部替换成新任务
        new_tasks = [
            {
                "id": len(done) + i + 1,
                "description": desc,
                "status": "pending",
                "result": "",
            }
            for i, desc in enumerate(decision.new_tasks)
        ]
        tasks = done + new_tasks
        replans += 1

    next_index = _next_pending(tasks)
    if decision.action == "finish" or next_index is None:
        # 结束时把还没执行的任务标成 skipped，避免看起来像还在执行
        for task in tasks:
            if task["status"] in ("pending", "in_progress"):
                task["status"] = "skipped"
        return {
            "tasks": tasks,
            "current_index": -1,
            "replans": replans,
            "decision_action": "finish",
            "final_answer": "",   # 由 finisher 根据任务结果统一总结
        }

    tasks[next_index]["status"] = "in_progress"
    return {
        "tasks": tasks,
        "current_index": next_index,
        "replans": replans,
        "decision_action": "continue",
    }


def finisher(state: State):
    """收尾：如果重规划器没给最终答案，就用已完成任务的结果总结一句。"""
    if state["final_answer"]:
        return {}
    lines = [
        f"任务{t['id']}（{t['status']}）：{t['description']} -> {t['result']}"
        for t in state["tasks"]
    ]
    answer = llm.invoke(
        [
            SystemMessage("你是总结助手，根据任务结果用中文回答用户目标，两句话以内。"),
            HumanMessage(f"目标：{state['goal']}\n任务结果：\n" + "\n".join(lines)),
        ]
    ).content
    return {"final_answer": answer}


def route(state: State):
    if state["decision_action"] == "finish":
        return "finisher"
    # 刚被 replanner 标成 in_progress 的任务要继续执行
    idx = state["current_index"]
    if 0 <= idx < len(state["tasks"]) and state["tasks"][idx]["status"] == "in_progress":
        return "executor"
    if _next_pending(state["tasks"]) is None:
        return "finisher"
    return "executor"


# ---------------- 建图 ----------------
builder = StateGraph(State)
builder.add_node("planner", planner)
builder.add_node("executor", executor)
builder.add_node("replanner", replanner)
builder.add_node("finisher", finisher)

builder.add_edge(START, "planner")
builder.add_edge("planner", "executor")
builder.add_edge("executor", "replanner")
builder.add_conditional_edges(
    "replanner", route, {"executor": "executor", "finisher": "finisher"}
)
builder.add_edge("finisher", END)

# 检查点：thread_id 隔离会话，也能看到每一步任务状态
graph = builder.compile(checkpointer=InMemorySaver())


# ---------------- 运行 ----------------
def initial_state(goal: str) -> State:
    return {
        "messages": [HumanMessage(content=goal)],
        "goal": goal,
        "tasks": [],
        "current_index": -1,
        "step": 0,
        "replans": 0,
        "decision_action": "continue",
        "final_answer": "",
    }


def show_tasks(tasks: list[dict]):
    for task in tasks:
        print(f"  任务{task['id']} [{task['status']}] {task['description']}")
        if task["result"]:
            print(f"      结果：{task['result'][:80]}")


def run(goal: str, thread_id: str = "demo-1"):
    config = {"configurable": {"thread_id": thread_id}, "recursion_limit": 20}
    print("=" * 70)
    print("目标：", goal)
    result = graph.invoke(initial_state(goal), config=config)
    print("\n任务列表：")
    show_tasks(result["tasks"])
    print(f"\n重写次数：{result['replans']}")
    print("最终回答：", result["final_answer"])
    return result


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="主从 Agent + 重写机制")
    parser.add_argument("goal", nargs="?", help="任务目标；不填则交互输入")
    parser.add_argument("--thread", default="demo-1", help="会话 thread_id")
    args = parser.parse_args()
    goal = args.goal or input("请输入任务目标：").strip()
    run(goal, args.thread)
