

import os
import re
import sqlite3
from pathlib import Path
from typing import Annotated, TypedDict

import sqlglot
from sqlglot import exp
from langchain_community.tools import QuerySQLDatabaseTool
from langchain_community.utilities import SQLDatabase
from langchain_ollama import ChatOllama
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages


# ---------------- 模型 ----------------
llm = ChatOllama(
    model="qwen3.5:4b",
    base_url="http://127.0.0.1:11434",
    temperature=0,
    reasoning=False,
)


def invoke_llm(prompt: str, retries: int = 2) -> str:
    """本机 CUDA 偶发初始化失败，重试即可。"""
    last = None
    for _ in range(retries + 1):
        try:
            return llm.invoke(prompt).content
        except Exception as e:  # noqa: BLE001
            last = e
    raise last


# ---------------- 演示数据库 ----------------
BASE_DIR = Path(__file__).resolve().parent
DB_PATH = BASE_DIR / "homework_demo.db"


def build_demo_db() -> None:
    if DB_PATH.exists():
        DB_PATH.unlink()
    conn = sqlite3.connect(DB_PATH)
    conn.executescript(
        """
        CREATE TABLE employees (
            emp_no INTEGER PRIMARY KEY,
            name TEXT,
            hire_date TEXT
        );
        CREATE TABLE departments (
            dept_no TEXT PRIMARY KEY,
            dept_name TEXT
        );
        CREATE TABLE salaries (
            emp_no INTEGER,
            salary INTEGER,
            from_date TEXT,
            to_date TEXT
        );
        CREATE TABLE dept_emp (
            emp_no INTEGER,
            dept_no TEXT,
            from_date TEXT,
            to_date TEXT
        );

        INSERT INTO departments VALUES
            ('d001','管理部'), ('d002','研发部'), ('d003','销售部');

        INSERT INTO employees VALUES
            (1001,'张伟','1985-03-01'),
            (1002,'王芳','1986-07-15'),
            (1003,'李娜','1987-01-20'),
            (1004,'刘强','1987-11-05'),
            (1005,'陈静','1988-05-10'),
            (1006,'杨洋','1989-09-23'),
            (1007,'赵敏','1990-02-14'),
            (1008,'黄磊','1985-12-09');

        INSERT INTO salaries VALUES
            (1001, 90000, '1985-03-01', '9999-01-01'),
            (1002, 75000, '1986-07-15', '9999-01-01'),
            (1003, 82000, '1987-01-20', '9999-01-01'),
            (1004, 68000, '1987-11-05', '9999-01-01'),
            (1005, 95000, '1988-05-10', '9999-01-01'),
            (1006, 71000, '1989-09-23', '9999-01-01'),
            (1007, 88000, '1990-02-14', '9999-01-01'),
            (1008, 79000, '1985-12-09', '9999-01-01');

        INSERT INTO dept_emp VALUES
            (1001,'d001','1985-03-01','9999-01-01'),
            (1002,'d002','1986-07-15','9999-01-01'),
            (1003,'d002','1987-01-20','9999-01-01'),
            (1004,'d003','1987-11-05','9999-01-01'),
            (1005,'d002','1988-05-10','9999-01-01'),
            (1006,'d003','1989-09-23','9999-01-01'),
            (1007,'d001','1990-02-14','9999-01-01'),
            (1008,'d002','1985-12-09','9999-01-01');
        """
    )
    conn.commit()
    conn.close()


build_demo_db()

DB_URI = os.getenv("SQL_DB_URI", f"sqlite:///{DB_PATH.as_posix()}")
db = SQLDatabase.from_uri(DB_URI)
query_tool = QuerySQLDatabaseTool(db=db)

ALL_TABLES = set(db.get_usable_table_names())

# 权限演示：1~3 只能查员工表；4~7 可以查全部；admin 全部
PERMISSIONS = {
    "1": {"employees"},
    "2": {"employees"},
    "3": {"employees"},
    "4": ALL_TABLES,
    "5": ALL_TABLES,
    "6": ALL_TABLES,
    "7": ALL_TABLES,
    "admin": ALL_TABLES,
}

FORBIDDEN = re.compile(
    r"\b(insert|update|delete|drop|alter|create|truncate|replace|grant|revoke|"
    r"attach|detach|pragma|vacuum|exec|execute)\b",
    re.IGNORECASE,
)

MAX_RETRY = 3


# ---------------- 状态 ----------------
class State(TypedDict):
    messages: Annotated[list, add_messages]
    question: str
    user_id: str
    allowed_tables: list[str]
    schema: str
    sql: str
    error: str
    validation_error: str
    result_error: str
    result_text: str
    retry_count: int
    trace: list[str]
    answer: str


def add_trace(state: State, name: str) -> list[str]:
    return state.get("trace", []) + [name]


# ---------------- 工具函数 ----------------
def infer_tables(question: str) -> set[str]:
    q = question.lower()
    tables: set[str] = set()
    if any(k in q for k in ("薪资", "工资", "薪水", "salary")):
        tables.update({"salaries", "employees"})
    # “研发部/管理部/销售部”里没有“部门”两个字，也要能识别出要查部门表
    if any(k in q for k in ("部门", "管理部", "研发部", "销售部", "department")):
        tables.update({"departments", "dept_emp", "employees"})
    if any(k in q for k in ("员工", "入职", "姓名", "employee")):
        tables.add("employees")
    return tables or {"employees"}


def build_schema(tables: set[str]) -> str:
    return db.get_table_info(table_names=sorted(tables))


def clean_sql(text: str) -> str:
    text = text.strip()
    text = re.sub(r"^```(?:sql)?\s*", "", text, flags=re.IGNORECASE)
    text = re.sub(r"\s*```$", "", text)
    text = text.split(";")[0].strip()
    return text


def validate_sql(sql: str, allowed_tables: set[str]) -> str | None:
    """多层 SQL 校验：单条、SELECT、禁写、表权限、sqlglot 语法。"""
    if not sql:
        return "没有生成 SQL"
    if ";" in sql:
        return "不允许多条语句"
    if "--" in sql or "/*" in sql:
        return "不允许注释"
    m = FORBIDDEN.search(sql)
    if m:
        return f"包含禁止的操作：{m.group(1).upper()}"

    try:
        statements = sqlglot.parse(sql, read="sqlite")
    except sqlglot.errors.ParseError as e:
        return f"SQL 语法错误：{e}"

    if len(statements) != 1:
        return "只允许一条 SQL 语句"
    tree = statements[0]
    if not isinstance(tree, (exp.Select, exp.Union)):
        return "只允许 SELECT 查询"

    tables = {t.name.lower() for t in tree.find_all(exp.Table) if t.name}
    for table in tables:
        if table not in allowed_tables:
            return f"无权限访问表：{table}"

    return None


def limit_sql(sql: str) -> str:
    if re.search(r"\blimit\s+\d+", sql, re.IGNORECASE):
        return sql
    return sql.rstrip() + " LIMIT 10"


# ---------------- 节点 ----------------
def intent_permission(state: State):
    """图：用户问题 -> 意图/权限校验"""
    trace = add_trace(state, "意图/权限校验")
    question = state["question"]
    user_id = state.get("user_id", "1")
    allowed = PERMISSIONS.get(user_id, set())

    if any(k in question for k in ("删除", "修改", "更新", "插入", "清空", "drop", "delete")):
        return {"trace": trace, "error": "意图校验失败：只允许查询，不允许增删改"}

    need = infer_tables(question)
    denied = need - allowed
    if denied:
        return {
            "trace": trace,
            "error": f"权限校验失败：用户 {user_id} 无权访问表 {sorted(denied)}",
        }

    return {
        "trace": trace,
        "allowed_tables": sorted(need),
        "schema": build_schema(need),
        "error": "",
    }


def schema_retrieval(state: State):
    """图：Schema 检索"""
    trace = add_trace(state, "Schema 检索")
    tables = set(state.get("allowed_tables") or infer_tables(state["question"]))
    return {"trace": trace, "schema": build_schema(tables)}


def sql_generation(state: State):
    """图：SQL 生成"""
    trace = add_trace(state, "SQL 生成")

    last_error = (
        state.get("validation_error")
        or state.get("result_error")
        or state.get("error")
        or ""
    )
    retry_info = ""
    if last_error and state.get("retry_count", 0) > 0:
        retry_info = (
            f"\n这是第 {state['retry_count'] + 1} 次尝试。"
            f"上次错误：{last_error}\n请修正后再生成。\n"
        )

    prompt = f"""你是一名 SQLite 专家。根据表结构生成一条查询语句。

规则：
- 只能生成 SELECT 查询，禁止 INSERT/UPDATE/DELETE/DROP/ALTER/CREATE
- 只能使用下面提供的表和字段
- 问题要求哪些列就 SELECT 哪些列
- 多表查询必须 JOIN，并给表起别名
- 最多返回 10 条
- 只输出 SQL 本身，不要解释，不要 markdown 代码块
- SQLite 日期函数用 strftime，例如 strftime('%Y', hire_date)

表关系：
- dept_emp.dept_no = departments.dept_no
- dept_emp.emp_no = employees.emp_no
- salaries.emp_no = employees.emp_no
- 注意：dept_emp 没有 dept_name，部门名只在 departments 表

常见示例：
统计各部门员工数量：
SELECT d.dept_name, COUNT(*) AS emp_count
FROM departments d JOIN dept_emp de ON d.dept_no = de.dept_no
GROUP BY d.dept_name LIMIT 10;
{retry_info}
表结构：
{state['schema']}

问题：{state['question']}
SQL："""

    sql = clean_sql(invoke_llm(prompt))
    return {"trace": trace, "sql": sql, "validation_error": "", "result_error": ""}


def multi_layer_sql_validation(state: State):
    """图：多层 SQL 校验"""
    trace = add_trace(state, "多层 SQL 校验")
    sql = state.get("sql", "")
    allowed = set(state.get("allowed_tables") or [])
    error = validate_sql(sql, allowed)
    if error:
        return {"trace": trace, "validation_error": error}
    return {"trace": trace, "sql": limit_sql(sql), "validation_error": ""}


def sql_failure(state: State):
    """图：失败（多层 SQL 校验失败后的分支）"""
    trace = add_trace(state, "失败")
    return {
        "trace": trace,
        "retry_count": state.get("retry_count", 0) + 1,
    }


def explain_execute(state: State):
    """图：EXPLAIN + 执行"""
    trace = add_trace(state, "EXPLAIN + 执行")
    sql = state.get("sql", "")

    # 第一层：EXPLAIN 先看执行计划，能提前发现语法/对象问题
    try:
        db.run(f"EXPLAIN {sql}")
    except Exception as e:  # noqa: BLE001
        return {"trace": trace, "error": f"EXPLAIN 失败：{e}"}

    # 第二层：真正执行
    try:
        result_text = query_tool.invoke(sql)
        if re.search(r"\bError\b|OperationalError|no such column|syntax error", result_text, re.I):
            return {"trace": trace, "error": result_text}
        return {"trace": trace, "result_text": result_text, "error": ""}
    except Exception as e:  # noqa: BLE001
        return {"trace": trace, "error": f"执行失败：{e}"}


def result_validation(state: State):
    """图：结果校验"""
    trace = add_trace(state, "结果校验")
    if state.get("error"):
        return {"trace": trace, "result_error": state["error"]}
    if not (state.get("result_text") or "").strip():
        return {"trace": trace, "result_error": "查询结果为空"}
    return {"trace": trace, "result_error": ""}


def empty_error(state: State):
    """图：空/异常（结果校验失败后的分支）"""
    trace = add_trace(state, "空/异常")
    return {
        "trace": trace,
        "retry_count": state.get("retry_count", 0) + 1,
    }


def natural_language_answer(state: State):
    """图：自然语言回答"""
    trace = add_trace(state, "自然语言回答")
    result_text = (state.get("result_text") or "").strip()
    if not result_text:
        return {"trace": trace, "answer": "查询结果为空。"}

    prompt = f"""根据查询结果回答用户问题，用中文一句话，不要编造结果之外的信息。

问题：{state['question']}
SQL：{state['sql']}
查询结果：
{result_text}
回答："""
    answer = invoke_llm(prompt).strip()
    return {"trace": trace, "answer": answer or "查询完成，但未能生成自然语言回答。"}


# ---------------- 路由（对应图上的箭头） ----------------
def route_intent(state: State):
    return END if state.get("error") else "schema_retrieval"


def route_validation(state: State):
    return "sql_failure" if state.get("validation_error") else "explain_execute"


def route_result(state: State):
    return "empty_error" if state.get("result_error") else "natural_language_answer"


def route_retry(state: State):
    return "sql_generation" if state.get("retry_count", 0) < MAX_RETRY else END


# ---------------- 建图 ----------------
builder = StateGraph(State)
builder.add_node("intent_permission", intent_permission)
builder.add_node("schema_retrieval", schema_retrieval)
builder.add_node("sql_generation", sql_generation)
builder.add_node("multi_layer_sql_validation", multi_layer_sql_validation)
builder.add_node("sql_failure", sql_failure)
builder.add_node("explain_execute", explain_execute)
builder.add_node("result_validation", result_validation)
builder.add_node("empty_error", empty_error)
builder.add_node("natural_language_answer", natural_language_answer)

builder.add_edge(START, "intent_permission")
builder.add_conditional_edges(
    "intent_permission", route_intent, {"schema_retrieval": "schema_retrieval", END: END}
)
builder.add_edge("schema_retrieval", "sql_generation")
builder.add_edge("sql_generation", "multi_layer_sql_validation")
builder.add_conditional_edges(
    "multi_layer_sql_validation",
    route_validation,
    {"explain_execute": "explain_execute", "sql_failure": "sql_failure"},
)
builder.add_conditional_edges(
    "sql_failure", route_retry, {"sql_generation": "sql_generation", END: END}
)
builder.add_edge("explain_execute", "result_validation")
builder.add_conditional_edges(
    "result_validation",
    route_result,
    {"natural_language_answer": "natural_language_answer", "empty_error": "empty_error"},
)
builder.add_conditional_edges(
    "empty_error", route_retry, {"sql_generation": "sql_generation", END: END}
)
builder.add_edge("natural_language_answer", END)

graph = builder.compile()


# ---------------- 入口 ----------------
def run(question: str, user_id: str = "1"):
    print("=" * 70)
    print(f"用户 {user_id}：{question}")

    result = graph.invoke(
        {
            "messages": [],
            "question": question,
            "user_id": user_id,
            "allowed_tables": [],
            "schema": "",
            "sql": "",
            "error": "",
            "validation_error": "",
            "result_error": "",
            "result_text": "",
            "retry_count": 0,
            "trace": ["用户问题"],
            "answer": "",
        }
    )

    print("执行路径：", " → ".join(result.get("trace", [])))
    # 三种失败原因：意图/权限或执行报错（error）、SQL 校验失败（validation_error）、结果为空或异常（result_error）
    final_error = (
        result.get("error") or result.get("validation_error") or result.get("result_error")
    )
    if result.get("sql"):
        print("SQL：", result["sql"])
    if final_error:
        print("最终错误：", final_error)
    else:
        print("结果：", result.get("result_text"))
        print("回答：", result.get("answer"))
    print("重试次数：", result.get("retry_count"))
    return result


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="LangGraph SQL 查询工具")
    parser.add_argument("question", nargs="?", help="要查询的问题；不填则交互输入")
    parser.add_argument("--user", default=None, help="用户 ID；不填则交互输入，默认 1")
    args = parser.parse_args()
    question = args.question or input("请输入要查询的问题：").strip()
    user = args.user or input("请输入用户 ID（默认 1）：").strip() or "1"
    run(question, user)
