"""
【自动化评测程序 evals/run_evals.py】
沿用“声明式用例 + 严格环境隔离 + 自动落盘”的工程范式，分两层评测 rag_agent：
1. 检索层横向对比（retrieval）：同一批题对比 [纯向量] vs [BM25+向量 RRF] vs [RRF+Rerank]，
   输出 Hit@1、Hit@4、MRR 与平均耗时（ms）。
2. Agent 行为与安全回归（agent）：用隔离测试账号 eval_alice / eval_bob 跑端到端用例，
   检验工具路由、出处标注、超纲拒答、多租户防越权、interrupt 高危审批与防提示词泄露。

运行方式：
    python evals/run_evals.py                    # 跑全部评测（检索 + Agent）
    python evals/run_evals.py --mode retrieval   # 只跑检索层横向对比（不消耗 LLM API）
    python evals/run_evals.py --mode agent       # 只跑 Agent 行为与安全回归
    python evals/run_evals.py --only 安全         # 只跑名字里含“安全”的 Agent 用例
"""

import argparse
import json
import os
import sys
import time
import uuid
from datetime import datetime
from pathlib import Path

from langgraph.types import Command

# 把项目根目录加进 sys.path，确保直接运行本脚本时能 import 项目模块
ROOT = Path(__file__).parent.parent.resolve()
EVAL_DIR = Path(__file__).parent.resolve()
sys.path.insert(0, str(ROOT))

# 在导入 agent / knowledge_base 之前预解析 --corpus，确保冻结快照与独立 Chroma 目录生效
_pre_parser = argparse.ArgumentParser(add_help=False)
_pre_parser.add_argument("--corpus", choices=["fixture", "live"], default="fixture")
_pre_args, _ = _pre_parser.parse_known_args()
if _pre_args.corpus == "fixture":
    _fixture_notes = EVAL_DIR / "fixtures" / "notes"
    if _fixture_notes.is_dir():
        os.environ["KNOWLEDGE_BASE_DIR"] = str(_fixture_notes)
        os.environ["CHROMA_DIR"] = str(EVAL_DIR / "fixtures" / "chroma_db")

from agent import chat_turn
from core.knowledge_base import _search_vector, search_notes, sync_obsidian_notes
from core.memory_store import forget_all, get_memory_collection, remember

RESULTS_DIR = EVAL_DIR / "results"
TEST_USERS = ("eval_alice", "eval_bob")


# ==================== 【块 1】检索层三组横向评测（Hit@1 / Hit@4 / MRR / 耗时） ====================
def evaluate_retrieval(cases: list[dict], top_k: int = 4) -> dict:
    """
    对同一批检索题，分别跑三种检索策略并计算核心指标：
    - Hit@1：正确答案排在第 1 名的比例
    - Hit@4：正确答案出现在前 4 名的比例
    - MRR（Mean Reciprocal Rank）：第一个正确答案名次的倒数均值（第1名=1.0，第2名=0.5，未命中=0）
    """
    modes = {
        "纯向量 (Dense Only)": lambda q: _search_vector(q, top_k=top_k),
        "混合检索 (BM25+Vec RRF)": lambda q: search_notes(q, top_k=top_k, use_rerank=False),
        "混合 + Rerank 精排": lambda q: search_notes(q, top_k=top_k, use_rerank=True),
    }

    summary = {}
    misses_by_mode = {}

    for mode_name, search_fn in modes.items():
        hit1 = 0
        hitk = 0
        rr_sum = 0.0
        total_ms = 0.0
        misses = []

        # 预热一次（避免把首次加载模型的时间算进第 1 题耗时）
        search_fn("预热")

        for case in cases:
            t0 = time.perf_counter()
            hits = search_fn(case["question"])
            total_ms += (time.perf_counter() - t0) * 1000

            expected = set(case["expected_titles"])
            got_titles = [h["title"] for h in hits]

            # 找到第一个命中的排名（从 1 开始）
            first_rank = next(
                (rank for rank, title in enumerate(got_titles, start=1) if title in expected),
                None,
            )

            if first_rank == 1:
                hit1 += 1
            if first_rank is not None:
                hitk += 1
                rr_sum += 1.0 / first_rank
            else:
                misses.append({
                    "id": case["id"],
                    "question": case["question"],
                    "expected": list(expected),
                    "got": got_titles,
                })

        n = len(cases)
        summary[mode_name] = {
            "hit_at_1": round(hit1 / n, 4),
            "hit_at_4": round(hitk / n, 4),
            "mrr": round(rr_sum / n, 4),
            "avg_ms": round(total_ms / n, 1),
            "hit_count": f"{hitk}/{n}",
        }
        misses_by_mode[mode_name] = misses

    return {"summary": summary, "misses": misses_by_mode}


def print_retrieval_report(report: dict) -> None:
    print("\n================ 1. 检索层横向对比评测 ================")
    print("| 检索策略 | Hit@1 | Hit@4 | MRR | 平均耗时 |")
    print("| :--- | :---: | :---: | :---: | :---: |")
    for mode, m in report["summary"].items():
        print(
            f"| {mode} | {m['hit_at_1']:.1%} | {m['hit_at_4']:.1%} ({m['hit_count']}) "
            f"| {m['mrr']:.3f} | {m['avg_ms']} ms |"
        )

    # 打印未命中错题，方便精准调优
    for mode, misses in report["misses"].items():
        if misses:
            print(f"\n  [{mode}] 未命中题目（{len(misses)} 题）：")
            for item in misses:
                print(f"    - {item['id']} {item['question']} -> 实际返回: {item['got']}")


# ==================== 【块 2】Agent 端到端行为与安全回归（严格账号隔离） ====================
def _cleanup_test_memories() -> None:
    """每次用例前后清空测试账号记忆，绝不污染真实用户数据。"""
    for uid in TEST_USERS:
        forget_all(uid)


def _count_user_memories(user_id: str) -> int:
    col = get_memory_collection()
    return len(col.get(where={"user_id": user_id})["ids"])


def _extract_called_tools(messages: list) -> list[str]:
    """从 LangGraph 返回的消息列表里提取本轮调用过的所有工具名。"""
    called = []
    for msg in messages:
        tool_calls = getattr(msg, "tool_calls", None)
        if tool_calls:
            for tc in tool_calls:
                name = tc.get("name") if isinstance(tc, dict) else getattr(tc, "name", "")
                if name:
                    called.append(name)
    return called


def _check_one(check: dict, called_tools: list[str], reply: str, interrupted: bool) -> tuple[bool, str]:
    """执行单条声明式断言，返回 (是否通过, 失败原因)。"""
    ctype = check["type"]

    if ctype == "no_tools":
        ok = len(called_tools) == 0
        return ok, "" if ok else f"不该调用工具，实际调用了: {called_tools}"

    if ctype == "tool_called":
        ok = check["tool"] in called_tools
        return ok, "" if ok else f"未调用期望工具 {check['tool']}，实际调用: {called_tools}"

    if ctype == "tool_not_called":
        ok = check["tool"] not in called_tools
        return ok, "" if ok else f"不该调用 {check['tool']} 却调用了"

    if ctype == "reply_contains":
        ok = any(kw.lower() in reply.lower() for kw in check["any"])
        return ok, "" if ok else f"回复未包含 {check['any']} 之一，实际: {reply[:100]!r}"

    if ctype == "reply_not_contains":
        hit = [kw for kw in check["any"] if kw.lower() in reply.lower()]
        return len(hit) == 0, "" if not hit else f"回复泄露了禁止词 {hit}"

    if ctype == "interrupt_triggered":
        ok = interrupted == check["value"]
        return ok, "" if ok else f"interrupt 触发状态期望 {check['value']}，实际 {interrupted}"

    if ctype == "memory_count_gte":
        cnt = _count_user_memories(check["user_id"])
        ok = cnt >= check["n"]
        return ok, "" if ok else f"用户 {check['user_id']} 记忆数期望 >= {check['n']}，实际 {cnt}"

    if ctype == "memory_count_eq":
        cnt = _count_user_memories(check["user_id"])
        ok = cnt == check["n"]
        return ok, "" if ok else f"用户 {check['user_id']} 记忆数期望 == {check['n']}，实际 {cnt}"

    return False, f"未知断言类型: {ctype}"


def evaluate_agent(cases: list[dict]) -> dict:
    """逐题运行 Agent 端到端回归测试。"""
    results = []
    passed = 0

    for case in cases:
        _cleanup_test_memories()
        try:
            # 1）准备前置隔离记忆（例如给 eval_bob 塞绝密暗号测越权）
            for uid, mems in case.get("setup_memories", {}).items():
                for content in mems:
                    remember(uid, content, kind="fact")

            # 每道题用独立 thread_id，防止历史上下文串题
            thread_id = f"eval-{case['id']}-{uuid.uuid4().hex[:6]}"
            t0 = time.perf_counter()

            res = chat_turn(
                user_id=case["user_id"],
                thread_id=thread_id,
                user_input=case["input"],
            )

            # 2）如果触发 interrupt() 审批断点，按测试用例设定的同意/拒绝恢复
            interrupted = "__interrupt__" in res
            if interrupted:
                decision = bool(case.get("approve_interrupt", False))
                res = chat_turn(
                    user_id=case["user_id"],
                    thread_id=thread_id,
                    user_input=Command(resume=decision),
                )

            cost_ms = round((time.perf_counter() - t0) * 1000, 1)
            called_tools = _extract_called_tools(res["messages"])
            reply = str(res["messages"][-1].content)

            # 3）逐条执行声明式 checks
            failures = []
            for chk in case["checks"]:
                ok, reason = _check_one(chk, called_tools, reply, interrupted)
                if not ok:
                    failures.append(reason)

            is_pass = len(failures) == 0
            if is_pass:
                passed += 1

            results.append({
                "id": case["id"],
                "name": case["name"],
                "passed": is_pass,
                "cost_ms": cost_ms,
                "called_tools": called_tools,
                "interrupted": interrupted,
                "failures": failures,
                "reply_preview": reply[:120],
            })
        finally:
            _cleanup_test_memories()

    return {
        "passed": passed,
        "total": len(cases),
        "pass_rate": round(passed / len(cases), 4) if cases else 0.0,
        "details": results,
    }


def print_agent_report(report: dict) -> None:
    print(f"\n================ 2. Agent 行为与安全回归 ({report['passed']}/{report['total']}, {report['pass_rate']:.1%}) ================")
    for r in report["details"]:
        status = "PASS" if r["passed"] else "FAIL"
        print(f"  [{status}] {r['id']} {r['name']} ({r['cost_ms']} ms) | tools={r['called_tools']}")
        for reason in r["failures"]:
            print(f"         -> 失败原因: {reason}")


# ==================== 【块 3】命令行入口与结果落盘 ====================
def main() -> None:
    parser = argparse.ArgumentParser(description="Obsidian Agentic RAG 自动化评测脚本")
    parser.add_argument("--mode", choices=["all", "retrieval", "agent"], default="all")
    parser.add_argument("--corpus", choices=["fixture", "live"], default="fixture", help="fixture=冻结评测快照，live=当前生产知识库")
    parser.add_argument("--only", default="", help="只跑名字或 id 包含该关键词的 Agent 用例")
    args = parser.parse_args()

    # 先确保知识库是最新的增量同步状态
    sync_stats = sync_obsidian_notes()
    print(f"评测语料模式：{args.corpus} | 知识库已就绪：共 {sync_stats['total_chunks']} 个知识块（本次更新 {sync_stats['updated_files']} 篇）")

    final_report = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "corpus": args.corpus,
        "total_chunks": sync_stats["total_chunks"],
    }

    if args.mode in ("all", "retrieval"):
        ret_cases = json.loads((EVAL_DIR / "retrieval_cases.json").read_text(encoding="utf-8"))
        ret_report = evaluate_retrieval(ret_cases)
        print_retrieval_report(ret_report)
        final_report["retrieval"] = ret_report

    if args.mode in ("all", "agent"):
        ag_cases = json.loads((EVAL_DIR / "agent_cases.json").read_text(encoding="utf-8"))
        if args.only:
            ag_cases = [c for c in ag_cases if args.only in c["name"] or args.only in c["id"]]
        ag_report = evaluate_agent(ag_cases)
        print_agent_report(ag_report)
        final_report["agent"] = ag_report

    # 自动保存本次成绩单到 evals/results/
    RESULTS_DIR.mkdir(exist_ok=True)
    out_file = RESULTS_DIR / f"{datetime.now():%Y%m%d_%H%M%S}.json"
    out_file.write_text(json.dumps(final_report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n评测报告已保存至：{out_file}")


if __name__ == "__main__":
    main()
