"""
【模块 6：命令行交互入口 main.py】
把知识库增量同步、多轮对话循环、用户切换演示、以及高危操作人工审批串起来。

运行方式：
    python main.py
"""

from langgraph.types import Command

from agent import chat_turn
from knowledge_base import sync_obsidian_notes


# ==================== 【块 1】启动时自动增量同步 Obsidian 笔记 ====================
def startup_sync() -> None:
    print("正在检查并增量同步 Obsidian 笔记到 Chroma 向量库...")
    stats = sync_obsidian_notes()
    print(
        f"同步完成！新增/更新 {stats['updated_files']} 篇，"
        f"跳过未改动 {stats['skipped_files']} 篇，"
        f"清理已删除 {stats['deleted_files']} 篇，"
        f"当前库内共 {stats['total_chunks']} 个知识块。\n"
    )


# ==================== 【块 2】主交互循环（支持切换用户与人工审批） ====================
def run_cli() -> None:
    startup_sync()

    user_id = "alice"
    thread_id = f"session-{user_id}"

    print("=" * 60)
    print("Obsidian RAG + 长期记忆 Agent（LangGraph + Chroma）已启动")
    print(f"当前登录用户：{user_id}（会话：{thread_id}）")
    print("快捷命令：/user <名字> 切换用户演示隔离 | /sync 重新同步笔记 | /quit 退出")
    print("=" * 60)

    while True:
        try:
            text = input(f"\n[{user_id}] 你: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n再见！")
            break

        if not text:
            continue
        if text == "/quit":
            print("再见！")
            break
        if text == "/sync":
            startup_sync()
            continue
        if text.startswith("/user "):
            new_user = text.split(maxsplit=1)[1].strip()
            if new_user:
                user_id = new_user
                thread_id = f"session-{user_id}"
                print(f"已切换当前用户为：{user_id}（会话：{thread_id}）")
            continue

        # 1）发送用户输入给 LangGraph
        res = chat_turn(user_id=user_id, thread_id=thread_id, user_input=text)

        # 2）检查是不是触发了高危操作暂停（interrupt）
        while "__interrupt__" in res:
            info = res["__interrupt__"][0].value
            print(f"\n【系统暂停等待审批】{info['message']}")
            approved = input("请输入 y 确认执行，其他键取消: ").strip().lower() == "y"
            # 把审批结果包进 Command(resume=...) 传回图，从暂停的那一行恢复执行
            res = chat_turn(
                user_id=user_id,
                thread_id=thread_id,
                user_input=Command(resume=approved),
            )

        # 3）打印最终回复
        print(f"\nAI: {res['messages'][-1].content}")


if __name__ == "__main__":
    run_cli()
