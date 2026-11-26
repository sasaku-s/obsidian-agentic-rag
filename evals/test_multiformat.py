"""
【多格式解析 + 导出专项评测脚本 evals/test_multiformat.py】
纯本地运行，全程使用 tempfile.TemporaryDirectory() 隔离，不污染真实 data/ 或 chroma_db/：
1. 测试 loaders.py：GBK .txt、多页中文 .pdf、空白扫描件 .pdf 告警、带标题与表格 .docx、.xlsx、.csv
2. 测试知识库增量同步防御：~$ 锁文件忽略、坏 PDF 容错计入 failed_files、删文件清块、doc_type 元数据
3. 测试 exporter.py：导出 .md / .docx / .pdf 后反向用 loaders 读回核对中文无乱码，校验路径穿越清洗与多租户隔离
4. 结果落盘至 evals/results/multiformat_<timestamp>.json
"""

import io
import json
import logging
import sys
import tempfile
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).parent.parent.resolve()
sys.path.insert(0, str(ROOT))

import chromadb
import fitz
import openpyxl
from docx import Document

import config
import exporter
import knowledge_base
import loaders


def _build_test_files(vault_dir: Path) -> None:
    # 1) GBK 编码 .txt
    (vault_dir / "old_gbk.txt").write_bytes(
        "施工现场安全规范：进入作业区必须佩戴安全帽与反光背心，严禁高空抛物。".encode("gb18030")
    )

    # 2) 两页中文 PDF（用 fitz.Story + 微软雅黑，保证真实中文内容）
    font_dir, font_file = exporter._find_cjk_font()
    archive = fitz.Archive(str(font_dir)) if font_dir else None
    font_face = f'@font-face {{ font-family: "CJK"; src: url("{font_file}"); }}' if font_file else ""
    css = f'{font_face} body {{ font-family: "CJK", sans-serif; font-size: 12pt; }}'
    story = fitz.Story(
        html="<h2>第一页内容</h2><p>宽带DOA估计与张量分解在阵列信号处理中用于波达方向定位。</p>"
        "<div style='page-break-before: always;'></div>"
        "<h2>第二页内容</h2><p>第二页关键词：CP分解与Tucker分解的工程对比。</p>",
        user_css=css,
        archive=archive,
    )
    writer = fitz.DocumentWriter(str(vault_dir / "signal_notes.pdf"))
    mediabox = fitz.paper_rect("a4")
    where = mediabox + (48, 48, -48, -48)
    more = True
    while more:
        dev = writer.begin_page(mediabox)
        more, _ = story.place(where)
        story.draw(dev)
        writer.end_page()
    writer.close()

    # 3) 空白扫描件 PDF（1 页空文本，触发 WARNING）
    blank_pdf = fitz.open()
    blank_pdf.new_page()
    blank_pdf.save(str(vault_dir / "scanned_blank.pdf"))
    blank_pdf.close()

    # 4) 带标题和嵌入表格的 .docx
    doc = Document()
    doc.add_heading("混合检索参数表", level=1)
    doc.add_paragraph("下面是检索流水线的关键超参数配置说明。")
    tbl = doc.add_table(rows=2, cols=2)
    tbl.cell(0, 0).text = "参数名"
    tbl.cell(0, 1).text = "默认值"
    tbl.cell(1, 0).text = "RERANK_CANDIDATES"
    tbl.cell(1, 1).text = "12"
    doc.save(str(vault_dir / "rag_params.docx"))

    # 5) .xlsx 表格
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = "材料台账"
    ws.append(["材料编号", "名称", "规格"])
    ws.append(["M-101", "镀锌钢管", "DN100"])
    ws.append(["M-102", "铜芯电缆", "YJV-4x95"])
    wb.save(str(vault_dir / "materials.xlsx"))

    # 6) .csv 表格
    (vault_dir / "devices.csv").write_text(
        "设备码,名称,位置\nD-01,激光测距仪,一号楼\nD-02,全站仪,二号楼\n",
        encoding="utf-8",
    )

    # 7) ~$ 临时锁文件（应被跳过）
    (vault_dir / "~$rag_params.docx").write_bytes(b"lock-file")

    # 8) 损坏的 PDF（应容错计入 failed_files，不拖垮其他文件）
    (vault_dir / "broken.pdf").write_bytes(b"not-a-valid-pdf-header")


def run_tests() -> dict:
    results = {"timestamp": datetime.now().isoformat(timespec="seconds"), "checks": [], "passed": 0, "failed": 0}

    def check(name: str, cond: bool, detail: str = ""):
        results["checks"].append({"name": name, "passed": bool(cond), "detail": detail})
        if cond:
            results["passed"] += 1
        else:
            results["failed"] += 1
        mark = "PASS" if cond else "FAIL"
        print(f"[{mark}] {name}" + (f" -> {detail}" if detail else ""))

    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        tmp_path = Path(tmp)
        vault_dir = tmp_path / "vault"
        upload_dir = tmp_path / "uploads"
        chroma_dir = tmp_path / "chroma"
        data_dir = tmp_path / "data"
        vault_dir.mkdir()
        upload_dir.mkdir()
        data_dir.mkdir()

        _build_test_files(vault_dir)

        # 捕获日志检验扫描件告警
        log_buf = io.StringIO()
        handler = logging.StreamHandler(log_buf)
        logger = logging.getLogger("rag_agent")
        logger.addHandler(handler)

        try:
            # --- 测试 loaders ---
            txt_secs = loaders.load_document(vault_dir / "old_gbk.txt")
            check("load_txt_gbk", bool(txt_secs) and "安全帽" in txt_secs[0]["text"], f"len={len(txt_secs)}")

            pdf_secs = loaders.load_document(vault_dir / "signal_notes.pdf")
            check(
                "load_pdf_pages",
                len(pdf_secs) == 2 and pdf_secs[0]["section"] == "第 1 页" and "宽带DOA" in pdf_secs[0]["text"],
                f"pages={len(pdf_secs)}",
            )

            blank_secs = loaders.load_document(vault_dir / "scanned_blank.pdf")
            check(
                "load_pdf_scanned_warning",
                blank_secs == [] and "pdf_possibly_scanned" in log_buf.getvalue(),
                "blank pdf warned",
            )

            docx_secs = loaders.load_document(vault_dir / "rag_params.docx")
            docx_all = "\n".join(s["text"] for s in docx_secs)
            check(
                "load_docx_heading_and_table",
                any(s["section"] == "混合检索参数表" for s in docx_secs) and "RERANK_CANDIDATES" in docx_all,
                f"sections={[s['section'] for s in docx_secs]}",
            )

            xlsx_secs = loaders.load_document(vault_dir / "materials.xlsx")
            check(
                "load_xlsx_headers",
                bool(xlsx_secs) and "材料编号: M-101" in xlsx_secs[0]["text"] and "材料台账" in xlsx_secs[0]["section"],
                xlsx_secs[0]["section"] if xlsx_secs else "empty",
            )

            csv_secs = loaders.load_document(vault_dir / "devices.csv")
            check(
                "load_csv_headers",
                bool(csv_secs) and "设备码: D-01" in csv_secs[0]["text"],
                csv_secs[0]["section"] if csv_secs else "empty",
            )

            # --- 测试 knowledge_base 多格式增量同步与隔离 ---
            orig_vault = knowledge_base.VAULT_DIR
            orig_upload = knowledge_base.UPLOAD_DIR
            orig_chroma = knowledge_base.CHROMA_DIR
            orig_cache = knowledge_base._BM25_CACHE
            try:
                knowledge_base.VAULT_DIR = vault_dir
                knowledge_base.UPLOAD_DIR = upload_dir
                knowledge_base.CHROMA_DIR = chroma_dir
                knowledge_base._get_chroma_client.cache_clear()
                knowledge_base._BM25_CACHE = None

                stats1 = knowledge_base.sync_obsidian_notes()
                check(
                    "sync_multiformat_and_fault_tolerance",
                    stats1["updated_files"] == 5 and stats1["failed_files"] == 1 and stats1["total_chunks"] >= 5,
                    str(stats1),
                )

                stats2 = knowledge_base.sync_obsidian_notes()
                check(
                    "sync_md5_skip_unchanged",
                    stats2["updated_files"] == 0 and stats2["skipped_files"] == 5,
                    str(stats2),
                )

                col = knowledge_base.get_notes_collection()
                metas = col.get(include=["metadatas"])["metadatas"]
                doc_types = {m.get("doc_type") for m in metas}
                sources = {m.get("source") for m in metas}
                check(
                    "sync_doc_type_and_skip_lockfile",
                    {".txt", ".pdf", ".docx", ".xlsx", ".csv"}.issubset(doc_types)
                    and "~$rag_params.docx" not in sources,
                    f"doc_types={sorted(doc_types)}",
                )

                (vault_dir / "devices.csv").unlink()
                stats3 = knowledge_base.sync_obsidian_notes()
                check("sync_delete_cleanup", stats3["deleted_files"] == 1, str(stats3))
            finally:
                knowledge_base.VAULT_DIR = orig_vault
                knowledge_base.UPLOAD_DIR = orig_upload
                knowledge_base.CHROMA_DIR = orig_chroma
                knowledge_base._get_chroma_client.cache_clear()
                knowledge_base._BM25_CACHE = orig_cache

            # --- 测试 exporter 多格式导出 + 反向读取无乱码 + 多租户隔离 ---
            orig_exp_data = exporter.DATA_DIR
            try:
                exporter.DATA_DIR = data_dir
                sample_md = (
                    "## 核心结论\n\n"
                    "- **混合检索**：BM25 与向量检索优势互补。\n\n"
                    "| 模块 | 作用 |\n| --- | --- |\n| loaders | 多格式输入 |\n| exporter | 多格式输出 |\n\n"
                    "```python\nprint('hello')\n```\n"
                )
                r_md = exporter.export_document("alice", "../../恶意:路径/讲义", sample_md, fmt="md")
                r_docx = exporter.export_document("alice", "RAG总结讲义", sample_md, fmt="docx")
                r_pdf = exporter.export_document("alice", "RAG总结讲义", sample_md, fmt="pdf")

                alice_files = exporter.list_exports("alice")
                bob_files = exporter.list_exports("bob")
                check(
                    "export_isolation_and_sanitize",
                    len(alice_files) == 3
                    and len(bob_files) == 0
                    and ".." not in r_md["filename"]
                    and "/" not in r_md["filename"],
                    f"alice={len(alice_files)}, bob={len(bob_files)}, md={r_md['filename']}",
                )

                # 反向用 loaders 读回刚导出的 docx 和 pdf，确认中文与表格内容无乱码
                docx_path = exporter.user_export_dir("alice") / r_docx["filename"]
                pdf_path = exporter.user_export_dir("alice") / r_pdf["filename"]
                back_docx = "\n".join(s["text"] for s in loaders.load_document(docx_path))
                back_pdf = "\n".join(s["text"] for s in loaders.load_document(pdf_path))
                check(
                    "export_docx_roundtrip_cjk",
                    "混合检索" in back_docx and "exporter" in back_docx,
                    f"chars={len(back_docx)}",
                )
                check(
                    "export_pdf_roundtrip_cjk",
                    "核心结论" in back_pdf and "混合检索" in back_pdf and "exporter" in back_pdf,
                    f"chars={len(back_pdf)}",
                )
            finally:
                exporter.DATA_DIR = orig_exp_data
        finally:
            logger.removeHandler(handler)

    results_dir = Path(__file__).parent / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    out_file = results_dir / f"multiformat_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
    out_file.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n汇总：{results['passed']}/{results['passed'] + results['failed']} 通过，报告已保存至 {out_file}")
    return results


if __name__ == "__main__":
    res = run_tests()
    sys.exit(0 if res["failed"] == 0 else 1)
