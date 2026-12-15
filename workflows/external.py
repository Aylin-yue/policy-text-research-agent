# -*- coding: utf-8 -*-
"""外部统计数据导入、清洗、主键检查与面板融合。"""
from pathlib import Path
import pandas as pd

from workflows.ingest import normalize_region

KEY_COLS = ["province", "year"]


def _read_table(path: Path):
    suffix = path.suffix.lower()
    if suffix == ".csv":
        last_err = None
        for enc in ("utf-8-sig", "utf-8", "gb18030"):
            try:
                return pd.read_csv(path, encoding=enc)
            except Exception as e:
                last_err = e
        raise last_err
    if suffix in (".xlsx", ".xls"):
        return pd.read_excel(path)
    raise ValueError(f"不支持的格式：{suffix}")


def run_external_merge(protocol, project_root):
    root = Path(project_root).resolve()
    processed_dir = root / protocol["outputs"]["processed_dir"]
    outputs_dir = root / protocol["outputs"]["outputs_dir"]
    ext_dir = root / protocol["external_data"]["dir"]
    panel_path = processed_dir / "province_year_attention.csv"
    ready_path = processed_dir / "analysis_ready_panel.csv"
    warnings, errors = [], []

    if not panel_path.exists():
        return {"status": "error", "inputs": [str(ext_dir)], "outputs": [],
                "warnings": [], "errors": ["未找到 province_year_attention.csv，请先生产研究数据"],
                "can_continue": False}

    files = []
    if ext_dir.is_dir():
        for pat in protocol["external_data"].get("file_patterns", ["*.csv", "*.xlsx"]):
            files.extend(ext_dir.glob(pat))
    files = sorted(p for p in set(files) if p.is_file())

    report_path = outputs_dir / "external_merge_report.md"
    outputs_dir.mkdir(parents=True, exist_ok=True)

    if not files:
        if ready_path.exists():
            ready_path.unlink()
        try:
            ext_display = ext_dir.resolve().relative_to(root).as_posix()
        except ValueError:
            ext_display = ext_dir.name
        report_path.write_text(
            "# 外部统计数据融合报告\n\n"
            "- 状态：**等待外部数据**\n"
            f"- 目录：`{ext_display}`\n"
            "- 未找到 csv/xlsx 文件；未使用任何伪造数据。\n"
            "- 请提供至少包含 `province`、`year` 两列的表格；可参考 `data/external/README.md`。\n"
            "- 文本数据生产、描述统计、原文证据与导出不受影响；预设面板模型会保持等待状态。\n",
            encoding="utf-8")
        return {"status": "waiting_data", "inputs": [str(ext_dir)],
                "outputs": [str(report_path)],
                "warnings": ["外部统计数据未提供（data/external 目录无 csv/xlsx）；跳过融合与预设面板模型"],
                "errors": [], "can_continue": True,
                "counts": {"files": 0, "matched": 0, "external_rows": 0}}

    cleaned_frames = []
    file_notes = []
    for fp in files:
        try:
            df = _read_table(fp)
        except Exception as e:
            errors.append(f"读取失败：{fp.name} ({type(e).__name__}: {e})")
            continue
        df.columns = [str(c).strip().lower() for c in df.columns]
        missing_cols = [c for c in KEY_COLS if c not in df.columns]
        if missing_cols:
            warnings.append(f"{fp.name} 缺少必需列 {missing_cols}，已跳过")
            continue
        df = df.copy()
        df["province_raw"] = df["province"]
        df["province"] = df["province"].map(normalize_region)
        df["year"] = pd.to_numeric(df["year"], errors="coerce")
        bad_region = df["province"].isna()
        bad_year = df["year"].isna()
        if bad_region.any() or bad_year.any():
            warnings.append(f"{fp.name}：地区无法识别 {int(bad_region.sum())} 行，年份无法识别 {int(bad_year.sum())} 行，已剔除")
        df = df[~bad_region & ~bad_year].copy()
        df["year"] = df["year"].astype(int)
        dups = df.duplicated(subset=KEY_COLS, keep="first")
        if dups.any():
            warnings.append(f"{fp.name}：发现 {int(dups.sum())} 条 province-year 重复记录，保留首条")
        df = df[~dups].copy()
        df = df.drop(columns=["province_raw"])
        cleaned_frames.append(df)
        file_notes.append((fp.name, len(df)))

    if not cleaned_frames:
        errors.append("没有可用的外部统计表")
        status = "error" if errors else "waiting_data"
        report_path.write_text("# 外部统计数据融合报告\n\n- 状态：未能读取有效外部数据\n- "
                               + "；".join(warnings + errors) + "\n", encoding="utf-8")
        return {"status": status, "inputs": [str(p) for p in files], "outputs": [str(report_path)],
                "warnings": warnings, "errors": errors, "can_continue": True,
                "counts": {"files": len(files), "matched": 0, "external_rows": 0}}

    ext = None
    for df in cleaned_frames:
        if ext is None:
            ext = df
        else:
            ext = ext.merge(df, on=KEY_COLS, how="outer", suffixes=("", "_dup"))
    ext = ext.sort_values(KEY_COLS, kind="mergesort").reset_index(drop=True)

    panel = pd.read_csv(panel_path)
    panel["year"] = panel["year"].astype(int)
    merged = panel.merge(ext, on=KEY_COLS, how="left", indicator=True)
    unmatched_ext = ext.merge(panel[KEY_COLS], on=KEY_COLS, how="left", indicator=True)
    unmatched_ext = unmatched_ext[unmatched_ext["_merge"] == "left_only"].drop(columns=["_merge"])
    attention_without_ext = merged[merged["_merge"] == "left_only"][KEY_COLS].copy()
    merged = merged.drop(columns=["_merge"])
    matched_rows = int(len(merged) - len(attention_without_ext))

    ext_clean_path = processed_dir / "external_panel_clean.csv"
    ext.to_csv(ext_clean_path, index=False, encoding="utf-8-sig")
    merged.to_csv(ready_path, index=False, encoding="utf-8-sig")
    if len(unmatched_ext):
        unmatched_ext.to_csv(outputs_dir / "external_unmatched.csv", index=False, encoding="utf-8-sig")

    var_profile = []
    for c in [c for c in ext.columns if c not in KEY_COLS and not c.endswith("_dup")]:
        s = ext[c]
        var_profile.append({
            "variable": c, "dtype": str(s.dtype), "non_null": int(s.notna().sum()),
            "missing_rate": round(float(s.isna().mean()), 4),
            "min": None if not pd.api.types.is_numeric_dtype(s) or s.notna().sum() == 0 else float(s.min()),
            "max": None if not pd.api.types.is_numeric_dtype(s) or s.notna().sum() == 0 else float(s.max()),
        })
    prof_df = pd.DataFrame(var_profile) if var_profile else pd.DataFrame(columns=["variable", "dtype", "non_null", "missing_rate", "min", "max"])
    prof_df.to_csv(outputs_dir / "external_variable_profile.csv", index=False, encoding="utf-8-sig")

    lines = [
        "# 外部统计数据融合报告", "",
        f"- 状态：{'ok' if not warnings else 'warning'}",
        f"- 外部文件：{', '.join(f'{n}({c}行)' for n, c in file_notes)}",
        f"- 外部数据行数：{len(ext)}；与注意力面板匹配：{matched_rows} 行",
        f"- 未匹配的外部记录：{len(unmatched_ext)} 行；没有外部数据的注意力行：{len(attention_without_ext)} 行",
        "- 处理原则：未插值、未把缺失填 0、未自动缩尾、未自动删除异常年份。", "",
        "## 变量概况", "",
    ]
    if len(prof_df):
        lines += ["| 变量 | 类型 | 非空数 | 缺失率 | 最小值 | 最大值 |", "|---|---|---|---|---|---|"]
        for _, r in prof_df.iterrows():
            lines.append(f"| {r['variable']} | {r['dtype']} | {r['non_null']} | {r['missing_rate']} | {r['min']} | {r['max']} |")
    else:
        lines.append("无额外变量。")
    if warnings:
        lines += ["", "## 警告", ""] + [f"- {w}" for w in warnings]
    if errors:
        lines += ["", "## 错误", ""] + [f"- {e}" for e in errors]
    report_path.write_text("\n".join(lines), encoding="utf-8")

    status = "ok" if not warnings and not errors else ("warning" if not errors else "error")
    return {
        "status": status,
        "inputs": [str(p) for p in files] + [str(panel_path)],
        "outputs": [str(ready_path), str(ext_clean_path), str(report_path)],
        "warnings": warnings, "errors": errors, "can_continue": True,
        "counts": {"files": len(files), "external_rows": len(ext), "matched": matched_rows,
                   "unmatched_external": len(unmatched_ext),
                   "attention_without_external": len(attention_without_ext)},
    }
