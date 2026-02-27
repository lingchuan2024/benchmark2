import argparse
import base64
import csv
import json
import os
import re
import time
from getpass import getpass
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional, Iterable

try:
    import matplotlib.pyplot as plt  # type: ignore

    HAS_MATPLOTLIB = True
except Exception:
    plt = None
    HAS_MATPLOTLIB = False

try:
    import pandas as pd  # type: ignore

    HAS_PANDAS = True
except Exception:
    pd = None
    HAS_PANDAS = False

try:
    from tqdm import tqdm  # type: ignore

    HAS_TQDM = True
except Exception:
    tqdm = None
    HAS_TQDM = False

from eval_utils import clean_response, is_correct
from model_providers import get_provider, ModelProvider


THEOREMS: dict[str, dict[str, str]] = {
    "T01": {"en": "Isosceles/Equilateral Triangle Properties", "zh": "等腰/等边三角形性质"},
    "T02": {"en": "Regular Polygon Properties", "zh": "正多边形性质"},
    "T03": {"en": "Supplementary / Linear Pair Angles", "zh": "补角/邻补角"},
    "T04": {"en": "Triangle Similarity Criteria", "zh": "相似三角形判定"},
    "T05": {"en": "Similarity Area Ratio", "zh": "相似面积比"},
    "T06": {"en": "Midsegment (Midline) Theorem", "zh": "中位线定理"},
    "T07": {"en": "Pythagorean Theorem", "zh": "勾股定理"},
    "T08": {"en": "Exterior Angle Theorem", "zh": "外角定理"},
    "T09": {"en": "Inscribed Angle Theorem (Circle Angle Facts)", "zh": "圆周角定理"},
    "T10": {"en": "Arc Length / Sector Formula", "zh": "弧长/扇形公式"},
    "T11": {"en": "Parallel Lines Angle Properties", "zh": "平行线性质"},
    "T12": {"en": "Triangle Congruence Criteria", "zh": "全等三角形判定"},
    "T13": {"en": "Rhombus / Rectangle / Square Properties", "zh": "菱形/矩形性质"},
    "T14": {"en": "Area Formulas", "zh": "面积公式"},
    "T15": {"en": "Triangle Angle Sum", "zh": "三角形内角和"},
    "T16": {"en": "Radius ⟂ Tangent", "zh": "切线半径垂直"},
    "T17": {"en": "Angle Bisector Property", "zh": "角平分线性质"},
    "T18": {"en": "Triangle Side–Angle Inequality", "zh": "三角形边角大小规律"},
    "T19": {"en": "Coordinate / Grid Distance", "zh": "坐标/网格距离"},
    "T20": {"en": "Segment Ratio / Proportionality", "zh": "线段比与比例"},
}


def encode_image(image_path: str) -> str:
    with open(image_path, "rb") as image_file:
        encoded = base64.b64encode(image_file.read()).decode("utf-8")
        ext = os.path.splitext(image_path)[1].replace(".", "")
        return f"data:image/{ext};base64,{encoded}"


def detect_lang(item: dict[str, Any]) -> str:
    md = item.get("metadata") or {}
    lang = (md.get("language") or "").lower()
    if lang in ("chinese", "zh", "cn"):
        return "zh"
    if lang in ("english", "en"):
        return "en"
    q = item.get("question") or ""
    return "zh" if re.search(r"[\u4e00-\u9fff]", q) else "en"


def format_choices_for_prompt(choices: list[dict[str, Any]]) -> str:
    lines = []
    for c in choices:
        label = c.get("label", "")
        text = c.get("text", "")
        lines.append(f"({label}) {text}")
    return "\n".join(lines)


def parse_choice_label(text: str) -> str:
    t = (text or "").strip()
    m = re.search(r"\b([A-E])\b", t.upper())
    return m.group(1) if m else clean_response(t).upper()


def parse_theorem_ids(text: str) -> list[str]:
    if not text:
        return []
    s = text.strip()
    try:
        obj = json.loads(s)
        if isinstance(obj, list):
            ids = []
            for x in obj:
                if isinstance(x, str) and re.fullmatch(r"T\d\d", x.strip().upper()):
                    ids.append(x.strip().upper())
            return ids
    except Exception:
        pass

    ids = re.findall(r"\bT\d\d\b", s.upper())
    out = []
    for tid in ids:
        if tid not in out:
            out.append(tid)
    return out


def iter_progress(items: Iterable[Any], desc: str) -> Iterable[Any]:
    if HAS_TQDM and tqdm is not None:
        return tqdm(items, desc=desc)
    return items


def build_answer_prompt(lang: str, question: str) -> str:
    if lang == "zh":
        return (
            f"{question}\n\n"
            "请直接给出最终答案。如果题目提供了选项，请严格使用题目中出现的选项编号（例如 1、2、3 或 A、B、C）作答。不要输出推导过程。"
        )
    return (
        f"{question}\n\n"
        "Give the final answer only. If choices are provided, answer using the choice label/number exactly as shown. Do not include derivations."
    )


def build_diag_prompt_recognition(lang: str, question: str, rec: dict[str, Any]) -> str:
    prompt = rec.get("prompt") or ""
    choices = format_choices_for_prompt(rec.get("choices") or [])
    if lang == "zh":
        tail = "请只回答选项字母（A、B、C、D）之一，不要输出推导过程。"
    else:
        tail = "Answer with the option letter only (A, B, C, or D)."
    return f"{question}\n\n{prompt}\nChoices:\n{choices}\n\n{tail}"


def build_diag_prompt_selection(lang: str, question: str, sel: dict[str, Any]) -> str:
    prompt = sel.get("prompt") or ""
    choices = format_choices_for_prompt(sel.get("choices") or [])
    if lang == "zh":
        tail = "请只回答选项字母（A、B、C、D）之一，不要输出推导过程。"
    else:
        tail = "Answer with the option letter only (A, B, C, or D)."
    return f"{question}\n\n{prompt}\nChoices:\n{choices}\n\n{tail}"


def build_diag_prompt_ordering(lang: str, question: str, ordering: dict[str, Any], gt_theorems: list[str]) -> str:
    prompt = ordering.get("prompt") or ""
    if lang == "zh":
        tail = "请只输出一个 JSON 数组，例如：[\"T01\",\"T11\"]。不要输出推导过程。"
        ctx = "可用定理 ID（不一定都需要）："
    else:
        tail = "Output a JSON array only, e.g. [\"T01\",\"T11\"]. Do not include derivations."
        ctx = "Available theorem IDs (not necessarily all needed):"
    pool = ", ".join(gt_theorems)
    return f"{question}\n\n{prompt}\n{ctx} {pool}\n\n{tail}"


def build_judge_prompt(lang: str, question: str, gt_order: list[str], pred_order: list[str], gt_theorems: list[str]) -> str:
    def th(tid: str) -> str:
        name = THEOREMS.get(tid, {}).get(lang, "")
        return f"{tid}: {name}" if name else tid

    mapping = "\n".join(th(t) for t in sorted(set(gt_theorems + gt_order + pred_order)))
    if lang == "zh":
        return (
            "你是几何推理链条审计员。给定几何题与两条“定理应用顺序”，判断预测顺序是否可以作为一条合法的解题路径（允许存在与标注不同但合理的替代路径）。\n"
            "只回答 YES 或 NO。\n\n"
            f"题目：{question}\n\n"
            f"定理库（ID -> 名称）：\n{mapping}\n\n"
            f"标注顺序（ground truth）：{gt_order}\n"
            f"预测顺序（prediction）：{pred_order}\n"
        )
    return (
        "You are a geometry reasoning-chain auditor. Given a geometry problem and two theorem-application orders, decide whether the predicted order is a valid solution path. Alternative valid paths are allowed.\n"
        "Answer YES or NO only.\n\n"
        f"Problem: {question}\n\n"
        f"Theorem map (ID -> name):\n{mapping}\n\n"
        f"Ground-truth order: {gt_order}\n"
        f"Predicted order: {pred_order}\n"
    )


def parse_yes_no(text: str) -> Optional[bool]:
    if not text:
        return None
    t = text.strip().upper()
    if re.search(r"\bYES\b", t):
        return True
    if re.search(r"\bNO\b", t):
        return False
    if t in ("Y", "YES."):
        return True
    if t in ("N", "NO."):
        return False
    return None


@dataclass
class ItemEval:
    item_id: str
    problem_type: str
    lang: str
    answer_correct: dict[str, bool]
    answer_pred: dict[str, str]
    answer_raw: dict[str, str]
    original_question: str
    original_ground_truth: str
    selection_question: str
    selection_ground_truth: str
    selection_raw_response: str
    selection_predicted_answer: str
    selection_is_correct: Optional[bool]
    ordering_question: str
    ordering_ground_truth: str
    ordering_raw_response: str
    ordering_predicted_answer: str
    ordering_is_correct: Optional[bool]
    diag_recognition_correct: Optional[bool]
    diag_selection_correct: Optional[bool]
    diag_order_hard_correct: Optional[bool]
    diag_order_final_correct: Optional[bool]
    diag_order_judged: bool
    diag_all_correct: Optional[bool]


def evaluate_single_item(
    provider_a: Optional[ModelProvider],
    provider_b: Optional[ModelProvider],
    provider_c: Optional[ModelProvider],
    judge_provider: Optional[ModelProvider],
    item: dict[str, Any],
    use_image_for_b: bool,
    use_judge: bool,
    dry_run: bool,
) -> ItemEval:
    item_id = str(item.get("id", ""))
    question = item.get("question") or ""
    image_path = item.get("image_path") or ""
    gt_answer = item.get("answer")
    lang = detect_lang(item)

    diag = item.get("diagnostic_tasks") or {}
    problem_type = diag.get("problem_type") or "unknown"
    gt_theorems = diag.get("ground_truth_theorems") or []

    answer_correct: dict[str, bool] = {}
    answer_pred: dict[str, str] = {}
    answer_raw: dict[str, str] = {}

    def run_answer(group: str, provider: Optional[ModelProvider], with_image: bool) -> None:
        if dry_run or not provider:
            answer_pred[group] = ""
            answer_raw[group] = ""
            answer_correct[group] = False
            return
        prompt = build_answer_prompt(lang, question)
        img_url = encode_image(image_path) if with_image else None
        raw = provider.generate(prompt, img_url)
        pred = clean_response(raw)
        ok = is_correct(pred, gt_answer, raw, question)
        answer_pred[group] = pred
        answer_raw[group] = raw
        answer_correct[group] = ok

    run_answer("A", provider_a, False)
    run_answer("B", provider_b, bool(use_image_for_b))
    run_answer("C", provider_c, True)

    rec_ok: Optional[bool] = None
    sel_ok: Optional[bool] = None
    ord_hard_ok: Optional[bool] = None
    ord_final_ok: Optional[bool] = None
    ord_judged = False
    selection_question = ""
    selection_ground_truth = ""
    selection_raw_response = ""
    selection_predicted_answer = ""
    ordering_question = ""
    ordering_ground_truth = ""
    ordering_raw_response = ""
    ordering_predicted_answer = ""

    if not dry_run and provider_c:
        if problem_type == "single-step":
            rec = diag.get("theorem_recognition") or {}
            selection_question = build_diag_prompt_recognition(lang, question, rec)
            selection_ground_truth = (rec.get("ground_truth_choice") or "").upper()
            selection_raw_response = provider_c.generate(selection_question, encode_image(image_path))
            pred_label = parse_choice_label(selection_raw_response)
            selection_predicted_answer = pred_label
            gt_choice = (rec.get("ground_truth_choice") or "").upper()
            if gt_choice:
                rec_ok = pred_label == gt_choice
            else:
                gt_ids = set(rec.get("ground_truth_theorems") or [])
                pred_ids = set()
                for c in rec.get("choices") or []:
                    if (c.get("label") or "").upper() == pred_label:
                        pred_ids = set(c.get("theorems") or [])
                        break
                rec_ok = bool(gt_ids) and pred_ids == gt_ids

        elif problem_type == "multi-step":
            sel = diag.get("theorem_selection") or {}
            selection_question = build_diag_prompt_selection(lang, question, sel)
            selection_ground_truth = (sel.get("ground_truth_choice") or "").upper()
            selection_raw_response = provider_c.generate(selection_question, encode_image(image_path))
            pred_label = parse_choice_label(selection_raw_response)
            selection_predicted_answer = pred_label
            gt_choice = (sel.get("ground_truth_choice") or "").upper()
            if gt_choice:
                sel_ok = pred_label == gt_choice
            else:
                gt_ids = set(sel.get("ground_truth_theorems") or [])
                pred_ids = set()
                for c in sel.get("choices") or []:
                    if (c.get("label") or "").upper() == pred_label:
                        pred_ids = set(c.get("theorems") or [])
                        break
                sel_ok = bool(gt_ids) and pred_ids == gt_ids

            ordering = diag.get("theorem_ordering") or {}
            gt_order = ordering.get("ground_truth_order") or []
            ordering_question = build_diag_prompt_ordering(lang, question, ordering, gt_theorems)
            ordering_ground_truth = json.dumps([str(x).upper() for x in gt_order], ensure_ascii=False)
            ordering_raw_response = provider_c.generate(ordering_question, encode_image(image_path))
            pred_order = parse_theorem_ids(ordering_raw_response)
            ordering_predicted_answer = json.dumps(pred_order, ensure_ascii=False)
            ord_hard_ok = pred_order == [x.upper() for x in gt_order]
            ord_final_ok = ord_hard_ok

            if use_judge and not ord_hard_ok and judge_provider and gt_order and pred_order:
                ord_judged = True
                judge_prompt = build_judge_prompt(lang, question, gt_order, pred_order, gt_theorems)
                judge_raw = judge_provider.generate(judge_prompt, None)
                judge_yes = parse_yes_no(judge_raw)
                if judge_yes is True:
                    ord_final_ok = True
                elif judge_yes is False:
                    ord_final_ok = False
                else:
                    ord_final_ok = False

    diag_all: Optional[bool] = None
    if problem_type == "single-step":
        diag_all = rec_ok
    elif problem_type == "multi-step":
        if sel_ok is None or ord_final_ok is None:
            diag_all = None
        else:
            diag_all = bool(sel_ok and ord_final_ok)

    return ItemEval(
        item_id=item_id,
        problem_type=problem_type,
        lang=lang,
        answer_correct=answer_correct,
        answer_pred=answer_pred,
        answer_raw=answer_raw,
        original_question=question,
        original_ground_truth=str(gt_answer),
        selection_question=selection_question,
        selection_ground_truth=selection_ground_truth,
        selection_raw_response=selection_raw_response,
        selection_predicted_answer=selection_predicted_answer,
        selection_is_correct=rec_ok if problem_type == "single-step" else sel_ok,
        ordering_question=ordering_question,
        ordering_ground_truth=ordering_ground_truth,
        ordering_raw_response=ordering_raw_response,
        ordering_predicted_answer=ordering_predicted_answer,
        ordering_is_correct=ord_final_ok if problem_type == "multi-step" else None,
        diag_recognition_correct=rec_ok,
        diag_selection_correct=sel_ok,
        diag_order_hard_correct=ord_hard_ok,
        diag_order_final_correct=ord_final_ok,
        diag_order_judged=ord_judged,
        diag_all_correct=diag_all,
    )


def stratify(items: list[ItemEval], problem_type: Optional[str]) -> list[ItemEval]:
    if not problem_type:
        return items
    return [x for x in items if x.problem_type == problem_type]


def safe_rate(num: int, den: int) -> float:
    return (num / den) if den else 0.0


def compute_layer_metrics(items: list[ItemEval]) -> dict[str, Any]:
    n = len(items)

    a_acc = safe_rate(sum(1 for x in items if x.answer_correct.get("A")), n)
    b_acc = safe_rate(sum(1 for x in items if x.answer_correct.get("B")), n)
    c_acc = safe_rate(sum(1 for x in items if x.answer_correct.get("C")), n)

    gacc = safe_rate(sum(1 for x in items if x.answer_correct.get("C") and x.diag_all_correct is True), n)
    lcg = b_acc - gacc

    b_ans_correct = [x for x in items if x.answer_correct.get("B")]
    fpdr = safe_rate(sum(1 for x in b_ans_correct if x.diag_all_correct is False), len(b_ans_correct))

    out: dict[str, Any] = {
        "n": n,
        "acc_group_a": a_acc,
        "acc_group_b": b_acc,
        "acc_group_c": c_acc,
        "gacc": gacc,
        "lcg": lcg,
        "fpdr": fpdr,
    }

    if any(x.problem_type == "single-step" for x in items):
        rec_items = [x for x in items if x.problem_type == "single-step" and x.diag_recognition_correct is not None]
        out["theorem_recognition_acc"] = safe_rate(
            sum(1 for x in rec_items if x.diag_recognition_correct is True), len(rec_items)
        )

    if any(x.problem_type == "multi-step" for x in items):
        sel_items = [x for x in items if x.problem_type == "multi-step" and x.diag_selection_correct is not None]
        ord_items = [x for x in items if x.problem_type == "multi-step" and x.diag_order_final_correct is not None]
        ord_hard_items = [x for x in items if x.problem_type == "multi-step" and x.diag_order_hard_correct is not None]

        out["theorem_selection_acc"] = safe_rate(
            sum(1 for x in sel_items if x.diag_selection_correct is True), len(sel_items)
        )
        out["theorem_ordering_acc_hard"] = safe_rate(
            sum(1 for x in ord_hard_items if x.diag_order_hard_correct is True), len(ord_hard_items)
        )
        out["theorem_ordering_acc_final"] = safe_rate(
            sum(1 for x in ord_items if x.diag_order_final_correct is True), len(ord_items)
        )

        multi = [x for x in items if x.problem_type == "multi-step"]
        fail_sel_only = sum(1 for x in multi if x.answer_correct.get("C") and x.diag_selection_correct is False and x.diag_order_final_correct is True)
        fail_ord_only = sum(1 for x in multi if x.answer_correct.get("C") and x.diag_selection_correct is True and x.diag_order_final_correct is False)
        fail_both = sum(1 for x in multi if x.answer_correct.get("C") and x.diag_selection_correct is False and x.diag_order_final_correct is False)
        fail_ans = sum(1 for x in multi if not x.answer_correct.get("C"))
        out["multi_fail_distribution"] = {
            "answer_incorrect": fail_ans,
            "selection_only": fail_sel_only,
            "ordering_only": fail_ord_only,
            "selection_and_ordering": fail_both,
        }
        out["ordering_judge_used"] = sum(1 for x in multi if x.diag_order_judged)

    return out


def to_table(overall: dict[str, Any], single: dict[str, Any], multi: dict[str, Any]) -> Any:
    rows: list[dict[str, Any]] = []
    for name, m in [("Overall", overall), ("Single-step", single), ("Multi-step", multi)]:
        row = {
            "layer": name,
            "n": m.get("n", 0),
            "Acc(Group A)": m.get("acc_group_a", 0.0),
            "Acc(Group B)": m.get("acc_group_b", 0.0),
            "Acc(Group C)": m.get("acc_group_c", 0.0),
            "GACC": m.get("gacc", 0.0),
            "LCG": m.get("lcg", 0.0),
            "FPDR": m.get("fpdr", 0.0),
        }
        if "theorem_recognition_acc" in m:
            row["TheoremRecognitionAcc"] = m["theorem_recognition_acc"]
        if "theorem_selection_acc" in m:
            row["TheoremSelectionAcc"] = m["theorem_selection_acc"]
        if "theorem_ordering_acc_final" in m:
            row["TheoremOrderingAcc"] = m["theorem_ordering_acc_final"]
        rows.append(row)
    if HAS_PANDAS and pd is not None:
        return pd.DataFrame(rows)
    return rows


def table_records(table: Any) -> list[dict[str, Any]]:
    if HAS_PANDAS and pd is not None and hasattr(table, "to_dict"):
        return list(table.to_dict(orient="records"))
    return list(table or [])


def write_table_csv(table: Any, path: Path) -> None:
    rows = table_records(table)
    if not rows:
        return
    fieldnames = list(rows[0].keys())
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)


def table_pretty(table: Any) -> str:
    if HAS_PANDAS and pd is not None and hasattr(table, "to_string"):
        return str(table.to_string(index=False))
    rows = table_records(table)
    if not rows:
        return ""
    cols = list(rows[0].keys())
    widths = {c: max(len(str(c)), max(len(str(r.get(c, ""))) for r in rows)) for c in cols}
    lines = []
    lines.append(" ".join(str(c).ljust(widths[c]) for c in cols))
    for r in rows:
        lines.append(" ".join(str(r.get(c, "")).ljust(widths[c]) for c in cols))
    return "\n".join(lines)


def save_visualizations(table: Any, out_dir: Path) -> None:
    if not HAS_MATPLOTLIB or plt is None:
        return

    def pick(layer: str, key: str) -> float:
        if HAS_PANDAS and pd is not None and hasattr(table, "loc"):
            v = table.loc[table["layer"] == layer, key]
            return float(v.iloc[0]) if len(v) else 0.0
        for row in table or []:
            if row.get("layer") == layer:
                return float(row.get(key, 0.0) or 0.0)
        return 0.0

    layers = ["Single-step", "Multi-step"]
    gacc = [pick(x, "GACC") for x in layers]
    fpdr = [pick(x, "FPDR") for x in layers]

    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    ax.bar(layers, gacc)
    ax.set_ylim(0, 1)
    ax.set_title("GACC by Problem Type")
    ax.set_ylabel("GACC")
    fig.tight_layout()
    fig.savefig(out_dir / "gacc_by_complexity.png", dpi=160)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    ax.bar(layers, fpdr)
    ax.set_ylim(0, 1)
    ax.set_title("FPDR by Problem Type")
    ax.set_ylabel("FPDR")
    fig.tight_layout()
    fig.savefig(out_dir / "fpdr_by_complexity.png", dpi=160)
    plt.close(fig)


def safe_model_name(model: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", model.strip())


SILICONFLOW_DEFAULT_MODELS = [
    "Qwen/Qwen2.5-VL-72B-Instruct",
    "Qwen/Qwen2.5-VL-32B-Instruct",
    "Qwen/Qwen2-VL-72B-Instruct",
    "deepseek-ai/deepseek-vl2",
]


def find_default_data_path() -> Path:
    for name in ["final_benchmark.json", "geometry_logic.json", "geometry_logic"]:
        p = Path(name)
        if p.exists():
            return p
    raise FileNotFoundError("Cannot find final_benchmark.json or geometry_logic.json")


def parse_models_arg(models: Optional[str]) -> list[str]:
    if not models:
        return []
    out: list[str] = []
    for part in models.split(","):
        m = part.strip()
        if m and m not in out:
            out.append(m)
    return out


def parse_models_file(path: Optional[str]) -> list[str]:
    if not path:
        return []
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"--models-file not found: {path}")
    out: list[str] = []
    for line in p.read_text(encoding="utf-8").splitlines():
        s = line.strip()
        if not s or s.startswith("#"):
            continue
        if s not in out:
            out.append(s)
    return out


def run_one_model(
    dataset: list[dict[str, Any]],
    out_dir: Path,
    model_name: str,
    api_key: Optional[str],
    base_url: Optional[str],
    judge_model: Optional[str],
    judge_key: Optional[str],
    judge_base_url: Optional[str],
    use_image_for_b: bool,
    use_judge: bool,
    dry_run: bool,
) -> tuple[Any, dict[str, Any]]:
    provider_a = provider_b = provider_c = judge_provider = None
    if not dry_run:
        if not api_key:
            raise ValueError("api_key is required unless dry_run")
        provider_a = get_provider(model_name, api_key, base_url)
        provider_b = get_provider(model_name, api_key, base_url)
        provider_c = get_provider(model_name, api_key, base_url)
        if judge_model:
            judge_provider = get_provider(judge_model, judge_key or api_key, judge_base_url or base_url)

    rows: list[dict[str, Any]] = []
    evals: list[ItemEval] = []

    for item in iter_progress(dataset, desc=f"GeoAudit-Eval [{model_name}]"):
        ev = evaluate_single_item(
            provider_a=provider_a,
            provider_b=provider_b,
            provider_c=provider_c,
            judge_provider=judge_provider,
            item=item,
            use_image_for_b=use_image_for_b,
            use_judge=use_judge,
            dry_run=dry_run,
        )
        evals.append(ev)
        md = item.get("metadata") or {}
        rows.append(
            {
                "id": ev.item_id,
                "model": model_name,
                "problem_type": ev.problem_type,
                "category": md.get("category", "unknown"),
                "task": md.get("task", "unknown"),
                "source": md.get("source", "unknown"),
                "original_question": ev.original_question,
                "original_ground_truth": ev.original_ground_truth,
                "original_raw_response": ev.answer_raw.get("B", ""),
                "original_predicted_answer": ev.answer_pred.get("B", ""),
                "original_is_correct": ev.answer_correct.get("B", False),
                "theorem_selection_question": ev.selection_question,
                "theorem_selection_ground_truth": ev.selection_ground_truth,
                "theorem_selection_raw_response": ev.selection_raw_response,
                "theorem_selection_predicted_answer": ev.selection_predicted_answer,
                "theorem_selection_is_correct": ev.selection_is_correct,
                "theorem_ordering_question": ev.ordering_question,
                "theorem_ordering_ground_truth": ev.ordering_ground_truth,
                "theorem_ordering_raw_response": ev.ordering_raw_response,
                "theorem_ordering_predicted_answer": ev.ordering_predicted_answer,
                "theorem_ordering_is_correct": ev.ordering_is_correct,
                "ordering_judged": ev.diag_order_judged,
            }
        )

    results_path = out_dir / "results.csv"
    suite_results_path = out_dir.parent / f"results_{safe_model_name(model_name)}.csv"
    fieldnames = list(rows[0].keys()) if rows else []
    if fieldnames:
        with open(results_path, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=fieldnames)
            w.writeheader()
            w.writerows(rows)
        with open(suite_results_path, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=fieldnames)
            w.writeheader()
            w.writerows(rows)

    overall = compute_layer_metrics(stratify(evals, None))
    single = compute_layer_metrics(stratify(evals, "single-step"))
    multi = compute_layer_metrics(stratify(evals, "multi-step"))

    df_tables = to_table(overall, single, multi)
    if HAS_PANDAS and pd is not None and hasattr(df_tables, "to_csv"):
        df_tables.to_csv(out_dir / "tables.csv", index=False, encoding="utf-8")
    else:
        write_table_csv(df_tables, out_dir / "tables.csv")

    metrics = {"overall": overall, "single_step": single, "multi_step": multi, "model": model_name}
    (out_dir / "metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")

    save_visualizations(df_tables, out_dir)

    with open(out_dir / "tables_pretty.txt", "w", encoding="utf-8") as f:
        f.write(table_pretty(df_tables))
        f.write("\n")

    with open(out_dir / "multi_step_failure_distribution.json", "w", encoding="utf-8") as f:
        json.dump(multi.get("multi_fail_distribution", {}), f, ensure_ascii=False, indent=2)

    return df_tables, metrics


def save_aggregate_tables_and_plots(agg: Any, out_dir: Path) -> None:
    if HAS_PANDAS and pd is not None and hasattr(agg, "to_csv"):
        agg.to_csv(out_dir / "aggregate_tables.csv", index=False, encoding="utf-8")
        pretty = str(agg.to_string(index=False))
        rows = list(agg.to_dict(orient="records"))
    else:
        rows = table_records(agg)
        write_table_csv(rows, out_dir / "aggregate_tables.csv")
        pretty = table_pretty(rows)

    with open(out_dir / "aggregate_tables_pretty.txt", "w", encoding="utf-8") as f:
        f.write(pretty)
        f.write("\n")

    if not HAS_MATPLOTLIB or plt is None:
        return

    layers = ["Overall", "Single-step", "Multi-step"]
    for metric in ["GACC", "FPDR", "Acc(Group B)"]:
        models = sorted({r.get("model", "") for r in rows if r.get("model", "")})
        fig, ax = plt.subplots(figsize=(max(6.4, 1.2 * len(models)), 4.2))
        x = range(len(models))
        width = 0.25
        for i, layer in enumerate(layers[1:]):
            vals = []
            for m in models:
                v = 0.0
                for r in rows:
                    if r.get("model") == m and r.get("layer") == layer:
                        v = float(r.get(metric, 0.0) or 0.0)
                        break
                vals.append(v)
            ax.bar([k + (i - 0.5) * width for k in x], vals, width=width, label=layer)
        ax.set_xticks(list(x))
        ax.set_xticklabels(models, rotation=30, ha="right")
        ax.set_ylim(0, 1)
        ax.set_title(f"{metric} (Single-step vs Multi-step)")
        ax.legend()
        fig.tight_layout()
        fig.savefig(out_dir / f"aggregate_{metric.replace('(', '').replace(')', '').replace(' ', '_').lower()}.png", dpi=160)
        plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="GeoAudit-Eval: stratified evaluation for theorem auditing")
    parser.add_argument("--data", default=None, help="Path to final_benchmark.json (defaults to auto-detect)")
    parser.add_argument("--model", required=False, help="Model name for evaluation (Group A/B/C)")
    parser.add_argument("--models", default=None, help="Comma-separated model list (batch mode)")
    parser.add_argument("--models-file", default=None, help="Text file with one model per line (batch mode)")
    parser.add_argument("--suite", default=None, choices=[None, "siliconflow"], help="Predefined model suite (batch mode)")
    parser.add_argument("--api-key", required=False, help="API key for evaluation model")
    parser.add_argument("--api-key-prompt", action="store_true", help="Prompt for API key (not echoed)")
    parser.add_argument(
        "--api-key-env",
        default=None,
        help="Read API key from an environment variable (e.g., SILICON_KEY)",
    )
    parser.add_argument("--base-url", default=None, help="Custom base URL (optional)")
    parser.add_argument("--judge-model", default=None, help="Judge model name (optional)")
    parser.add_argument("--judge-api-key", default=None, help="Judge API key (optional)")
    parser.add_argument("--judge-api-key-prompt", action="store_true", help="Prompt for judge API key (not echoed)")
    parser.add_argument(
        "--judge-api-key-env",
        default=None,
        help="Read judge API key from an environment variable (optional)",
    )
    parser.add_argument("--judge-base-url", default=None, help="Judge base URL (optional)")
    parser.add_argument("--limit", type=int, default=None, help="Limit number of samples")
    parser.add_argument("--out-dir", default=None, help="Output directory")
    parser.add_argument("--no-image-b", action="store_true", help="Disable image in Group B (debug)")
    parser.add_argument("--no-judge", action="store_true", help="Disable judge for ordering")
    parser.add_argument("--dry-run", action="store_true", help="Run without API calls")
    args = parser.parse_args()

    data_path = Path(args.data) if args.data else find_default_data_path()
    dataset = json.loads(data_path.read_text(encoding="utf-8"))
    if args.limit:
        dataset = dataset[: args.limit]

    ts = time.strftime("%Y%m%d_%H%M%S")
    out_dir = Path(args.out_dir) if args.out_dir else Path(f"GeoAudit_Eval_{ts}")
    out_dir.mkdir(parents=True, exist_ok=True)

    use_image_for_b = not args.no_image_b
    use_judge = not args.no_judge
    models: list[str] = []
    models.extend(parse_models_arg(args.models))
    models.extend([m for m in parse_models_file(args.models_file) if m not in models])
    if args.suite == "siliconflow":
        for m in SILICONFLOW_DEFAULT_MODELS:
            if m not in models:
                models.append(m)
    if not models:
        if args.model:
            models = [args.model]
        else:
            raise ValueError("Provide --model or --models/--models-file/--suite unless --dry-run is set")

    api_key: Optional[str] = None
    judge_key: Optional[str] = None
    if not args.dry_run:
        api_key = args.api_key
        if not api_key and args.api_key_env:
            api_key = os.environ.get(args.api_key_env)
        if not api_key and args.api_key_prompt:
            api_key = getpass("SiliconFlow API key (input hidden): ")
        if not api_key:
            raise ValueError("--api-key/--api-key-env/--api-key-prompt is required unless --dry-run is set")

        if args.judge_model:
            judge_key = args.judge_api_key
            if not judge_key and args.judge_api_key_env:
                judge_key = os.environ.get(args.judge_api_key_env)
            if not judge_key and args.judge_api_key_prompt:
                judge_key = getpass("Judge API key (input hidden, empty to reuse eval key): ")
            judge_key = judge_key or api_key

    agg_rows: list[dict[str, Any]] = []
    for model_name in models:
        model_out = out_dir / safe_model_name(model_name)
        model_out.mkdir(parents=True, exist_ok=True)
        df_tables, _metrics = run_one_model(
            dataset=dataset,
            out_dir=model_out,
            model_name=model_name,
            api_key=api_key,
            base_url=args.base_url,
            judge_model=args.judge_model,
            judge_key=judge_key,
            judge_base_url=args.judge_base_url,
            use_image_for_b=use_image_for_b,
            use_judge=use_judge,
            dry_run=args.dry_run,
        )
        recs = table_records(df_tables)
        for r in recs:
            r = dict(r)
            r["model"] = model_name
            agg_rows.append(r)

    agg: Any
    if HAS_PANDAS and pd is not None:
        agg = pd.DataFrame(agg_rows)
    else:
        agg = agg_rows
    save_aggregate_tables_and_plots(agg, out_dir)

    print(f"Saved outputs to: {out_dir.resolve()}")
    if HAS_PANDAS and pd is not None and hasattr(agg, "empty") and not agg.empty:
        pivot = agg[agg["layer"].isin(["Overall", "Single-step", "Multi-step"])][
            ["model", "layer", "GACC", "FPDR", "Acc(Group B)"]
        ]
        print(pivot.to_string(index=False))
    else:
        cols = ["model", "layer", "GACC", "FPDR", "Acc(Group B)"]
        rows = [r for r in agg_rows if r.get("layer") in {"Overall", "Single-step", "Multi-step"}]
        if rows:
            widths = {c: max(len(c), max(len(str(r.get(c, ""))) for r in rows)) for c in cols}
            print(" ".join(c.ljust(widths[c]) for c in cols))
            for r in rows:
                print(" ".join(str(r.get(c, "")).ljust(widths[c]) for c in cols))


if __name__ == "__main__":
    main()
