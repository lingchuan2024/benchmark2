import json
import random
import re
from pathlib import Path
from typing import Any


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

GROUP: dict[str, str] = {
    "T01": "triangle",
    "T02": "polygon",
    "T03": "angle",
    "T04": "similarity",
    "T05": "similarity",
    "T06": "triangle",
    "T07": "right",
    "T08": "angle",
    "T09": "circle",
    "T10": "circle",
    "T11": "angle",
    "T12": "triangle",
    "T13": "shape",
    "T14": "area",
    "T15": "angle",
    "T16": "circle",
    "T17": "angle",
    "T18": "triangle",
    "T19": "right",
    "T20": "similarity",
}

ALL_IDS = list(THEOREMS.keys())
CN_RE = re.compile(r"[\u4e00-\u9fff]")


def detect_lang(item: dict[str, Any]) -> str:
    md = item.get("metadata") or {}
    lang = (md.get("language") or "").lower()
    if lang in ("chinese", "zh", "cn"):
        return "zh"
    if lang in ("english", "en"):
        return "en"
    q = item.get("question") or ""
    return "zh" if CN_RE.search(q) else "en"


def classify(item: dict[str, Any]) -> tuple[list[str], list[str] | None]:
    q0 = item.get("question") or ""
    stem = q0.split("\nChoices:")[0]
    q = stem.lower()

    cand: list[str] = []

    def add(t: str) -> None:
        if t not in cand:
            cand.append(t)

    if "tangent" in q or "切线" in q:
        add("T16")

    if "arc" in q or "sector" in q or "弧长" in q or "扇形" in q:
        add("T10")

    if "circle" in q or "⊙" in q or "inscribed" in q or "圆" in q:
        add("T09")

    if "regular" in q:
        add("T02")
    if ("hexagon" in q or "pentagon" in q or "octagon" in q) and "regular" in q:
        add("T02")

    if "equilateral" in q or "等边" in q:
        add("T01")

    if (
        "isosceles" in q
        or "ab = ac" in q
        or "ab=ac" in q
        or "ab = ao" in q
        or "ao = ab" in q
        or "等腰" in q
    ):
        add("T01")

    if "midpoint" in q or "中点" in q:
        add("T06")

    if "similar" in q or "相似" in q:
        add("T04")

    if "congruent" in q or "全等" in q:
        add("T12")

    if "parallel" in q or "||" in q or "∥" in q:
        add("T11")

    if "exterior angle" in q or "外角" in q:
        add("T08")

    if "supplementary" in q or "linear pair" in q or "补角" in q or "邻补" in q:
        add("T03")

    if "perpendicular" in q or "right angle" in q or "rt" in q or "90" in q or "⊥" in q or "直角" in q:
        add("T07")

    if "grid" in q or "网格" in q or "坐标" in q:
        add("T19")

    if "area" in q or "面积" in q:
        add("T14")

    if (
        ("grid" not in q and "网格" not in q)
        and ("rectangle" in q or "square" in q or "rhombus" in q or "矩形" in q or "正方形" in q or "菱形" in q)
    ):
        add("T13")

    if "ratio" in q or re.search(r"\b\d+\s*:\s*\d+\b", q) or re.search(r"\d+\s*：\s*\d+", q) or re.search(r"\d+\s*:\s*\d+", q) or re.search(r"\d+\s*比\s*\d+", q):
        add("T20")

    if "greatest" in q or "largest" in q or "最" in q:
        add("T18")

    if "angle" in q or "∠" in q:
        add("T15")

    if "T19" in cand and "T07" in cand:
        cand.remove("T07")

    if "T10" in cand and "T09" in cand and ("arc" in q or "sector" in q or "弧长" in q or "扇形" in q):
        cand.remove("T09")

    if "T06" in cand and "T01" in cand and ("midpoint" in q or "中点" in q):
        if "angle" not in q and "∠" not in q:
            cand.remove("T01")

    if "T04" in cand and "T20" in cand and ("similar" in q or "相似" in q):
        cand.remove("T20")

    if "T04" in cand and "T12" in cand:
        cand.remove("T12")

    if "T14" in cand and "T13" in cand:
        if "diagonal" not in q and "angle" not in q and "∠" not in q and "perpendicular" not in q and "⊥" not in q:
            cand.remove("T13")

    if "T15" in cand and any(x in cand for x in ["T11", "T03", "T08", "T01", "T09", "T02"]):
        cand.remove("T15")

    if not cand:
        cand = ["T15"]

    order: list[str] | None = None
    s = set(cand)
    if "T04" in s and "T05" in s:
        order = ["T04", "T05"]
    elif "T16" in s and ("T07" in s or "T19" in s):
        order = ["T16", "T07" if "T07" in s else "T19"]
    elif "T11" in s and "T03" in s:
        order = ["T11", "T03"]
    elif "T09" in s and "T01" in s:
        order = ["T09", "T01"]
    elif len(cand) >= 2:
        order = cand[:]

    return cand, order


def theorem_text(tid: str, lang: str) -> str:
    name = THEOREMS[tid][lang]
    return f"{tid}: {name}" if lang == "en" else f"{tid}：{name}"


def build_single(lang: str, gt_tid: str) -> dict[str, Any]:
    rng = random.Random(gt_tid + "|seed")
    gt_group = GROUP.get(gt_tid, "angle")
    pool = [t for t in ALL_IDS if t != gt_tid]
    same = [t for t in pool if GROUP.get(t) == gt_group]
    other = [t for t in pool if GROUP.get(t) != gt_group]
    rng.shuffle(same)
    rng.shuffle(other)
    distractors: list[str] = []
    for t in same + other:
        if t not in distractors:
            distractors.append(t)
        if len(distractors) == 3:
            break

    options = [gt_tid] + distractors
    rng.shuffle(options)
    labels = list("ABCDE")[: len(options)]
    choices: list[dict[str, Any]] = []
    gt_label = None
    for lab, tid in zip(labels, options):
        choices.append({"label": lab, "theorems": [tid], "text": theorem_text(tid, lang)})
        if tid == gt_tid:
            gt_label = lab

    prompt = (
        "Which theorem/property is the most critical for solving the original problem?"
        if lang == "en"
        else "为解决原题，最关键需要用到下面哪条定理/性质？"
    )
    return {
        "prompt": prompt,
        "choices": choices,
        "ground_truth_choice": gt_label,
        "ground_truth_theorems": [gt_tid],
    }


def build_multi(lang: str, gt_list: list[str], order: list[str] | None) -> dict[str, Any]:
    rng = random.Random("|".join(gt_list) + "|seed")
    gt_set = set(gt_list)

    distractor_sets: list[list[str]] = []
    if len(gt_list) >= 2:
        distractor_sets.append(gt_list[:-1])

    replace_idx = rng.randrange(len(gt_list))
    target = gt_list[replace_idx]
    g = GROUP.get(target)
    cands = [t for t in ALL_IDS if t not in gt_set and GROUP.get(t) == g] or [t for t in ALL_IDS if t not in gt_set]
    rep = rng.choice(cands)
    ds2 = gt_list[:]
    ds2[replace_idx] = rep
    distractor_sets.append(ds2)

    extra_cands = [t for t in ALL_IDS if t not in gt_set and GROUP.get(t) in {GROUP.get(x) for x in gt_list}] or [
        t for t in ALL_IDS if t not in gt_set
    ]
    extra = rng.choice(extra_cands)
    distractor_sets.append(gt_list[:] + [extra])

    uniq: list[list[str]] = []
    seen: set[tuple[str, ...]] = set()
    for ds in distractor_sets:
        key = tuple(ds)
        if set(ds) == gt_set or key in seen:
            continue
        seen.add(key)
        uniq.append(ds)
    distractor_sets = uniq[:3]

    options = [gt_list] + distractor_sets
    while len(options) < 4:
        wrong = rng.sample([t for t in ALL_IDS if t not in gt_set], k=min(len(gt_list), 2))
        options.append(wrong)

    rng.shuffle(options)
    labels = list("ABCDE")[: len(options)]

    def fmt(ts: list[str]) -> str:
        return " + ".join(theorem_text(t, lang) for t in ts)

    choices: list[dict[str, Any]] = []
    gt_label = None
    for lab, ts in zip(labels, options):
        ts_norm = list(dict.fromkeys(ts))
        choices.append({"label": lab, "theorems": ts_norm, "text": fmt(ts_norm)})
        if set(ts_norm) == gt_set:
            gt_label = lab

    prompt_sel = (
        "Which set of theorems is sufficient to solve the original problem?"
        if lang == "en"
        else "下列哪组定理/性质的组合足以解决原题？"
    )
    prompt_ord = (
        "Put the selected theorems into the correct order of application (as a list of theorem IDs)."
        if lang == "en"
        else "请将所选定理按正确的使用先后顺序排序（用定理 ID 列表表示）。"
    )

    return {
        "theorem_selection": {
            "prompt": prompt_sel,
            "choices": choices,
            "ground_truth_choice": gt_label,
            "ground_truth_theorems": gt_list,
        },
        "theorem_ordering": {"prompt": prompt_ord, "ground_truth_order": order or gt_list},
    }


def build_diag(item: dict[str, Any]) -> dict[str, Any]:
    lang = detect_lang(item)
    gt, order = classify(item)
    if len(gt) == 1:
        return {"problem_type": "single-step", "ground_truth_theorems": gt, "theorem_recognition": build_single(lang, gt[0])}
    return {"problem_type": "multi-step", "ground_truth_theorems": gt, **build_multi(lang, gt, order)}


def main() -> None:
    data = json.loads(Path("geometry_raw.json").read_text())
    for it in data:
        it["diagnostic_tasks"] = build_diag(it)

    payload = json.dumps(data, ensure_ascii=False, indent=2)
    Path("geometry_logic.json").write_text(payload)
    Path("geometry_logic").write_text(payload)

    json.loads(Path("geometry_logic.json").read_text())
    print(f"ok: {len(data)} items -> geometry_logic(.json)")


if __name__ == "__main__":
    main()
