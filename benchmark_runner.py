import os
import json
import base64
import csv
import argparse
from typing import List, Dict, Any
from tqdm import tqdm
from model_providers import get_provider
from eval_utils import clean_response, is_correct, calculate_metrics

def encode_image(image_path: str) -> str:
    """Encodes a local image to base64 for API submission."""
    with open(image_path, "rb") as image_file:
        encoded = base64.b64encode(image_file.read()).decode('utf-8')
        ext = os.path.splitext(image_path)[1].replace('.', '')
        return f"data:image/{ext};base64,{encoded}"

def run_benchmark(
    data_path: str,
    model_name: str,
    api_key: str,
    base_url: str = None,
    output_csv: str = "baseline_results.csv",
    limit: int = None
):
    """
    Main loop to evaluate a model on the provided geometry dataset.
    """
    # 1. Load data
    with open(data_path, "r", encoding="utf-8") as f:
        dataset = json.load(f)
    
    if limit:
        dataset = dataset[:limit]
        
    print(f"Loaded {len(dataset)} samples from {data_path}")
    
    # 2. Setup provider
    provider = get_provider(model_name, api_key, base_url)
    print(f"Using model: {model_name}")
    
    # 3. Main Evaluation Loop
    results = []
    
    prompt_template_original = "请直接给出这道几何题的最终答案。如果题目提供了选项，请务必严格使用题目中出现的选项编号（例如 1、2、3 或 A、B、C）进行回答，不要自己转换成字母。不要输出推导过程。"
    prompt_template_discriminative = "请只回答判别式任务的选项字母（A、B、C、D、E）之一，不要输出推导过程。"
    
    for item in tqdm(dataset, desc="Evaluating"):
        question_id = item["id"]
        image_path = item["image_path"]
        question = item["question"]
        ground_truth = item["answer"]
        item_type = item.get("item_type", "original")
        parent_id = item.get("parent_id", question_id)
        
        # Build prompt
        if item_type == "discriminative":
            full_prompt = f"{question}\n\n{prompt_template_discriminative}"
        else:
            full_prompt = f"{question}\n\n{prompt_template_original}"
        
        # Encode image (local file -> base64 data URI)
        image_url = encode_image(image_path)
        
        # Call model
        raw_response = provider.generate(full_prompt, image_url)
        
        # Clean & Validate
        cleaned_answer = clean_response(raw_response)
        
        # New: Pass raw_response to is_correct for permissive matching
        correct = is_correct(cleaned_answer, ground_truth, raw_response, question)
        
        # Store result
        res = {
            "id": question_id,
            "parent_id": parent_id,
            "item_type": item_type,
            "question": question,
            "ground_truth": ground_truth,
            "raw_response": raw_response,
            "predicted_answer": cleaned_answer,
            "is_correct": correct,
            "category": item.get("metadata", {}).get("category", "unknown"),
            "task": item.get("metadata", {}).get("task", "unknown"),
            "source": item.get("metadata", {}).get("source", "unknown")
        }
        results.append(res)
        
    # 4. Export results
    fieldnames = ["id", "parent_id", "item_type", "question", "ground_truth", "raw_response", "predicted_answer", "is_correct", "category", "task", "source"]
    with open(output_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(results)
    
    # 5. Calculate Metrics
    metrics = calculate_metrics(results)
    print("\n--- Evaluation Metrics ---")
    for k, v in metrics.items():
        if isinstance(v, float):
            print(f"{k}: {v:.2%}")
        else:
            print(f"{k}: {v}")
            
    # Save metrics to JSON for records
    metrics_path = output_csv.replace(".csv", "_metrics.json")
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)
        
    print(f"\nResults saved to {output_csv}")
    print(f"Metrics saved to {metrics_path}")

def main():
    parser = argparse.ArgumentParser(description="Automated MLLM Benchmarking Framework for MathVista")
    parser.add_argument("--data", default="geometry_raw.json", help="Path to cleaned dataset JSON")
    parser.add_argument("--model", required=True, help="Model name (e.g. qwen-vl-max, glm-4v)")
    parser.add_argument("--api-key", required=True, help="API key for the model")
    parser.add_argument("--base-url", default=None, help="Custom API Base URL (optional)")
    parser.add_argument("--output", default="baseline_results.csv", help="Output results CSV file")
    parser.add_argument("--limit", type=int, default=None, help="Limit number of samples for testing")
    
    args = parser.parse_args()
    
    run_benchmark(
        data_path=args.data,
        model_name=args.model,
        api_key=args.api_key,
        base_url=args.base_url,
        output_csv=args.output,
        limit=args.limit
    )

if __name__ == "__main__":
    main()
