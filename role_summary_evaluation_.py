# role_summary_evaluator_april.py
# Run: python role_summary_evaluator_april.py

from rouge_score import rouge_scorer
from bert_score import score
import numpy as np
import pandas as pd
import time

def evaluate_summary(reference, generated, human_score=None):
    """Evaluate a single summary across metrics."""
    start_time = time.time()

    # --- ROUGE Metrics ---
    scorer = rouge_scorer.RougeScorer(['rouge1', 'rouge2', 'rougeL'], use_stemmer=True)
    rouge_scores = scorer.score(reference, generated)

    rouge1 = rouge_scores['rouge1'].fmeasure
    rouge2 = rouge_scores['rouge2'].fmeasure
    rougel = rouge_scores['rougeL'].fmeasure

    # --- BERTScore ---
    P, R, F1 = score([generated], [reference], lang="en", verbose=False)
    bert_f1 = F1.mean().item()

    # --- Compression Efficiency ---
    comp_ratio = len(generated.split()) / len(reference.split()) if len(reference.split()) else 1
    compression_eff = 1 - abs(comp_ratio - 0.3)  # ideal compression ratio ≈ 0.3 (70% shorter)

    # --- Combine Automatic Metrics ---
    auto_avg = np.mean([rougel, bert_f1, compression_eff])

    # --- Combine Human Evaluation (if given) ---
    final_eff = 0.5 * auto_avg + 0.5 * human_score if human_score else auto_avg

    runtime = time.time() - start_time
    return {
        "ROUGE-1": rouge1,
        "ROUGE-2": rouge2,
        "ROUGE-L": rougel,
        "BERTScore": bert_f1,
        "CompressionEff": compression_eff,
        "HumanScore": human_score if human_score else np.nan,
        "Efficiency": final_eff,
        "Runtime(s)": runtime
    }

if __name__ == "__main__":
    print("\n🚀 ROLE-BASED SUMMARY EVALUATION STARTED (APRIL REPORT)...\n")

    # ✅ REFERENCE SUMMARY — manually written from April.pdf
    reference_summary = """April 2025 marked the soft launch milestone for the AI-Powered Customer Support Chatbot,
signaling its transition from internal testing to real-world usage. The chatbot performed reliably
across thousands of sessions, demonstrating its technical maturity and readiness for full-scale
deployment. However, the month also revealed growing operational and human risks, particularly
relating to developer fatigue and cloud cost management. Internal sentiment declined by 12% due to
debugging strain, while user satisfaction improved to 4.3/5 in pilot surveys. Risk detection flagged
rising infrastructure costs and emotional strain as moderate to high. Management initiated proactive
steps including workload balancing and budget optimization. April concluded with a stable, partially
deployed system and key priorities for May focusing on morale recovery and cost containment before
the full-scale June launch."""

    # ✅ YOUR MODEL’S GENERATED SUMMARIES
    generated_summaries = {
        "Developer": """From the developer’s perspective, AI-Powered Customer Support Chatbot System made significant technical advances this month. Optimized model accuracy remained below 3%, and expanded test coverage resulted in a faster, more stable release. Performance bottlenecks under concurrent users were resolved through refactored APIs and internal user satisfaction averaged 4.4/5. Key priorities for next month include retraining with fresh data.""",

        "Manager": """For management, AI-Powered Customer Support Chatbot System progressed on schedule with clear milestones. Budget variance remained below 3%, and sprint deliverables aligned with client KPIs. The team handled operational risks effectively while maintaining morale through weekly sync meetings. The manager’s focus turned to preparing for pilot deployment and establishing the user satisfaction base. The bot’s maturity has stabilized near 89.0%.""",

        "Overall": """Overall, the AI-Powered Customer Support Chatbot System initiative demonstrated technical maturity and organizational cohesion. Backend latency dropped by 0.8s on average, model accuracy stabilized near 89.0%, and internal user satisfaction averaged 4.4/5. Key priorities for next month include retraining with fresh data and enhancing user experience through improved model stability."""
    }

    # ✅ Optional human evaluation scores (0–1)
    human_scores = {
        "Developer": 0.86,
        "Manager": 0.88,
        "Overall": 0.87
    }

    # ✅ Evaluate all roles
    results = []
    for role, gen_text in generated_summaries.items():
        print(f"🧩 Evaluating {role} summary...")
        metrics = evaluate_summary(reference_summary, gen_text, human_scores.get(role))
        metrics["Role"] = role
        results.append(metrics)

    # ✅ Convert results to DataFrame
    df = pd.DataFrame(results)
    df = df[["Role", "ROUGE-1", "ROUGE-2", "ROUGE-L", "BERTScore", "CompressionEff", "HumanScore", "Efficiency", "Runtime(s)"]]

    print("\n📊 FINAL ROLE COMPARISON\n", "-" * 80)
    print(df.to_string(index=False))
    print("\n✅ Evaluation Completed Successfully!\n")

    # Save to CSV for report inclusion
    df.to_csv("role_summary_evaluation_results_april.csv", index=False)
    print("📁 Results saved to: role_summary_evaluation_results_april.csv")
