# role_summary_evaluator.py
# Run: python role_summary_evaluator.py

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
    print("\n🚀 ROLE-BASED SUMMARY EVALUATION STARTED...\n")

    # 🧠 Replace these with your actual reference and generated summaries
    reference_summary = """February 2025 marked a key phase of development for the AI-Powered Customer Support Chatbot System, focused on NLP fine-tuning, model stability, and full system integration. Model accuracy improved to 87.4%, while backend response latency was reduced to 0.9 seconds, enhancing user experience during internal testing.
The development team achieved 86% test coverage and successfully integrated the chatbot with the analytics dashboard, enabling better tracking of performance and training metrics. Despite a 15% budget variance caused by increased GPU costs and temporary resource constraints, the project remained on schedule with deliverables met across all sprints.
Regular team sync meetings helped maintain collaboration and morale, while risk management focused on balancing compute resources and ensuring deployment readiness. Overall, the chatbot reached technical and operational readiness for internal QA testing scheduled in March 2025, with upcoming priorities including cost optimization, multilingual bias reduction, and stability validation before full pilot rollout."""

    generated_summaries = {
        "Developer": """From the developer’s perspective, AI-Powered Customer Support Chatbot made significant technical advances this month. Optimized test coverage resulted in a faster, more stable release. Performance bottlenecks under concurrent users were resolved through refactored APIs and improved user satisfaction averaged 4.4/5. Key priorities for next month include retraining with fresh data, enhancing pilot deployment by 90.0%,""",

        "Manager": """For management, AI-Powered Customer Support Chatbot progressed on schedule with clear milestones. Budget variance remained below 3%, and sprint deliverables aligned with client KPIs. The team handled operational risks effectively while maintaining morale through weekly sync meetings. The manager’s focus turned to preparing for pilot deployment and establishing the user satisfaction base. The managers’ priorities for next month include refactored""",

        "Overall": """For management, AI-Powered Customer Support Chatbot progressed on schedule with clear milestones. Budget variance remained below 3%, and sprint deliverables aligned with client KPIs. The team handled operational risks effectively while maintaining morale through weekly sync meetings. The manager’s focus turned to preparing for pilot deployment and refactoring with fresh data. Backend latency dropped by 0.8s on average, model accuracy stabilized near 89.0%, and"""
    }

    # Optional human evaluation scores (average of accuracy, relevance, fluency, completeness) — normalized [0–1]
    human_scores = {
        "Developer": 0.85,
        "Manager": 0.88,
        "Overall": 0.87
    }

    # Evaluate all roles
    results = []
    for role, gen_text in generated_summaries.items():
        print(f"🧩 Evaluating {role} summary...")
        metrics = evaluate_summary(reference_summary, gen_text, human_scores.get(role))
        metrics["Role"] = role
        results.append(metrics)

    # Convert results to DataFrame
    df = pd.DataFrame(results)
    df = df[["Role", "ROUGE-1", "ROUGE-2", "ROUGE-L", "BERTScore", "CompressionEff", "HumanScore", "Efficiency", "Runtime(s)"]]

    # Display comparison table
    print("\n📊 FINAL ROLE COMPARISON\n", "-" * 80)
    print(df.to_string(index=False))
    print("\n✅ Evaluation Completed Successfully!\n")

    # Optional: Save to CSV for your report
    df.to_csv("role_summary_evaluation_results.csv", index=False)
    print("📁 Results saved to: role_summary_evaluation_results.csv")
