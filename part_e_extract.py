import os
import json
import pandas as pd
from contract import SCHEMA_CONTRACT, clean_for_prompt, build_prompt, parse, check
from mock_llm import mock_extract

def extract_ticket(ticket_id, text, max_attempts=3):
    """Extract ticket details using iterative model feedback loop up to max_attempts."""
    feedback = ""
    attempts_used = 0
    last_failure_reason = None
    
    for attempt in range(1, max_attempts + 1):
        attempts_used = attempt
        prompt = build_prompt(text, feedback=feedback)
        
        # Call mock extraction model
        response_text = mock_extract(prompt, ticket_id, attempt)
        
        # 1. Parse check
        try:
            parsed_dict = parse(response_text)
        except Exception as e:
            last_failure_reason = "parse"
            feedback = f"Your previous response was invalid: {str(e)}"
            continue
            
        # 2. Validation check
        validation_problems = check(parsed_dict)
        if validation_problems:
            last_failure_reason = "validation"
            problems_joined = ", ".join(validation_problems)
            feedback = f"Your previous response was invalid: Issues found in fields: {problems_joined}"
            continue
            
        # Successfully parsed and validated
        return {
            "ticket_id": ticket_id,
            "status": "success",
            "attempts": attempts_used,
            "data": parsed_dict
        }
        
    # Failed after maximum attempts
    return {
        "ticket_id": ticket_id,
        "status": "rejected",
        "attempts": max_attempts,
        "reason": last_failure_reason
    }

def main():
    # Load tickets dataset
    df_tickets = pd.read_csv("data/clean/tickets.csv")
    
    success_extractions = []
    rejected_tickets = []
    
    total_attempts = 0
    total_success = 0
    total_rejected = 0
    
    # Track reasons
    rejected_by_parse = 0
    rejected_by_validation = 0
    
    # Process each ticket
    for _, row in df_tickets.iterrows():
        ticket_id = row["ticket_id"]
        text = row["text"]
        
        res = extract_ticket(ticket_id, text, max_attempts=3)
        total_attempts += res["attempts"]
        
        if res["status"] == "success":
            total_success += 1
            success_extractions.append(res["data"])
        else:
            total_rejected += 1
            rejected_tickets.append({
                "ticket_id": ticket_id,
                "reason": res["reason"]
            })
            if res["reason"] == "parse":
                rejected_by_parse += 1
            else:
                rejected_by_validation += 1
                
    # Output reports
    os.makedirs("data/clean", exist_ok=True)
    with open("data/clean/ticket_extractions.json", "w", encoding="utf-8") as f:
        json.dump(success_extractions, f, indent=2)
        
    report = {
        "total_tickets": len(df_tickets),
        "successful_extractions": total_success,
        "rejected_extractions": total_rejected,
        "rejected_by_parse_error": rejected_by_parse,
        "rejected_by_validation_error": rejected_by_validation,
        "total_api_calls": total_attempts,
        "average_calls_per_ticket": round(total_attempts / len(df_tickets), 4) if len(df_tickets) > 0 else 0.0
    }
    
    os.makedirs("outputs", exist_ok=True)
    with open("outputs/extraction_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
        
    # Also export rejected cases for audits
    with open("outputs/extraction_rejected_cases.json", "w", encoding="utf-8") as f:
        json.dump(rejected_tickets, f, indent=2)
        
    print("Extraction process finished.")
    print(json.dumps(report, indent=2))

if __name__ == "__main__":
    main()

import os
import json
import pandas as pd
import numpy as np
from contract import SCHEMA_CONTRACT, clean_for_prompt, build_prompt, parse, check
from mock_llm import mock_extract

def measure_pipeline():
    # Load the first 300 tickets in ticket_id order
    df_all_tickets = pd.read_csv('data/clean/tickets.csv')
    df_all_tickets = df_all_tickets.sort_values(by='ticket_id')
    df_300 = df_all_tickets.head(300).copy()

    # 1. Prompt Cleaning Statistics
    total_chars_before = 0
    total_chars_after = 0
    for idx, row in df_300.iterrows():
        raw_text = str(row['text'])
        cleaned = clean_for_prompt(raw_text)
        total_chars_before += len(raw_text)
        total_chars_after += len(cleaned)

    reduction_pct = round(((total_chars_before - total_chars_after) / total_chars_before) * 100, 2) if total_chars_before > 0 else 0.0

    prompt_cleaning_metrics = {
        "chars_before": total_chars_before,
        "chars_after": total_chars_after,
        "reduction_pct": reduction_pct
    }

    os.makedirs('outputs', exist_ok=True)
    with open('outputs/prompt_cleaning.json', 'w', encoding='utf-8') as f:
        json.dump(prompt_cleaning_metrics, f, indent=2)

    # Helper execution wrapper to extract metrics for a given max_attempts
    def run_experiment(max_attempts):
        accepted_count = 0
        rejected_count = 0
        total_api_calls = 0
        total_prompt_chars = 0

        experiment_results = []

        for idx, row in df_300.iterrows():
            ticket_id = row['ticket_id']
            text = row['text']

            feedback = ""
            attempts_used = 0
            last_failure_reason = None
            success = False
            parsed_data = None

            for attempt in range(1, max_attempts + 1):
                attempts_used = attempt
                prompt = build_prompt(text, feedback=feedback)
                total_prompt_chars += len(prompt)
                total_api_calls += 1

                response_text = mock_extract(prompt, ticket_id, attempt)

                try:
                    parsed_dict = parse(response_text)
                except Exception as e:
                    last_failure_reason = "parse"
                    feedback = f"Your previous response was invalid: {str(e)}"
                    continue

                validation_problems = check(parsed_dict)
                if validation_problems:
                    last_failure_reason = "validation"
                    problems_joined = ", ".join(validation_problems)
                    feedback = f"Your previous response was invalid: Issues found in fields: {problems_joined}"
                    continue

                success = True
                parsed_data = parsed_dict
                break

            if success:
                accepted_count += 1
                experiment_results.append({
                    "ticket_id": ticket_id,
                    "status": "success",
                    "attempts": attempts_used,
                    "failure_reason": "",
                    "issue_type": parsed_data.get("issue_type", ""),
                    "urgency": parsed_data.get("urgency", "")
                })
            else:
                rejected_count += 1
                experiment_results.append({
                    "ticket_id": ticket_id,
                    "status": "rejected",
                    "attempts": max_attempts,
                    "failure_reason": last_failure_reason,
                    "issue_type": "",
                    "urgency": ""
                })

        mean_attempts = round(total_api_calls / 300, 4)
        return accepted_count, rejected_count, mean_attempts, total_prompt_chars, experiment_results

    # Run experiments for max_attempts = 1, 2, and 3
    acc1, rej1, mean1, chars1, res1 = run_experiment(1)
    acc2, rej2, mean2, chars2, res2 = run_experiment(2)
    acc3, rej3, mean3, chars3, res3 = run_experiment(3)

    # 2. Save outputs/extraction_tradeoff.csv
    tradeoff_rows = [
        {"max_attempts": 1, "accepted": acc1, "rejected": rej1, "mean_attempts": mean1, "prompt_chars": chars1},
        {"max_attempts": 2, "accepted": acc2, "rejected": rej2, "mean_attempts": mean2, "prompt_chars": chars2},
        {"max_attempts": 3, "accepted": acc3, "rejected": rej3, "mean_attempts": mean3, "prompt_chars": chars3}
    ]
    df_tradeoff = pd.DataFrame(tradeoff_rows)
    df_tradeoff.to_csv('outputs/extraction_tradeoff.csv', index=False)

    # 3. Save outputs/extraction_results.csv for max_attempts=2
    df_res2 = pd.DataFrame(res2)
    df_res2.to_csv('outputs/extraction_results.csv', index=False)

    # 4. Compute outputs/extraction_quality.json based on max_attempts=2 results
    # Category mapping contract: billing -> billing, router/roaming/sim -> technical, cancellation -> cancellation, other -> other
    cat_mapping = {
        "billing": "billing",
        "router": "technical",
        "roaming": "technical",
        "sim": "technical",
        "cancellation": "cancellation",
        "other": "other"
    }

    agreements = 0
    total_accepted_evaluated = 0

    # Build lookup of category for actual ticket
    category_lookup = df_300.set_index('ticket_id')['category'].to_dict()

    for res in res2:
        if res['status'] == 'success':
            total_accepted_evaluated += 1
            actual_category = category_lookup.get(res['ticket_id'])
            predicted_issue_type = res['issue_type']
            mapped_actual = cat_mapping.get(actual_category)

            if mapped_actual == predicted_issue_type:
                agreements += 1

    agreement_share = round(agreements / total_accepted_evaluated, 4) if total_accepted_evaluated > 0 else 0.0

    quality_metrics = {
        "accepted": total_accepted_evaluated,
        "issue_type_agreement": agreement_share
    }

    with open('outputs/extraction_quality.json', 'w', encoding='utf-8') as f:
        json.dump(quality_metrics, f, indent=2)

    print("Tradeoff study run complete. Outputs generated.")
    print("--- Tradeoff Dataframe preview ---")
    display(df_tradeoff)
    print("\n--- Quality Metrics ---")
    print(json.dumps(quality_metrics, indent=2))

if __name__ == '__main__':
    measure_pipeline()
