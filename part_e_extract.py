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
