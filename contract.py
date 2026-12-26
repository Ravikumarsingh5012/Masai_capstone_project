import json
import re

# Single Source of Truth for schema definition contract
SCHEMA_CONTRACT = {
    "reasoning": {"type": "str", "required": True},
    "customer_name": {"type": ("str", "none_type"), "required": True},
    "product": {"type": ("str", "none_type"), "required": True},
    "issue_type": {"type": "str", "required": True, "allowed": ["billing", "technical", "cancellation", "other"]},
    "urgency": {"type": "str", "required": True, "allowed": ["urgent", "normal", "low"]},
    "refund_requested": {"type": "bool", "required": True},
    "amount_inr": {"type": ("float", "int", "none_type"), "required": True}
}

def clean_for_prompt(text):
    """Remove exclamation marks and collapse duplicate whitespace into single spaces."""
    if not text:
        return ""
    cleaned = str(text).replace("!", "")
    return " ".join(cleaned.split())

def build_prompt(text, feedback=""):
    """Build prompt incorporating the single source schema contract definition and optional validation feedback."""
    cleaned_text = clean_for_prompt(text)
    
    contract_desc = (
        "Your task is to extract customer ticket details. You must respond with a single, raw, valid JSON object only. "
        "Do NOT enclose the JSON output in markdown backticks, code fences, or any other formatting wrappers.\n\n"
        "The output JSON object MUST strictly adhere to the following schema contract:\n"
        "{\n"
        "  \"reasoning\": string (one-sentence justification of your extraction),\n"
        "  \"customer_name\": string or null,\n"
        "  \"product\": string or null,\n"
        "  \"issue_type\": string (must be one of: billing, technical, cancellation, other),\n"
        "  \"urgency\": string (must be one of: urgent, normal, low),\n"
        "  \"refund_requested\": boolean (true or false),\n"
        "  \"amount_inr\": number or null\n"
        "}\n"
    )
    
    feedback_str = f"\nPREVIOUS ATTEMPT FAILURE: The previous attempt was invalid. Please resolve the following errors:\n{feedback}\n" if feedback else ""
    
    return f"{contract_desc}{feedback_str}\nMESSAGE: {cleaned_text}"

def parse(raw):
    """Strictly load JSON. Reject markdown code block wrappers (fences) as parse failures."""
    if not raw:
        raise ValueError("Empty raw string")
    
    stripped = raw.strip()
    if stripped.startswith("```") or stripped.endswith("```"):
        raise ValueError("Fenced markdown output is not allowed! Output must be a pure raw JSON string.")
        
    parsed = json.loads(stripped)
    if not isinstance(parsed, dict):
        raise ValueError("JSON root must be an object")
    return parsed

def check(result):
    """Strictly validate dict structures against SCHEMA_CONTRACT types and rules."""
    problems = []
    for field, rules in SCHEMA_CONTRACT.items():
        if field not in result:
            problems.append(f"{field}_missing")
            continue
            
        val = result[field]
        allowed_types = rules["type"]
        if not isinstance(allowed_types, tuple):
            allowed_types = (allowed_types,)
            
        # Type checking against contract definition
        type_match = False
        for t in allowed_types:
            if t == "str" and isinstance(val, str):
                type_match = True
            elif t == "bool" and isinstance(val, bool):
                type_match = True
            elif t == "none_type" and val is None:
                type_match = True
            elif t == "int" and isinstance(val, int) and not isinstance(val, bool):
                type_match = True
            elif t == "float" and isinstance(val, (float, int)) and not isinstance(val, bool):
                type_match = True
                
        if not type_match:
            problems.append(f"{field}_type_invalid")
            continue
            
        # Allowed lists validation check
        if "allowed" in rules and val not in rules["allowed"]:
            problems.append(f"{field}_value_invalid")
            
    return problems
