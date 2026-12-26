import pandas as pd
import numpy as np

SCHEMA = {
    "subscriber_id": {"type": "str", "required": True},
    "plan_id": {"type": "str", "required": True, "allowed": ["P01", "P02", "P03", "P04", "P05", "P06", "P07", "P08"]},
    "contract": {"type": "str", "required": True, "allowed": ["month-to-month", "one-year", "two-year"]},
    "tenure_months": {"type": "int", "required": True, "min": 1, "max": 72},
    "monthly_charges_inr": {"type": "float", "required": True, "min": 1, "max": 3000},
    "support_calls_30d": {"type": "int", "required": True, "min": 0, "max": 20},
    "autopay": {"type": "str", "required": True, "allowed": ["Yes", "No"]},
}

def safe_int(val):
    try:
        s = str(val).strip()
        if s in ("", "NA", "null", "None"):
            return None
        return int(float(s))
    except (ValueError, TypeError):
        return None

def safe_float(val):
    try:
        s = str(val).strip()
        if s in ("", "NA", "null", "None"):
            return None
        return float(s)
    except (ValueError, TypeError):
        return None

def validate_record(record, schema):
    """Validate a single row record (dict with string values) against schema rules.
    Returns a list of (field, rule) pairs specifying violations.
    """
    violations = []
    for field, rules in schema.items():
        raw_val = record.get(field)
        val_str = str(raw_val).strip() if raw_val is not None else ""
        
        # 1. required check
        if val_str in ("", "NA", "null", "None"):
            if rules.get("required"):
                violations.append((field, "required"))
            continue
            
        # 2. type check
        expected_type = rules.get("type")
        parsed_val = None
        if expected_type == "int":
            parsed_val = safe_int(raw_val)
            if parsed_val is None:
                violations.append((field, "type"))
                continue
        elif expected_type == "float":
            parsed_val = safe_float(raw_val)
            if parsed_val is None:
                violations.append((field, "type"))
                continue
        else:
            parsed_val = str(raw_val)
            
        # 3. min check
        if "min" in rules:
            if parsed_val < rules["min"]:
                violations.append((field, "min"))
                
        # 4. max check
        if "max" in rules:
            if parsed_val > rules["max"]:
                violations.append((field, "max"))
                
        # 5. allowed check
        if "allowed" in rules:
            if parsed_val not in rules["allowed"]:
                violations.append((field, "allowed"))
                
    return violations
