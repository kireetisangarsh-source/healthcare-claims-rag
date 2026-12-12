"""Read-only allowlisted lookup for synthetic records."""
import json
import re
from src.claims_analysis import get_claim_details

PATTERN = re.compile(r"\bCLM[0-9]{4,12}\b", re.IGNORECASE)


def record_evidence(question):
    ids = list(dict.fromkeys(x.upper() for x in PATTERN.findall(question)))
    if not ids:
        return []
    if len(ids) > 1:
        raise ValueError("Ask about one record at a time.")
    record_id = ids[0]
    record = get_claim_details(record_id)
    if record is None:
        return [(f"record:{record_id}", "No matching synthetic record was found.")]
    safe = {k: v for k, v in record.items() if k not in {
        "patient_id", "provider_id", "applicant_id", "customer_id", "name"
    }}
    return [(f"record:{record_id}", json.dumps(safe, default=str, allow_nan=False))]
