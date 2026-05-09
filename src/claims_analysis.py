import pandas as pd


def get_claim_details(claim_id):
    df = pd.read_csv("data/claims_data.csv")

    claim = df[df["claim_id"].str.upper() == claim_id.upper()]

    if claim.empty:
        return None

    return claim.to_dict(orient="records")[0]


def calculate_kpis():
    df = pd.read_csv("data/claims_data.csv")

    total_claims = len(df)
    approved_claims = len(df[df["claim_status"] == "Approved"])
    denied_claims = len(df[df["claim_status"] == "Denied"])
    pending_claims = len(df[df["claim_status"] == "Pending"])

    approval_rate = round((approved_claims / total_claims) * 100, 2)
    denial_rate = round((denied_claims / total_claims) * 100, 2)
    pending_rate = round((pending_claims / total_claims) * 100, 2)

    total_billed = df["billed_amount"].sum()
    total_approved = df["approved_amount"].sum()
    reimbursement_variance = total_billed - total_approved

    return {
        "total_claims": total_claims,
        "approved_claims": approved_claims,
        "denied_claims": denied_claims,
        "pending_claims": pending_claims,
        "approval_rate": approval_rate,
        "denial_rate": denial_rate,
        "pending_rate": pending_rate,
        "total_billed": total_billed,
        "total_approved": total_approved,
        "reimbursement_variance": reimbursement_variance
    }


def load_claims_data():
    return pd.read_csv("data/claims_data.csv")