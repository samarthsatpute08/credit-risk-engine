import json
import os
from datetime import date

import joblib
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Credit Risk Decisioning Engine", layout="wide")


@st.cache_resource
def load(model_mtime, metrics_mtime):
    return joblib.load("artifacts/credit_model.joblib"), json.load(open("artifacts/metrics.json"))


B, M = load(os.path.getmtime("artifacts/credit_model.joblib"),
            os.path.getmtime("artifacts/metrics.json"))
model = B["model"]
pre = model.named_steps["prep"]

# ---------------- Policy settings (assumptions, also shown in "How it works") ----------------
FEE_PCT = 0.02          # processing fee as % of loan (assumption)
GST_ON_FEE = 0.18   
FOIR_KNOCKOUT = 0.60    # policy cap: decline above this (lender practice: 50-60%)    # GST on processing fee
FOIR_CAP = 0.50         # FOIR limit used for counter-offers (industry range 40-60%)
MIN_INCOME = 20_000     # minimum monthly income
MEDIUM_PREMIUM = 1.5    # extra % p.a. for the medium-risk band (risk-based pricing)
MIN_LOAN = 50_000


def emi(principal, annual_rate, n):
    r = annual_rate / 1200
    return principal * r * (1 + r) ** n / ((1 + r) ** n - 1)


def apr_pct(net_disbursed, monthly_emi, n):
    """Annualised rate at which the EMIs repay the amount actually received (includes fees)."""
    lo, hi = 1e-6, 0.10
    for _ in range(100):
        mid = (lo + hi) / 2
        pv = monthly_emi * (1 - (1 + mid) ** -n) / mid
        lo, hi = (mid, hi) if pv > net_disbursed else (lo, mid)
    return mid * 12 * 100


st.title("Credit Risk Decisioning Engine")
st.caption("Personal-loan approval engine trained on a simulated 50,000-applicant Indian loan book "
           "calibrated to RBI data. Built by Samarth Satpute.")

tab1, tab2, tab3, tab4 = st.tabs(["Score an applicant", "Policy & business impact", "Model card", "How it works"])

# =============================== TAB 1 ===============================
with tab1:
    c1, c2, c3 = st.columns(3)
    with c1:
        st.subheader("Applicant")
        age = st.number_input("Age", 18, 70, 32)
        employment_type = st.selectbox("Employment type", ["Salaried-Private", "Salaried-Govt", "Self-Employed"])
        is_self = employment_type == "Self-Employed"
        city_tier = st.selectbox("City tier", [1, 2, 3])
        monthly_income = st.number_input("Monthly income (₹)", 5_000, 1_000_000, 60_000, step=5_000)
        years_at_job = st.number_input("Business vintage (years)" if is_self else "Years at current job",
                                       0.0, 35.0, 3.0, step=0.5)
    with c2:
        st.subheader("Credit bureau")
        ntc = st.checkbox("New to credit (no CIBIL score)")
        cibil = np.nan if ntc else st.slider("CIBIL score", 300, 900, 730)
        active_lenders = st.number_input("Active lenders", 0, 10, 1)
        delinq = st.number_input("Late payments in last 12 months", 0, 3, 0)
        existing_emi = st.number_input("Existing EMIs per month (₹)", 0, 500_000, 5_000, step=1_000)
    with c3:
        st.subheader("Loan request")
        loan_purpose = st.selectbox("Purpose", ["Home Renovation", "Consumer Durables", "Wedding", "Medical",
                                                "Education", "Travel", "Debt Consolidation"])
        loan_amount = st.number_input("Loan amount (₹)", MIN_LOAN, 2_500_000, 400_000, step=25_000)
        tenure = st.selectbox("Tenure (months)", [12, 24, 36, 48, 60], index=2)

    use_aa = st.toggle("Bank-statement data available (Account Aggregator)", value=True)
    typical = {"Self-Employed": {"reg": 0.57, "vol": 0.40},
               "Salaried-Private": {"reg": 0.82, "vol": 0.15},
               "Salaried-Govt": {"reg": 0.82, "vol": 0.15}}[employment_type]
    aa = {k: np.nan for k in B["aa_num"]}
    if use_aa:
        st.caption(f"Starting values show a typical {employment_type} bank statement. "
                   "Adjust to the applicant's actual data.")
        a1, a2, a3 = st.columns(3)
        aa["salary_regularity"] = a1.slider("Salary/income credit regularity", 0.0, 1.0, typical["reg"],
                                            key=f"reg_{employment_type}")
        aa["avg_balance_to_income"] = a1.number_input("Avg month-end balance ÷ income", 0.0, 10.0, 0.5, step=0.1)
        aa["income_volatility"] = a2.slider("Income volatility (month-to-month swing)", 0.0, 1.0, typical["vol"],
                                            key=f"vol_{employment_type}")
        aa["emi_bounces_6m"] = a2.number_input("EMI bounces (6 months)", 0, 10, 0)
        aa["lending_app_credits_3m"] = a3.number_input("Instant-loan app credits (3 months)", 0, 10, 0)
        aa["spend_to_income"] = a3.slider("Spend ÷ income", 0.2, 1.5, 0.7)
    else:
        st.info("Without bank-statement data, typical (median) values are assumed for those features.")

    cib_f = 700 if ntc else cibil
    base_rate = float(np.clip(10.5 + (800 - cib_f) / 40 + (2 if ntc else 0), 10.5, 24))

    def assess(amount, n):
        e = emi(amount, base_rate, n)
        f = (existing_emi + e) / monthly_income
        row = pd.DataFrame([{
            "age": age, "monthly_income": monthly_income, "years_at_job": years_at_job, "cibil_score": cibil,
            "is_new_to_credit": int(ntc), "active_lenders": min(active_lenders, 5), "delinquencies_12m": delinq,
            "existing_emi": existing_emi, "loan_amount": amount, "tenure_months": n, "new_emi": e, "foir": f,
            **aa, "employment_type": employment_type, "loan_purpose": loan_purpose, "city_tier": city_tier}])
        return e, f, model.predict_proba(row)[:, 1][0], row

    new_emi, foir, pd_, row = assess(loan_amount, tenure)

    # ---- 1. Eligibility pre-checks (published lender criteria) ----
    checks = [
        ("Age between 21 and 60", 21 <= age <= 60),
        (f"Monthly income at least ₹{MIN_INCOME:,}", monthly_income >= MIN_INCOME),
        ("Business vintage of 2+ years" if is_self else "Job stability of 6+ months",
         years_at_job >= (2 if is_self else 0.5)),
    ]
    eligible = all(ok for _, ok in checks)

    # ---- 2. Decision ----
    if not eligible:
        decision, why = "NOT ELIGIBLE", "Fails basic eligibility rules, so the application is not scored."
    elif foir > FOIR_KNOCKOUT:
        decision, why = "DECLINE", (f"Policy rule: total EMIs would take {foir:.0%} of income, "
                                    f"above the {FOIR_KNOCKOUT:.0%} cap.")
    elif pd_ > B["cutoff"]:
        decision, why = "DECLINE", f"Predicted default probability above the {B['cutoff']:.0%} cut-off."
    elif pd_ > B["low_cut"]:
        decision, why = "APPROVE WITH REVIEW", f"Medium risk: manual review and +{MEDIUM_PREMIUM}% risk premium."
    else:
        decision, why = "AUTO-APPROVE", "Low risk."

    # ---- 3. Counter-offer for declines: largest amount within the FOIR cap that passes the cut-off ----
    offer = None
    if eligible and decision == "DECLINE":
        room = FOIR_CAP * monthly_income - existing_emi
        r = base_rate / 1200
        for n in sorted({tenure, 60}):
            if room <= 0:
                break
            amt = min(loan_amount, room * (1 - (1 + r) ** -n) / r)
            while amt >= MIN_LOAN:
                amt_r = int(amt // 10_000 * 10_000)
                e2, f2, p2, _ = assess(amt_r, n)
                if f2 <= FOIR_CAP and p2 <= B["cutoff"]:
                    offer = {"amount": amt_r, "tenure": n, "emi": e2, "foir": f2, "pd": p2}
                    break
                amt *= 0.9
            if offer:
                break

    # ---- Results ----
    st.divider()
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Decision", decision)
    m2.metric("Predicted default probability", f"{pd_:.1%}" if eligible else "Not scored")
    m3.metric("FOIR (all EMIs ÷ income)", f"{foir:.0%}")
    m4.metric("EMI requested", f"₹{new_emi:,.0f}")
    {"AUTO-APPROVE": st.success, "APPROVE WITH REVIEW": st.warning,
     "DECLINE": st.error, "NOT ELIGIBLE": st.error}[decision](why)

    with st.expander("Eligibility checks", expanded=not eligible):
        for label_, ok in checks:
            st.write(("✅ " if ok else "❌ ") + label_)

    # ---- 4. Reason codes: model direction + actual value crosses a business threshold ----
    xt = pre.transform(row)
    xt = xt.toarray()[0] if hasattr(xt, "toarray") else np.asarray(xt)[0]
    contrib = pd.Series(B["coef"] * (xt - B["mean_t"])).groupby(np.array(B["orig"])).sum()
    inc = monthly_income
    RULES = {
        "cibil_score": ("Low credit score (below 700)", (not ntc) and cibil < 700,
                        "Good credit score (750+)", (not ntc) and cibil >= 750),
        "is_new_to_credit": ("No credit history", ntc, None, False),
        "foir": ("High EMI burden: FOIR above 50%", foir > 0.5,
                 "Manageable EMI burden: FOIR 40% or less", foir <= 0.4),
        "delinquencies_12m": ("Recent late payments", delinq >= 1,
                              "Clean repayment record (12 months)", delinq == 0 and not ntc),
        "active_lenders": ("Too many active lenders (3+)", active_lenders >= 3,
                           "Few active lenders", active_lenders <= 1),
        "existing_emi": ("High existing EMIs (over 30% of income)", existing_emi / inc > 0.30,
                         "Low existing EMIs", existing_emi / inc <= 0.10),
        "new_emi": ("High EMI on this loan (over 40% of income)", new_emi / inc > 0.40,
                    "Affordable EMI on this loan", new_emi / inc <= 0.20),
        "loan_amount": ("Large loan relative to income", loan_amount > 12 * inc,
                        "Moderate loan size for income", loan_amount <= 6 * inc),
        "monthly_income": ("Low income", inc < 25_000, "Strong income", inc >= 100_000),
        "years_at_job": ("Short time in current job (under 1 year)", years_at_job < 1,
                         "Stable job tenure (3+ years)", years_at_job >= 3),
        "loan_purpose": ("Higher-risk loan purpose", loan_purpose in ("Debt Consolidation", "Travel"),
                         "Lower-risk loan purpose", loan_purpose in ("Home Renovation", "Education", "Consumer Durables")),
    }
    if use_aa:
        RULES.update({
            "salary_regularity": (f"Irregular income credits ({aa['salary_regularity']:.0%} on time)",
                                  aa["salary_regularity"] < 0.6,
                                  f"Regular income credits ({aa['salary_regularity']:.0%} on time)",
                                  aa["salary_regularity"] >= 0.8),
            "avg_balance_to_income": ("Low bank balance buffer", aa["avg_balance_to_income"] < 0.3,
                                      "Healthy bank balance buffer", aa["avg_balance_to_income"] >= 0.6),
            "income_volatility": (f"Volatile monthly income (swings about {aa['income_volatility']:.0%})",
                                  aa["income_volatility"] > 0.3,
                                  f"Stable monthly income (swings about {aa['income_volatility']:.0%})",
                                  aa["income_volatility"] <= 0.15),
            "emi_bounces_6m": ("Recent EMI bounces", aa["emi_bounces_6m"] >= 1,
                               "No EMI bounces (6 months)", aa["emi_bounces_6m"] == 0),
            "lending_app_credits_3m": ("Borrowing from instant-loan apps", aa["lending_app_credits_3m"] >= 1,
                                       "No instant-loan app borrowing", aa["lending_app_credits_3m"] == 0),
            "spend_to_income": ("High spending vs income", aa["spend_to_income"] > 0.85,
                                "Controlled spending", aa["spend_to_income"] <= 0.6),
        })

    def pick(side):
        items = []
        for f, val in contrib.items():
            if f not in RULES:
                continue
            risk_lab, risk_ok, good_lab, good_ok = RULES[f]
            if side == "risk" and val > 0 and risk_ok:
                items.append((val, risk_lab))
            if side == "good" and val < 0 and good_ok and good_lab:
                items.append((-val, good_lab))
        return [lab for _, lab in sorted(items, reverse=True)[:3]]

    if eligible:
        risks, goods = pick("risk"), pick("good")
        if foir > FOIR_KNOCKOUT:
            risks = [f"EMIs would take {foir:.0%} of income (policy cap {FOIR_KNOCKOUT:.0%})"] + \
                    [x for x in risks if not x.startswith("High EMI burden")][:2]
    else:
        risks, goods = [lab for lab, ok in checks if not ok], []

    left, right = st.columns(2)
    with left:
        st.subheader("Top risk factors" if eligible else "Eligibility rules not met")
        if not risks:
            st.write("No major risk factors.")
        for x in risks:
            st.write(f"🔺 {x}")
    with right:
        st.subheader("What works in their favour")
        if not goods:
            st.write("No strong positives." if eligible else "Not assessed.")
        for x in goods:
            st.write(f"✅ {x}")

    # ---- 5. Counter-offer ----
    if offer:
        st.info(f"**Counter-offer:** ₹{offer['amount']:,} over {offer['tenure']} months "
                f"(EMI ₹{offer['emi']:,.0f}, FOIR {offer['foir']:.0%}, predicted default {offer['pd']:.1%}) "
                "passes both the FOIR cap and the risk cut-off.")
    elif eligible and decision == "DECLINE":
        st.write("No smaller loan fits within the 50% FOIR cap and the risk cut-off.")

    # ---- 6. Key Facts Statement (RBI KFS / APR) for approvals or counter-offers ----
    kfs = None
    if decision in ("AUTO-APPROVE", "APPROVE WITH REVIEW") or offer:
        amt_k = loan_amount if not offer else offer["amount"]
        n_k = tenure if not offer else offer["tenure"]
        rate_k = base_rate + (MEDIUM_PREMIUM if decision == "APPROVE WITH REVIEW" else 0)
        emi_k = emi(amt_k, rate_k, n_k)
        fee_k = amt_k * FEE_PCT * (1 + GST_ON_FEE)
        kfs = {"Loan amount": f"₹{amt_k:,.0f}", "Tenure": f"{n_k} months",
               "Interest rate (fixed)": f"{rate_k:.2f}% p.a.",
               "Processing fee incl. GST": f"₹{fee_k:,.0f}",
               "Net amount disbursed": f"₹{amt_k - fee_k:,.0f}", "Monthly EMI": f"₹{emi_k:,.0f}",
               "Total interest": f"₹{emi_k * n_k - amt_k:,.0f}", "Total amount repaid": f"₹{emi_k * n_k:,.0f}",
               "APR (interest + fees, annualised)": f"{apr_pct(amt_k - fee_k, emi_k, n_k):.2f}%"}
        st.subheader("Key Facts Statement (summary)")
        st.table(pd.DataFrame(kfs.items(), columns=["Item", "Value"]).set_index("Item"))
        st.caption("Illustrative KFS. Processing fee of 2% + GST is an assumption.")

    # ---- 7. Written decision letter (RBI Fair Practices Code: reasons in writing) ----
    st.subheader("Decision letter")
    ref = f"APP-{abs(hash((age, monthly_income, loan_amount, tenure, str(cibil)))) % 1_000_000:06d}"
    lines = [f"Date: {date.today():%d %B %Y}", f"Application reference: {ref}", "", "Dear Applicant,", ""]
    if decision in ("AUTO-APPROVE", "APPROVE WITH REVIEW"):
        lines += [f"We are pleased to approve in principle your personal loan of {kfs['Loan amount']} over "
                  f"{kfs['Tenure']} at {kfs['Interest rate (fixed)']} (APR {kfs['APR (interest + fees, annualised)']}).",
                  "The enclosed Key Facts Statement lists all charges. No other fees apply without your consent."]
        if decision == "APPROVE WITH REVIEW":
            lines += ["Final sanction is subject to a short review by our credit team."]
    else:
        reason_word = "eligibility rules" if decision == "NOT ELIGIBLE" else "reasons"
        lines += [f"Thank you for applying for a personal loan of ₹{loan_amount:,} over {tenure} months. "
                  f"We are unable to approve it at this time. The main {reason_word}:"]
        lines += [f"  {i}. {x}" for i, x in enumerate(risks, 1)]
        if offer:
            lines += ["", f"We can instead offer ₹{offer['amount']:,} over {offer['tenure']} months "
                          f"(EMI ₹{offer['emi']:,.0f}). Please contact us if you would like to proceed."]
        lines += ["", "You can obtain a free copy of your credit report from each credit bureau once a year, "
                      "and raise a dispute with the bureau if any information is incorrect."]
    lines += ["", "For any grievance, please contact our Grievance Redressal Officer.", "",
              "(Illustrative letter generated by a portfolio project.)"]
    st.code("\n".join(lines), language=None)

# =============================== TAB 2 ===============================
with tab2:
    st.subheader(f"Approval policies on {M['test_size']:,} test applicants")
    pol = pd.DataFrame(M["policies"])
    st.dataframe(pol, hide_index=True, use_container_width=True)
    st.bar_chart(pol.set_index("Policy")["Net profit Rs Cr"])
    k1, k2, k3 = st.columns(3)
    rule, same = pol.iloc[1], pol.iloc[2]
    k1.metric("Defaults vs bank rule (same approval)", f"{same['Default % (approved)']}%",
              f"{(same['Default % (approved)'] / rule['Default % (approved)'] - 1) * 100:.0f}%",
              delta_color="inverse")
    k2.metric("Profit vs bank rule", f"₹{pol.iloc[3]['Net profit Rs Cr']} Cr",
              f"+{(pol.iloc[3]['Net profit Rs Cr'] / rule['Net profit Rs Cr'] - 1) * 100:.0f}%")
    aa_c = M["aa_case"]
    k3.metric("Bank-statement data: defaults", f"{aa_c['default_with_aa']}%",
              f"{(aa_c['default_with_aa'] / aa_c['default_bureau'] - 1) * 100:.0f}% vs bureau only",
              delta_color="inverse")
    st.subheader("Risk bands")
    st.dataframe(pd.DataFrame(M["bands"]), hide_index=True, use_container_width=True)
    st.caption(f"Account Aggregator data break-even: ₹{aa_c['breakeven_per_pull']:,} per pull vs ₹30 assumed cost.")

# =============================== TAB 3 ===============================
with tab3:
    mc = M.get("model_card")
    if not mc:
        st.warning("Model card not found. Run Cell 9 in the notebook to generate it.")
    else:
        st.subheader("Model card")
        st.table(pd.DataFrame({
            "Item": ["Version", "Trained on", "Algorithm", "Data", "Features", "Decision cut-off"],
            "Value": [mc["version"], mc["trained_on"], mc["algorithm"], mc["data"], mc["features"],
                      f"PD ≤ {mc['cutoff']:.0%} (chosen on training data for maximum profit)"]}).set_index("Item"))
        v1, v2, v3 = st.columns(3)
        v1.metric("Test AUC", mc["test_auc"])
        v2.metric("Test Gini", mc["test_gini"])
        v3.metric("Test KS", mc["test_ks"])

        st.subheader("Calibration: predicted vs actual default rate by decile")
        cal = pd.DataFrame(mc["calibration"]).set_index("decile")
        st.line_chart(cal[["avg_predicted_pd", "actual_default_rate"]])
        st.caption("Lines that overlap mean the predicted probabilities can be trusted for loss and pricing calculations.")

        st.subheader("Fairness check: approval rates by group")
        for col, title in [("city_tier", "City tier"), ("age_group", "Age group"), ("employment_type", "Employment type")]:
            st.write(f"**{title}**")
            st.dataframe(pd.DataFrame(mc["fairness"][col]), hide_index=True, use_container_width=True)
        st.caption("A ratio well below 0.8 for any group is flagged for review. City and age are model inputs "
                   "but are never used as customer-facing rejection reasons.")

        st.subheader("Limitations and monitoring")
        st.markdown("""
- **Simulated data:** results show the method, not a real bank's performance.
- **Collinearity:** employment type overlaps with bank-statement features, so it is excluded from reason codes.
- **Through-the-door data:** trained on all applicants; a real bank would correct for reject inference.
- **Monitoring plan:** track Population Stability Index (PSI) on the score distribution monthly against the
  training deciles (alert above 0.25), compare predicted vs actual defaults quarterly, and revalidate yearly.
""")

# =============================== TAB 4 ===============================
with tab4:
    st.markdown(f"""
**Question:** Which personal-loan applicants should a bank approve, and is Account Aggregator
bank-statement data worth buying?

**Decision flow**
1. **Eligibility checks:** age 21–60, income ≥ ₹{MIN_INCOME:,}, job stability ≥ 6 months
   (business vintage ≥ 2 years if self-employed).
2. **FOIR policy cap:** if total EMIs would exceed 60% of income, the application is declined
   and a smaller counter-offer within 50% is calculated.
3. **Model:** logistic regression on bureau + 6 bank-statement features (Gini 0.76), well calibrated.
4. **Bands:** PD ≤ 3% auto-approve; up to the cut-off approve with review and a +{MEDIUM_PREMIUM}% risk premium;
   above the cut-off decline.
5. **Counter-offer:** for declines, the largest amount within a {FOIR_CAP:.0%} FOIR cap that also passes the cut-off.
6. **Reason codes:** shown only when the model says a factor moved the risk **and** the applicant's actual
   value crosses a stated threshold. City, age and employment type are never shown as reasons.
7. **Key Facts Statement:** rate, fees, total cost and APR, following RBI's KFS format.
8. **Decision letter:** written reasons, as RBI's Fair Practices Code requires.

**Assumptions:** cost of funds 7.5%; interest on an average balance of 55% of the loan; LGD 65%;
₹30 per data pull; processing fee {FEE_PCT:.0%} + {GST_ON_FEE:.0%} GST. Data is simulated and calibrated
to RBI asset-quality figures. Profit figures compare policies; they are not forecasts.

**Benchmarks followed:** RBI Key Facts Statement circular (April 2024), RBI Fair Practices Code on written
rejection reasons, RBI draft Guidance on Model Risk Management (2026), published lender eligibility criteria.
""")