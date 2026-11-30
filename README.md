# Credit Risk Decisioning Engine

**Which personal-loan applicants should an Indian bank approve, and is Account Aggregator
bank-statement data worth paying for?**

🔗 **Live app:** [https://samarth-credit-risk.streamlit.app/] · 📓 **Notebook:** [`notebooks/credit_risk_engine.ipynb`](notebooks/credit_risk_engine.ipynb)

An end-to-end credit decisioning system: risk model, approval policy, business case, and a
deployed app with explainable decisions, counter-offers and an RBI-style Key Facts Statement.

---

## Results (15,000 held-out test applicants)

| Finding | Result |
|---|---|
| Model vs bank rule (CIBIL ≥ 700 & FOIR ≤ 60%) at the same 50.8% approval | Defaults **2.30% → 0.96% (−58%)** |
| Policy: 60% FOIR cap + profit-max cut-off (PD ≤ 18.5%, chosen on training data) | Approves **75.0%** vs 50.8%, profit **₹29.8 Cr → ₹51.0 Cr (+71%)** |
| Adding 6 bank-statement (Account Aggregator) features | Gini **0.71 → 0.76**; defaults **−20%** at constant 75% approval |
| Account Aggregator business case | Net gain **₹2.24 Cr** per 15K applicants; break-even **₹1,524 per data pull** vs ₹30 cost |
| Risk bands | **51.6%** auto-approved at 1.2% default; 25% declined (incl. FOIR cap) |
| Fairness | Approval ratio **≥ 0.90** for every city tier, age group and employment type |

**Recommendation:** replace the manual CIBIL/FOIR rule with the model, keep a 60% FOIR cap,
approve up to an 18.5% predicted default probability, and buy Account Aggregator data.
This approves 48% more applicants and projects 71% more profit.

---

## What the app does

| Feature | Why it matters |
|---|---|
| **Eligibility checks** (age 21–60, income ≥ ₹20,000, job stability / business vintage) | Mirrors published lender criteria; ineligible applications are not scored |
| **60% FOIR policy cap** | Affordability rule in line with lender practice (50–60%); the model alone approved a 92% FOIR case in testing |
| **Predicted default probability + 3 bands** | Auto-approve (PD ≤ 3%), approve with review and +1.5% risk premium, decline (PD > 18.5%) |
| **Reason codes** | Shown only when the model says a factor moved the risk **and** the actual value crosses a stated threshold; city, age and employment type are never used as reasons |
| **Counter-offer** | For declines, the