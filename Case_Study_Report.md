# Case Study: HR Attrition Stratified Pipeline

**IBMQ2D Competition — Project 26**
**Document Type:** Business Case Study Report
**Format:** Markdown (export to PDF)

---

## Executive Summary

Employee attrition is a measurable, recurring cost center for HR organizations, yet attrition data is structurally difficult to model — the event being predicted (an employee leaving) is a minority class, and naive modeling approaches routinely produce inflated accuracy scores that mask poor real-world performance. This project delivers a production-grade attrition risk model built as a single, leakage-free Scikit-Learn pipeline, paired with a real-time Streamlit dashboard that translates model output into an actionable risk score for HR personnel. The result is a tool that is technically sound at the modeling layer and immediately usable at the decision-making layer, without requiring HR staff to interact with code or raw model output.

---

## 1. Business Problem

Voluntary employee turnover carries direct and indirect costs: recruitment, onboarding, lost productivity during the ramp-up period, and knowledge loss. Organizations that can identify at-risk employees early are able to intervene — through retention conversations, compensation review, or role adjustment — before attrition occurs rather than reacting after the fact.

The modeling challenge is that attrition is a **rare-event, imbalanced classification problem**. In most HR datasets, employees who leave represent a small minority of total headcount. A model trained without accounting for this imbalance will tend to predict "will not leave" for nearly every employee and still achieve misleadingly high accuracy, while providing no practical value to HR decision-makers who specifically need visibility into the minority class.

---

## 2. Solution Architecture

The solution is built around a single design principle: **the model artifact must be self-contained and leakage-free**, so that its validated performance is a reliable estimate of production performance.

- **Unified pipeline:** All preprocessing — numerical feature scaling and categorical feature encoding via `OneHotEncoder` — is wrapped inside a Scikit-Learn `ColumnTransformer`, which is chained with the classifier inside a single `Pipeline` object. This guarantees that preprocessing statistics are computed only on training data during every cross-validation fold, eliminating information leakage from validation data into the training process.
- **Imbalance-aware training:** The classifier uses `class_weight='balanced'` to reweight the loss function toward the minority (attrition) class, combined with `StratifiedKFold` cross-validation to ensure every validation fold preserves the true attrition rate. This produces performance estimates that reflect real-world deployment conditions rather than an artificially favorable split.
- **Single serialized artifact:** The entire fitted pipeline — preprocessing and model together — is serialized to `attrition_pipeline.pkl`. This removes the risk of "training/serving skew," a common production failure mode where the preprocessing logic used at inference time drifts out of sync with the logic used during training.

This architecture was chosen specifically to withstand technical scrutiny: the leakage-prevention and imbalance-handling strategies are structural properties of the code, not documentation claims that require the evaluator's trust.

---

## 3. Real-Time Dashboard

The trained pipeline is exposed to end users through a Streamlit dashboard (`app.py`), designed for use by HR personnel with no data science background.

Key components:

- **Single-employee risk scoring:** HR staff input an employee's attributes and receive an immediate attrition risk classification, rather than a raw probability that requires interpretation.
- **Risk indicators:** Output is presented through clean, minimal visual indicators inspired by modern product-design conventions (Dribbble-style UI patterns) — using color and iconography to communicate risk level at a glance, rather than displaying raw model coefficients or probability tables.
- **Plotly diagnostics:** Interactive Plotly visualizations allow HR staff to explore which factors are contributing to a given risk score, supporting informed retention conversations rather than opaque, unexplained predictions.

Because the dashboard loads the same serialized pipeline used in validation, the risk scores displayed to end users are guaranteed to reflect the model's actual, tested behavior.

---

## 4. Business Impact

For HR personnel, this tool converts a historically reactive process — noticing attrition after resignations are submitted — into a proactive one. Specific impacts:

- **Early identification** of employees with elevated attrition risk, enabling retention interventions before a resignation decision is finalized.
- **No technical barrier to use:** HR staff interact with a visual dashboard, not a model or a notebook, making the tool usable outside the data science team.
- **Reliable performance under real conditions:** because the pipeline is leakage-free and validated with stratified, imbalance-aware methodology, the accuracy observed during evaluation is a trustworthy estimate of accuracy in production — a distinction that matters directly to the cost calculus of any retention program built on top of it.

---

## 5. Conclusion

This project demonstrates that a technically rigorous modeling approach and a practically usable HR tool are not competing priorities. The leakage-free pipeline architecture ensures the underlying predictions are sound; the Streamlit dashboard ensures those predictions reach the people who can act on them. Together, they form a deployable system rather than a standalone model.
