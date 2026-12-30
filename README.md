# ClinsightAI

**A Hackverse 2026 team project for exploring patterns in patient feedback.**

ClinsightAI turns a CSV of patient reviews into a ranked view of operational problems. The dashboard shows which issues recur, how ratings vary by theme and which comments support each finding. A separate triage tool drafts a reply for an individual review.

[Dashboard screenshot](Assets/Screenshot%202026-02-21%20060108.png) · [Application code](app.py) · [Dependencies](requirements.txt)

## From reviews to decisions

1. **Prepare the input.** Pandas looks for text and rating columns in an uploaded CSV, using names and data types to handle different exports.
2. **Identify themes.** Gemini 2.5 Flash returns structured suggestions using Pydantic schemas. The app combines them with statistics calculated from the uploaded records.
3. **Explore similarity.** Gemini embeddings and two-component PCA give a Plotly view of how reviews relate. Nearby points are prompts for inspection. A projected distance alone cannot validate a theme.
4. **Investigate a review.** The triage tab proposes a department, a rating and a draft reply for human review.

The financial panel explores how assumptions about retention and customer value affect an estimate. The output is a scenario. Actual losses and the effects of proposed changes would require independent evidence.

## Run the prototype locally

```sh
git clone https://github.com/AdwaiT-ctrl/Hackverse-2026.git
cd Hackverse-2026
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
streamlit run app.py
```

The app sends text to external Gemini services and requires API access. Use synthetic examples and keep API keys out of source control. Model availability, quota and charges depend on your account.

For a small input, save the following as `reviews.csv` and select it in the sidebar.

```csv
review,rating
The front desk helped me reschedule quickly,5
My appointment started an hour late,2
The reminder arrived after my visit,2
The directions to the new office were clear,4
The scheduling team never returned my call,1
```

## How to read the dashboard

The demo selects the first 50 cleaned reviews. Theme counts come from keyword matches against that sample. One review can mention several themes, so counts overlap. The rating distribution uses the uploaded scores, while department routing and suggested replies are model outputs.
