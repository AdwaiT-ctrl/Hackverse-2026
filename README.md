# ClinsightAI

**[Cache Me Outside](Repo-Structure) · Hackverse 2026**

ClinsightAI turns a CSV of patient reviews into a ranked view of operational problems. The dashboard shows which issues recur, how ratings vary by theme and which comments support each finding. A separate triage tool drafts a reply for an individual review.

[Dashboard screenshot](Assets/Screenshot%202026-02-21%20060108.png) · [Application code](app.py) · [Dependencies](requirements.txt)

[Aayushx9](https://github.com/Aayushx9) contributed the original application and sample datasets. [Adwait Bapat](https://github.com/AdwaiT-ctrl) updated the API key field and documented the review workflow and evaluation limits.

## From reviews to decisions

1. **Prepare the input.** Pandas looks for text and rating columns in an uploaded CSV, using names and data types to handle different exports.
2. **Identify themes.** The prototype requests structured suggestions from Gemini using Pydantic schemas. The app combines them with statistics calculated from the uploaded records.
3. **Explore similarity.** Gemini embeddings and two-component PCA give a Plotly view of how reviews relate. Nearby points are prompts for inspection. A projected distance alone cannot validate a theme.
4. **Investigate a review.** The triage tab proposes a department, a rating and a draft reply for human review.

The financial panel estimates revenue exposure under user-selected assumptions about retention and customer value. Changing those inputs shows how sensitive each estimate is to the assumptions.

## Run the prototype locally

The dashboard screenshot shows the interface without a key. The offline tests exercise the Streamlit workflow with synthetic reviews and fixed provider responses. No network requests or API keys are required for these tests after installation.

From the root of this checkout, run the following commands with Python 3.11.

```sh
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip check
python -m unittest -v test_app
streamlit run app.py
```

The app sends text to external Gemini services and requires API access. Use synthetic examples and keep API keys out of source control. Check [Google’s model availability and routing](https://ai.google.dev/gemini-api/docs/deprecations) before using live analysis. Quota and charges depend on your account.

Save the example below as `reviews.csv`. In the sidebar, enter your own key in **Gemini API Key**. Upload the file under **Upload Review Dataset (CSV)** and select **Initialize AI Engine** to start the external requests. Use at least two rows with nonempty reviews and numeric ratings so the two-component projection can run.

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
