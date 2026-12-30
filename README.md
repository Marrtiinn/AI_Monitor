# Sales Call QA

A Streamlit app that audits Arabic sales calls against a scorecard. It takes a pasted transcript or an audio file and produces a score, a claim check and coaching notes. The interface is in Arabic.

## How it works

1. Gemini transcribes the call and returns pass, fail or not applicable for each scorecard item, plus auto-fail conditions, bonuses and the factual claims the agent made. It is not asked for a score, and its output format has no field for one.
2. For each claim (price, instructor, content, schedule, payment), the app retrieves the closest facts from `courses.yaml` and `company.yaml` using embeddings. A second Gemini call marks the claim as supported, contradicted or not found. A verdict that cites none of the retrieved facts is treated as not found.
3. `qa/scoring.py` calculates the score.

## Scoring rules

- Score = base score − points of failed items + bonus points, limited to 0–`max_score`.
- Any auto-fail condition sets the score to 0, regardless of bonuses.
- A contradicted claim triggers auto-fail if the scorecard has a condition with `source: claims`. Remove that condition to report contradictions without affecting the score.
- Items can be limited to one call type (`call_types`). "Not applicable" is accepted only for items marked `optional`; otherwise it counts as a fail.
- If Gemini omits, repeats or invents an item, the request is retried once and then fails. No partial score is given.

## Setup

Requires Python 3.11 or later.

```bash
pip install -r requirements.txt
```

```bash
streamlit run app.py
```

Set `GEMINI_API_KEY` in `.env`, or enter it in the sidebar. `GEMINI_MODEL` and `GEMINI_EMBEDDING_MODEL` override the default models.

Command line:

```bash
python main.py call.txt
```

Options: `--audio` for a recording, `--offline` to run without the API.

## Configuration

Copy each example and edit it:

| File | Contents |
| --- | --- |
| `config/scorecard.yaml` | Items, points, auto-fail conditions, bonuses, pass mark |
| `config/courses.yaml` | Price, instructor, content and schedule of each course |
| `config/company.yaml` | Company name, required introduction, payment methods |

These files are gitignored. Only the fictional `*.example.yaml` files are committed. With none of the three present, the app uses the examples and shows a warning. With only some present, it stops with an error.

On hosts without access to these files, such as Streamlit Community Cloud, put the file contents in the secrets `SCORECARD_YAML`, `COURSES_YAML` and `COMPANY_YAML`.

## Without an API key

Transcripts are checked by keyword matching. This does not understand context or negation, skips items that have no keywords, and checks only prices and instructor names. Audio needs an API key.

## Limitations

- Pass/fail results, transcription and claim checks come from a language model and can be wrong. Review auto-fails before acting on them.
- Claims are only as reliable as `courses.yaml`. An outdated price there will mark a correct agent as wrong.
- Calls and chats are kept in the browser session and are lost on reload.
- Transcripts, recordings and the relevant configuration are sent to the Gemini API.

## Tests

```bash
pip install -r requirements-dev.txt
```

```bash
pytest
```

The tests use a fake client and make no API calls. To change a dependency, edit `requirements.in` and run `uv pip compile --universal --python-version 3.11 requirements.in -o requirements.txt` (then the same for `requirements-dev.in`).
