# Rental Agreement Metadata Extraction

An AI system that extracts structured metadata from rental agreements supplied as
`.docx` files or scanned images (`.png`, `.jpg`, `.jpeg`), whatever the template.
It uses Google Gemini with **in-context learning** from the labelled training set.
There is no regex and no hand-written extraction rule anywhere in the code.

| Field | Meaning |
| --- | --- |
| Agreement Value | Monthly rent / agreement amount |
| Agreement Start Date | `DD.MM.YYYY` |
| Agreement End Date | `DD.MM.YYYY` |
| Renewal Notice (Days) | Notice period in days |
| Party One | Lessor / landlord / owner |
| Party Two | Lessee / tenant / resident |

---

## 1. Solution approach

```text
.docx ──► python-docx ──┐
                        ├──► document text ──► Gemini ──► structured JSON ──► title cleanup ──► CSV / API / UI
image ──► Tesseract OCR ┘        ▲
                                 │
          labelled training documents + model-written conventions guide
```

1. **Read the document** (`src/document_processor.py`, `src/ocr_processor.py`).
   DOCX paragraphs and tables are read in document order. Images are converted to
   grayscale, inverted if they are dark, and read with Tesseract.
2. **Load labelled examples** (`src/prediction.py`). Every row of `data/train.csv`
   whose file exists in `data/train/` becomes an example: the full document text
   plus its labels. Nothing is truncated.
3. **Let the model learn the dataset's conventions** (`src/gemini_extractor.py`).
   The model compares each training document with its labels and writes a numbered
   guide of what it observes (what is kept or dropped in names, how dates relate to
   the text, how the notice period is derived). The guide is cached in `cache/`
   under a hash of the instructions and examples, so you can read what it learned.
4. **Extract.** One Gemini call receives the guide, all examples and the new
   document. A Pydantic response schema forces the six fields, plus a short
   `date_reasoning` field that is dropped before returning. Temperature is 0 and
   the seed is 42.
5. **Title cleanup.** A second small Gemini call removes honorific titles from the
   front of the two party names (see the note below on why this exists).

No model weights are trained. "Training" here means the labelled documents are
placed in the prompt. Each document costs two Gemini calls, plus one call to build
the guide the first time a new set of examples is seen.

### How this meets the "no rule-based approach" requirement

| Item | Status |
| --- | --- |
| Regular expressions | None in the code base |
| Static conditions on names, dates or templates | None. The only branch on input is `.docx` vs image, which selects the text reader |
| Formatting conventions (date format, how the end date is derived, punctuation) | Come from the labelled examples and the model-written guide |
| Hand-written instructions | Generic English only: the schema field descriptions (for example "start date in DD.MM.YYYY") and one instruction in the title-cleanup call ("remove any honorific or courtesy title from the front of each name, keep every other character"). There is no list of titles, names or template patterns |
| Evaluation scripts | Normalise dates and strings only to compare predictions with labels. They never change predictions |

The title-cleanup instruction is the one place where a convention was written by
hand instead of learned, because the examples alone did not make the model strip
titles consistently. It is documented here so it can be judged openly.

---

## 2. Results

Scoring follows the assignment: strict exact match per field,
`Recall = True / (True + False)`, where *False* means did not match **or** not
extracted. Dates are compared after normalising the format, and party names after
trimming whitespace and ignoring case. Nothing else is normalised, so a missing dot
or a trailing full stop counts as a miss.

### 2.1 Test set predictions

Saved in `predictions/test_predictions.csv` (one row per file in `data/test/`):

| File | Value | Start | End | Notice | Party One | Party Two |
| --- | ---: | --- | --- | ---: | --- | --- |
| `156155545-Rental-Agreement-Kns-Home` | 12000 | 15.12.2012 | 14.11.2013 | 30 | V.K.NATARAJ | VYSHNAVI DAIRY SPECIALITIES Private Ltd. |
| `228094620-Rental-Agreement` | 15000 | 07.07.2013 | 06.06.2014 | 30 | KAPIL MEHROTRA | B.Kishore |
| `24158401-Rental-Agreement` | 12000 | 01.04.2008 | 31.03.2009 | 60 | Hanumaiah | Vishal Bhardwaj |
| `95980236-Rental-Agreement` | 9000 | 01.04.2010 | 28.02.2011 | 30 | S.Sakunthala | V.V Ravi Kian |

Per-field recall against `data/test.csv` (produced by `python -m src.evaluate_test`,
saved to `predictions/test_evaluation_report.csv`):

| Field | Correct | Recall |
| --- | ---: | ---: |
| Agreement Value | 4 / 4 | 100.00% |
| Agreement Start Date | 4 / 4 | 100.00% |
| Agreement End Date | 3 / 4 | 75.00% |
| Renewal Notice (Days) | 4 / 4 | 100.00% |
| Party One | 4 / 4 | 100.00% |
| Party Two | 1 / 4 | 25.00% |

The four mismatches, with the likely cause (my interpretation, not verified):

| File | Field | Predicted | Expected | Likely cause |
| --- | --- | --- | --- | --- |
| 95980236 | End date | `28.02.2011` | `31.03.2011` | The prediction is the start date plus 11 months minus one day. The reference corresponds to a 12-month span |
| 95980236 | Party Two | `V.V Ravi Kian` | `V.V.Ravi Kian` | Punctuation between the initials and the surname differs |
| 156155545 | Party Two | `...Private Ltd.` | `...Private Ltd` | Trailing full stop kept from the source text |
| 228094620 | Party Two | `B.Kishore` | `.B.Kishore` | Title removal also removed the dot that was attached to the name |

**Caveat:** the prompt and schema wording were adjusted over several iterations while
the outputs on these four test documents were being inspected. Treat the test recall
as optimistic. The cross-validation figures below are the less biased estimate.

### 2.2 Cross-validation on the training set

5-fold cross-validation over the 9 usable training documents. In each fold the
examples and the conventions guide come only from that fold's training split, so
nothing from the held-out document is in the prompt. Results are in
`validation/validation_results.csv` and `validation/evaluation_report.csv`.

| Field | Correct | Recall |
| --- | ---: | ---: |
| Agreement Value | 6 / 9 | 66.67% |
| Agreement Start Date | 6 / 9 | 66.67% |
| Agreement End Date | 3 / 9 | 33.33% |
| Renewal Notice (Days) | 6 / 9 | 66.67% |
| Party One | 5 / 9 | 55.56% |
| Party Two | 7 / 9 | 77.78% |

These figures are low mainly because of problems in the labelled data, described next.
Gemini output can vary between runs and model versions, so a re-run may differ
slightly. The committed CSV files are the recorded results.

---

## 3. Data quality findings

`data/train.csv` was used **exactly as provided and was not edited.** While
analysing the validation misses I found the following, which limit the recall that
any method can reach on this data:

| Finding | Evidence |
| --- | --- |
| Two rows look swapped | `54770958` is labelled with Parthasarathy / Bathini (rent 8000, 90 days), but its text names Asha Ramesh and the Sadasivuni tenants. `54945838` is the reverse. Every field of both rows disagrees with the document text |
| Three end dates are not real calendar dates | `31.02.2011` (`47854715`), `31.11.2009` (`18325926`), `31.04.2011` (`36199312`). A valid date can never match them |
| Inconsistent title handling in party labels | `18325926` keeps the title (`MR.K.Kuttan`), while its other party label drops `Sri.` and other documents drop titles too |
| Inconsistent month spans | Documents with the same "11 months" wording are labelled with end dates anywhere from 11 to 12 months after the start |
| Unreadable source | `44737744` has heavily corrupted text; its renewal label is blank, which counts as a miss under the assignment's definition |
| Near-duplicate documents | `6683129...` and `6683127...Page-1` are the same contract. They fall in different folds, so each sees the other as an example, which makes cross-validation optimistic for both |
| Label without a file | `train.csv` has a row for `24158401-Rental-Agreement`, but no such file is in `data/train/`. It is a test document. The loader skips the row, so none of its label reaches any prompt |

Because the labelled examples are placed in the prompt, wrong labels also teach the
model wrong patterns. For example, it imitated the impossible `31.02.2011`.

---

## 4. Repository layout

```text
.
├── main.py                       # Batch predictions for data/test/
├── api.py                        # FastAPI service (POST /extract)
├── app.py                        # Streamlit upload interface
├── requirements.txt
├── .env.example                  # Template for the local .env
├── data/
│   ├── train.csv                 # Training labels (unchanged)
│   ├── test.csv                  # Test labels (used only for scoring)
│   ├── train/                    # Labelled .docx / .png documents
│   └── test/                     # Documents to predict
├── src/
│   ├── config.py                 # Reads TESSERACT_CMD (and other settings) from .env
│   ├── document_processor.py     # DOCX reader and file-type router
│   ├── ocr_processor.py          # Tesseract OCR for images
│   ├── gemini_extractor.py       # Conventions guide, extraction, title cleanup
│   ├── prediction.py             # Example loader and test-set predictions
│   ├── validation_workflow.py    # 5-fold cross-validation
│   ├── evaluator.py              # Per-field recall for cross-validation
│   └── evaluate_test.py          # Per-field recall on the test set
├── cache/                        # Model-written conventions guides
├── predictions/
│   ├── test_predictions.csv
│   └── test_evaluation_report.csv
└── validation/
    ├── validation_results.csv
    └── evaluation_report.csv
```

---

## 5. Setup

Requirements: Python 3.10 or newer, a Google Gemini API key, and Tesseract OCR
(only needed for image inputs, but the package is imported at startup).

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Create the environment file and fill it in:

```powershell
Copy-Item .env.example .env
```

```dotenv
GEMINI_API_KEY=your_gemini_api_key
TESSERACT_CMD=C:\Program Files\Tesseract-OCR\tesseract.exe
```

Never commit `.env`. Optional environment variables:

| Variable | Default | Purpose |
| --- | --- | --- |
| `GEMINI_MODEL` | `gemini-2.5-flash` | Gemini model name |
| `GEMINI_THROTTLE_SECONDS` | `6` | Pause after every call, to stay inside rate limits |

Calls that fail with HTTP 429, 500 or 503 are retried up to five times with growing
waits.

---

## 6. How to reproduce

All commands run from the project root.

```powershell
# 1. Predict the test set  ->  predictions/test_predictions.csv
python main.py

# 2. Score the test predictions against data/test.csv
python -m src.evaluate_test

# 3. Cross-validation on the training set  ->  validation/validation_results.csv
python -m src.validation_workflow

# 4. Per-field recall for the cross-validation run  ->  validation/evaluation_report.csv
python -m src.evaluator
```

Notes:

- `main.py` processes **every** supported file in `data/test/`. It does not read
  `data/test.csv`. A file name ending in `.pdf.docx` is a DOCX file, and the output
  `File Name` drops both extensions.
- Step 3 makes about 25 Gemini calls and takes several minutes with the default
  throttle. Do not run it at the same time as `main.py`, because both use the same
  API quota.
- The first run with a new set of examples makes one extra call to build the
  conventions guide. It is then cached in `cache/`.

---

## 7. REST API

Start the service (without `--reload`, which would reload all examples on every
code change):

```powershell
uvicorn api:app --host 127.0.0.1 --port 8000
```

On startup it loads the training examples (this runs OCR on any image examples)
and builds or loads the conventions guide. `GET /` shows how many examples were loaded.
Interactive documentation is at `http://127.0.0.1:8000/docs`.

```powershell
curl.exe -X POST "http://127.0.0.1:8000/extract" -F "file=@data/test/<file>.docx"
```

```json
{
  "status": "success",
  "filename": "<file>.docx",
  "metadata": {
    "agreement_value": 12000,
    "agreement_start_date": "01.04.2008",
    "agreement_end_date": "31.03.2009",
    "renewal_notice_days": 60,
    "party_one": "Hanumaiah",
    "party_two": "Vishal Bhardwaj"
  }
}
```

| Status | Meaning |
| --- | --- |
| 400 | Unsupported file type |
| 422 | No text could be read from the file |
| 502 | The language model returned no metadata |
| 500 | Any other processing error |

The endpoint is a plain `def`, so FastAPI runs it in a worker thread and the
blocking Gemini call does not freeze the server.

## 8. Streamlit interface

```powershell
streamlit run app.py
```

Upload one or more files, then download the results as CSV or JSON. Each file is
processed independently, so one failure does not stop the batch.

---

## 9. Limitations

- **Small, noisy training set.** Nine usable documents with the label problems
  listed above. Exact-match punctuation quirks (`.B.Kishore`, `V.V.Ravi Kian`) cannot
  be reliably learned from so few examples.
- **Month arithmetic.** When the end date is not written, the model must derive it
  from a start date and a duration, and labels disagree on how to count the span.
- **Non-deterministic output.** Temperature 0 and a fixed seed reduce, but do not
  remove, variation between runs.
- **Prompt size and speed.** All examples are sent with every call, so a document
  takes a few tens of seconds and is exposed to rate limits.
- **OCR quality.** Image results depend on Tesseract. Corrupted scans produce
  corrupted fields.
- **Test score bias.** See the caveat in section 2.1.
- **Review before use.** This is automated extraction. Check the output before relying
  on it for legal or financial decisions.