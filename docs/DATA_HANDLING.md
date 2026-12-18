# Data handling

What happens to a file you upload, step by step.

## 1. Upload

- Accepted types: `.csv`, `.xlsx`, `.pdf`, `.docx`, up to 50 MB. Anything else is refused by the server.
- The file is read in memory. It is not saved to disk, not stored in a database, and not logged.

## 2. Analysis without AI

Loading, profiling (types, missing values, outliers, distributions) and the default charts run
entirely inside the app. No data leaves the server for these steps.

## 3. What is sent to the AI

| Feature | Sent to the AI | Never sent |
|---|---|---|
| Planner (choosing charts) | Column names, types, summary statistics and the most common values per column | Data rows |
| Insights | Column names and aggregated figures (totals, averages, top categories) | Data rows |
| Your questions about a table | Your question, column names and types, a few category labels | Data rows |
| Document summary and questions | Document text, **only if** you switch on *Send document text to the AI* (off by default) | Anything, while the switch is off |

This is data minimisation: the AI gets the smallest description that lets it do the job.
Which AI that is depends on the deployment:

- **Ollama** (local development): the model runs on your own machine; nothing leaves it.
- **Groq** (the public demo): the text in the table above is sent to Groq's API and handled
  under [Groq's privacy policy](https://groq.com/privacy-policy/).

## 4. Running AI-written code

To answer a question about a table, the AI writes code and the app runs it in a sandbox.
The table is written to a temporary folder for that process and the folder is deleted as soon
as the code finishes (normally within seconds, at most 30). The sandbox has no network access.

## 5. How long it is kept

- Results are cached in server memory so the page stays fast while you use it: at most
  20 entries, each for at most one hour, then discarded.
- Restarting the app, or the free Space going to sleep, clears everything.

## 6. The report

The downloadable HTML report contains the profile, charts and insights. It contains **no data
rows** unless you switch on *Include data rows in the report*. The report is built in your
session and downloaded by you; the app keeps no copy.

## 7. Your responsibility

The public demo is a portfolio project. Please do not upload personal data, customer data or
anything confidential to it. For real data, run the app locally with Ollama, where nothing
leaves your machine.
