"""Render MBPP benchmark results as standalone HTML using only the standard library."""


import ast
import json
import re
import warnings
from collections import Counter
from dataclasses import asdict, dataclass
from html import escape
from statistics import quantiles


PYTHON_FENCE = re.compile(
    r"^[ \t]*(?P<fence>`{3,}|~{3,})[ \t]*(?:python|py)?[ \t]*\r?\n"
    r"(?P<code>.*?)^[ \t]*(?P=fence)[ \t]*(?=\r?$)",
    re.MULTILINE | re.DOTALL | re.IGNORECASE,
)
FENCE_START = re.compile(r"^(?:`{3,}|~{3,})")
PROMPT_FENCE = re.compile(
    r"^[ \t]*(?P<fence>`{3,}|~{3,})[^\n]*\n.*?^[ \t]*(?P=fence)[ \t]*(?=\r?$)",
    re.MULTILINE | re.DOTALL,
)
EXPLANATION_REQUEST = re.compile(
    r"\b(?:explain\b|describe\s+how\s+(?:your|the)\s+(?:code|solution|implementation)\b"
    r"|(?:provide|include|add|give|write|along\s+with|followed\s+by)\s+"
    r"(?:(?:a|an|the|brief|short|detailed|written|step-by-step)\s+)*"
    r"(?:explanation|rationale|reasoning|walkthrough)\b)",
    re.IGNORECASE,
)
MARKDOWN_REQUEST = re.compile(
    r"\b(?:use\s+|(?:wrap|put|enclose|format|return|output|present|provide|write|render)\s+"
    r"(?:[^.!?;\n]{0,100}?\s+)?(?:in|as|inside|within|with)\s+)"
    r"(?:(?:an?|the|your|fenced|python|markdown)\s+)*"
    r"(?:markdown\b|(?:code\s+)?fences?\b|code\s+blocks?\b|triple\s+backticks?\b)",
    re.IGNORECASE,
)
NEGATED_REQUEST = re.compile(
    r"\b(?:do\s+not|don['’]t|never|avoid|without|no\s+need\s+to|you\s+(?:need\s+not|may\s+omit))\b",
    re.IGNORECASE,
)
CODE_COMMENT_REQUEST = re.compile(
    r"\b(?:in|as|using|with|through|by\s+adding)\s+"
    r"(?:(?:the|your|inline|code|python|source|brief|clear)\s+)*(?:comments?|docstrings?)\b",
    re.IGNORECASE,
)
EXPLANATION_COMMAND_PREFIX = re.compile(
    r"^\s*(?:[-*•]\s+|\d+[.)]\s+)?"
    r"(?:(?:and|then|also|please|briefly|can\s+you|could\s+you|you\s+(?:must|should)|"
    r"your\s+task\s+is\s+to)\s+)*$",
    re.IGNORECASE,
)
COMPLETION_FORMATS = ("raw_python", "single_markdown_python", "code_with_explanation", "other")


@dataclass
class RowAnalysis:
    source_index: int
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    completion_format: str
    starts_with_markdown: bool
    prompt_requests_explanation: bool
    prompt_requests_markdown: bool
    explanation_request_match: str | None
    markdown_request_match: str | None
    has_other_top_level_statement: bool = False


@dataclass
class TokenSummary:
    median: float
    p95: float
    p99: float
    maximum: int


@dataclass
class DataAnalysis:
    rows: list[RowAnalysis]
    token_lengths: dict[str, TokenSummary | None]
    completion_formats: dict[str, int]
    starts_with_markdown_count: int
    prompt_explanation_request_count: int
    prompt_markdown_request_count: int


COMPLETION_FORMAT_LABELS = {
    "raw_python": "Raw Python",
    "single_markdown_python": "Single Python code block",
    "code_with_explanation": "Code with explanation",
    "other": "Other",
}


def _classify_python(text: str) -> str:
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", SyntaxWarning)
            tree = ast.parse(text)
            compile(tree, "<completion>", "exec")

    except SyntaxError:
        return "none"

    if all(
        isinstance(statement, ast.Expr)
        and isinstance(statement.value, (ast.Name, ast.Constant))
        for statement in tree.body
    ):
        return "no-code"

    for statement in tree.body:
        if not isinstance(
            statement,
            (ast.ImportFrom, ast.Import,
                ast.FunctionDef, ast.AsyncFunctionDef,
                ast.ClassDef)
        ):
            return "other-top-level-statement"

    return "valid"


def classify_completion_format(text: str) -> tuple[str, bool]:
    stripped_text = text.strip()
    blocks = list(PYTHON_FENCE.finditer(stripped_text))
    candidates = [
        block["code"] for block in blocks
    ] if blocks else [text]

    candidate_tags = [
        _classify_python(candidate)
        for candidate in candidates
    ]
    has_other_top_level_statement = any(
        tag == "other-top-level-statement"
        for tag in candidate_tags
    )
    if any(
        tag in ("none", "no-code")
        for tag in candidate_tags
    ):
        return "other", has_other_top_level_statement

    if not blocks:
        return "raw_python", has_other_top_level_statement

    if PYTHON_FENCE.sub("", stripped_text).strip():
        return "code_with_explanation", has_other_top_level_statement

    completion_format = "single_markdown_python" if len(blocks) == 1 else "other"
    return completion_format, has_other_top_level_statement

def _summarize(lengths: list[int]) -> TokenSummary | None:
    if not lengths:
        return None
    if len(lengths) == 1:
        length = lengths[0]
        return TokenSummary(length, length, length, length)
    percentiles = quantiles(lengths, n=100, method="inclusive")
    return TokenSummary(percentiles[49], percentiles[94], percentiles[98], max(lengths))


def _prompt_requests(text: str) -> tuple[str | None, str | None]:
    explanation = None
    markdown = None
    prose = PROMPT_FENCE.sub("\n", text)
    for clause in re.split(r"[.!?;\n]+", prose):
        if not explanation:
            for match in EXPLANATION_REQUEST.finditer(clause):
                prefix = clause[:match.start()]
                command_prefix = re.split(r"\b(?:and|then)\b|[:,]", prefix, flags=re.IGNORECASE)[-1]
                if (
                    (EXPLANATION_COMMAND_PREFIX.fullmatch(command_prefix)
                     or re.match(r"along\s+with|followed\s+by", match[0], re.IGNORECASE))
                    and not NEGATED_REQUEST.search(prefix)
                    and not CODE_COMMENT_REQUEST.search(clause[match.end():])
                ):
                    explanation = clause[match.start():].strip()
                    break
        if not markdown:
            for match in MARKDOWN_REQUEST.finditer(clause):
                if not NEGATED_REQUEST.search(clause[:match.start()]):
                    markdown = match[0]
                    break
        if explanation and markdown:
            break
    return explanation, markdown


def summarize_analysis(rows: list[RowAnalysis]) -> DataAnalysis:
    """Build an analysis summary from already measured rows."""
    formats = Counter(row.completion_format for row in rows)
    return DataAnalysis(
        rows=rows,
        token_lengths={
            "prompt": _summarize([row.prompt_tokens for row in rows]),
            "completion": _summarize([row.completion_tokens for row in rows]),
            "total": _summarize([row.total_tokens for row in rows]),
        },
        completion_formats={name: formats[name] for name in COMPLETION_FORMATS},
        starts_with_markdown_count=sum(row.starts_with_markdown for row in rows),
        prompt_explanation_request_count=sum(row.prompt_requests_explanation for row in rows),
        prompt_markdown_request_count=sum(row.prompt_requests_markdown for row in rows),
    )


def details(label, text):
    return f"<details><summary>{escape(label)}</summary><pre>{escape(text)}</pre></details>"


def render_tests(example):
    error = example.get("execution_error")
    execution = f"<p>{escape(error)}</p>" if error else ""
    if "tests" not in example:
        return "<p>Individual test results were not recorded for this run.</p>"

    rows = []
    for test in example["tests"]:
        passed = test["passed"]
        result = test.get("error") or test["result"]
        cells = [test["assertion"], result, test["expected"], "PASS" if passed else "FAIL"]
        rows.append("<tr>" + "".join(
            f"<td>{escape(str(value)) if value is not None else '—'}</td>" for value in cells
        ) + "</tr>")
    if not rows:
        return execution or "<p>No assertions were recorded.</p>"
    return (
        execution
        + "<table><thead><tr><th scope='col'>Assertion</th><th scope='col'>Result</th>"
        + "<th scope='col'>Expected</th><th scope='col'>Status</th></tr></thead>"
        + f"<tbody>{''.join(rows)}</tbody></table>"
    )


def render_example(example):
    passed = example["passed"]
    input_ids = example["input_token_ids"]
    output_ids = example["output_token_ids"]
    format_label = COMPLETION_FORMAT_LABELS[example["completion_format"]]
    categories = [
        (label, "Yes" if example[key] else "No")
        for key, label in (
            ("starts_with_markdown", "Starts with Markdown"),
            ("has_other_top_level_statement", "Other top-level statement"),
            ("prompt_requests_explanation", "Requests explanation"),
            ("prompt_requests_markdown", "Requests Markdown"),
        )
    ]
    category_summary = " · ".join(f"{label}: {value}" for label, value in categories)
    sections = []
    if "system_prompt" in example:
        sections.append(details("System prompt", example["system_prompt"]))
    sections.extend([
        details("User prompt", example["prompt"]),
        details("Model response", example["output_text"]),
        details("Tested solution", example["solution"]),
    ])
    if "reference_solution" in example:
        sections.append(details("Reference solution", example["reference_solution"]))
    sections.extend([
        details("Input token IDs", json.dumps(input_ids)),
        details("Output token IDs", json.dumps(output_ids)),
    ])
    return f"""
    <article>
      <h3>MBPP {escape(str(example["task_id"]))}
        <span class="{'passed' if passed else 'failed'}">{'PASS' if passed else 'FAIL'}</span>
      </h3>
      <p>{len(input_ids)} input tokens · {len(output_ids)} output tokens</p>
      <p><strong>{escape(format_label)}</strong> · {category_summary}</p>
      {render_tests(example)}
      {''.join(sections)}
    </article>
    """


def _summarize_mbpp_examples(examples: list[dict]) -> dict:
    rows = []
    for example in examples:
        answer = example["output_text"]
        completion_format, has_other_top_level_statement = classify_completion_format(answer)
        example.setdefault("completion_format", completion_format)
        example["has_other_top_level_statement"] = has_other_top_level_statement
        example.setdefault("starts_with_markdown", bool(FENCE_START.match(answer.lstrip())))
        explanation, markdown = _prompt_requests(example["prompt"])
        example["prompt_requests_explanation"] = explanation is not None
        example["prompt_requests_markdown"] = markdown is not None
        prompt_tokens = len(example["input_token_ids"])
        completion_tokens = len(example["output_token_ids"])
        rows.append(RowAnalysis(
            source_index=example["task_id"],
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=prompt_tokens + completion_tokens,
            completion_format=example["completion_format"],
            starts_with_markdown=example["starts_with_markdown"],
            prompt_requests_explanation=example["prompt_requests_explanation"],
            prompt_requests_markdown=example["prompt_requests_markdown"],
            explanation_request_match=explanation,
            markdown_request_match=markdown,
            has_other_top_level_statement=has_other_top_level_statement,
        ))
    return asdict(summarize_analysis(rows))


def _render_dataset_analysis_report(
    analysis: dict, *, title: str, context: str = "", extra: str = "",
) -> str:
    token_rows = []
    for name, summary in analysis["token_lengths"].items():
        cells = (
            [f"{summary['median']:,.2f}", f"{summary['p95']:,.2f}", f"{summary['p99']:,.2f}", f"{summary['maximum']:,}"]
            if summary is not None else ["—"] * 4
        )
        token_rows.append(
            f'<tr><th scope="row">{escape(name.title())}</th>'
            + "".join(f"<td>{value}</td>" for value in cells) + "</tr>"
        )

    counts = [(COMPLETION_FORMAT_LABELS[name], count) for name, count in analysis["completion_formats"].items()]
    counts.extend([
        ("Completion starts with a Markdown fence", analysis["starts_with_markdown_count"]),
        ("Prompt requests an explanation", analysis["prompt_explanation_request_count"]),
        ("Prompt requests Markdown", analysis["prompt_markdown_request_count"]),
    ])
    rows = analysis["rows"]
    for key, label in (
        ("has_other_top_level_statement", "Completion contains other top-level statements"),
        ("has_top_level_print", "Completion contains top-level print"),
    ):
        if all(key in row for row in rows) and (rows or key == "has_other_top_level_statement"):
            counts.append((label, sum(row[key] for row in rows)))
    count_rows = []
    for label, count in counts:
        count_text = "Unavailable" if count is None else f"{count:,}"
        share = f"{count / len(rows):.1%}" if rows and count is not None else "—"
        count_rows.append(f'<tr><th scope="row">{escape(label)}</th><td>{count_text}</td><td>{share}</td></tr>')

    return f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>{escape(title)}</title>
  <style>
    :root {{ color-scheme: light dark; font-family: system-ui, sans-serif; }}
    body {{ max-width: 52rem; margin: 2rem auto; padding: 0 1rem; line-height: 1.5; }}
    code {{ overflow-wrap: anywhere; }}
    table {{ width: 100%; border-collapse: collapse; }}
    th, td {{ border-bottom: 1px solid GrayText; padding: .45rem; text-align: right; }}
    th:first-child {{ text-align: left; }}
    .table-wrap {{ overflow-x: auto; }}
    .run-note {{ font-size: 1.15rem; font-weight: 600; white-space: pre-wrap; overflow-wrap: anywhere; }}
    article {{ border: 1px solid GrayText; border-radius: .6rem; margin: 1rem 0; padding: .9rem; }}
    article h3 {{ margin: 0; }}
    article th, article td {{ text-align: left; vertical-align: top; overflow-wrap: anywhere; }}
    details {{ margin-top: .55rem; }}
    summary {{ cursor: pointer; }}
    pre {{ padding: .75rem; background: color-mix(in srgb, CanvasText 7%, Canvas);
           white-space: pre-wrap; overflow-wrap: anywhere; }}
    .passed, .failed {{ font-size: .8rem; margin-left: .4rem; padding: .2rem .45rem; border-radius: .3rem; }}
    .passed {{ background: #d3eedc; color: #174a2a; }}
    .failed {{ background: #f9dddd; color: #7c2020; }}
  </style>
</head>
<body>
<main>
  <h1>{escape(title)}</h1>
  <p><strong>{len(rows):,} examples</strong></p>
  {context}
  <h2>Token lengths</h2>
  <div class="table-wrap"><table>
    <thead><tr><th scope="col">Text</th><th scope="col">Median</th><th scope="col">P95</th>
      <th scope="col">P99</th><th scope="col">Maximum</th></tr></thead>
    <tbody>{''.join(token_rows)}</tbody>
  </table></div>
  <h2>Completion formats and prompt requests</h2>
  <table>
    <thead><tr><th scope="col">Measure</th><th scope="col">Count</th><th scope="col">Share</th></tr></thead>
    <tbody>{''.join(count_rows)}</tbody>
  </table>
  {extra}
</main>
</body>
</html>
"""


def mbpp_get_summary_table_element(result: dict, element: str) -> float | None:
    for table in result.get("tables", []):
        if table.get("title") == "MBPP summary":
            return dict(table["rows"]).get(element)
    return None


def render_mbpp_report(config: dict, result: dict) -> str:
    """Render MBPP task records from the benchmark framework or a legacy result."""
    record_key = "records" if "records" in result else "examples"
    if record_key not in result:
        keys = ", ".join(sorted(result)) or "(none)"
        raise ValueError(f"MBPP renderer requires result['records']. Received keys: {keys}.")
    records = result[record_key]
    if not isinstance(records, list) or any(not isinstance(record, dict) for record in records):
        raise ValueError(f"result[{record_key!r}] must be a list of per-task dictionaries.")
    summary = result.get("summary")
    if summary is not None and summary["total"] != len(records):
        raise ValueError(
            f"MBPP summary reports {summary['total']} tasks, but result[{record_key!r}] has {len(records)} records."
        )
    examples = [record.copy() for record in records]
    analysis = _summarize_mbpp_examples(examples)

    benchmark = str(config.get("benchmark", "mbpp")).upper()
    short_title = config.get("short_title")
    title = f"{benchmark} · {short_title}" if short_title else benchmark

    if summary is None:
        passed = sum(example["passed"] for example in examples)
        total = len(examples)
        settings = config.get("settings", config)
        expected = settings.get("num_examples", total)
        if total < expected:
            score = f"Incomplete run · {passed} passed · {total}/{expected} evaluated"
        else:
            score = f"{passed / total:.1%} pass@1 · {passed}/{total} passed" if total else "No tasks evaluated"
    else:
        score = f'{summary["pass_at_1"]:.1%} pass@1 · {summary["passed"]}/{summary["total"]} passed'

    note = (config.get("note") or "").strip()
    note_html = f'<p class="run-note">{escape(note)}</p>' if note else ""
    context = f'{note_html}<p><strong>{escape(score)}</strong></p>'
    elapsed_seconds = mbpp_get_summary_table_element(result, "elapsed_seconds")
    if elapsed_seconds is not None:
        context += f"<p>Elapsed time: {elapsed_seconds:.2f} s</p>"

    task_details = "".join(render_example(example) for example in examples)
    extra = (
        details("Run configuration", json.dumps(config, indent=2, ensure_ascii=False))
        + "<h2>Evaluated examples</h2>"
        + (task_details or "<p>No examples recorded yet.</p>")
    )
    return _render_dataset_analysis_report(analysis, title=title, context=context, extra=extra)
