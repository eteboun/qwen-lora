from __future__ import annotations

import argparse
import ast
import json
import shutil
import subprocess
import sys
from collections import Counter
from collections.abc import Iterable
from copy import deepcopy
from dataclasses import dataclass, field
from itertools import batched
from pathlib import Path
from time import perf_counter
from typing import TYPE_CHECKING, Any
from uuid import uuid4

import torch
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer, GenerationConfig

from curation.analyze_data import COMPLETION_FORMATS, FENCE_START, PYTHON_FENCE, classify_completion_format
from dataset_loader import load_mbpp_dataset
from project_config import MBPP_REVISION, MODEL_ID, MODEL_REVISION, SYSTEM_PROMPT
from mbpp_renderer import mbpp_get_summary_table_element, render_mbpp_report
from run_naming import parse_run_kind

if TYPE_CHECKING:
    from transformers import PreTrainedTokenizerBase
    from vllm import LLM, SamplingParams
    from vllm.lora.request import LoRARequest


DOCKER_IMAGE = "python:3.14-slim"
SANDBOX_TIMEOUT = 15
TESTS_PASSED = 42
TEST_RUNNER_PATH = Path(__file__).resolve().with_name("mbpp_test_runner.py")
DEFAULT_EXPERIMENT_DIR = Path(__file__).resolve().parent / "experiments" / "mbpp"
MAX_NEW_TOKENS = 512
VLLM_BATCH_SIZE = 32

USER_PROMPT_TEMPLATE = """Task:
{problem_description}

Required function signature(s):
{function_signatures}

Implement the required function(s). You may include imports and helper functions if necessary.
Return the complete implementation."""


@dataclass
class MBPPSettings:
    run_kind: str
    engine: str
    prompt_mode: str
    model_id: str
    model_revision: str | None
    adapter_path: str | None
    tokenizer_id: str
    tokenizer_revision: str
    model_dtype: str
    dataset: dict[str, str]
    limit: int
    num_examples: int
    docker_image: str
    sandbox_timeout_seconds: int
    generation_config: dict[str, Any]
    engine_settings: dict[str, Any] = field(default_factory=dict)


@dataclass
class MBPPRecord:
    task_id: int
    system_prompt: str
    prompt: str
    input_token_ids: list[int]
    output_token_ids: list[int]
    output_text: str
    completion_format: str
    has_other_top_level_statement: bool
    starts_with_markdown: bool
    solution: str
    reference_solution: str
    passed: bool
    tests: list[dict[str, Any]]
    execution_error: str | None

def run_in_sandbox(docker, payload=None):
    name = f"mbpp-{uuid4().hex}"
    command = [
        docker, "run", "--rm", "--interactive", "--name", name, "--pull", "never",
        "--network", "none", "--read-only", "--cap-drop", "ALL",
        "--security-opt", "no-new-privileges", "--user", "65534:65534",
        "--memory", "512m", "--memory-swap", "512m", "--cpus", "1",
        "--pids-limit", "16", "--log-driver", "none",
        "--tmpfs", "/tmp:rw,noexec,nosuid,nodev,size=16m,mode=1777",
        "--workdir", "/tmp",
    ]
    if payload is None:
        command.extend([DOCKER_IMAGE, "python", "-I", "-B", "-c", "pass"])
    else:
        command.extend([
            "--mount", f"type=bind,source={TEST_RUNNER_PATH},target=/runner.py,readonly",
            DOCKER_IMAGE, "python", "-I", "-B", "/runner.py",
        ])
    try:
        return subprocess.run(
            command,
            input=payload,
            text=True,
            stdout=subprocess.PIPE if payload is not None else subprocess.DEVNULL,
            stderr=subprocess.PIPE if payload is None else subprocess.DEVNULL,
            timeout=SANDBOX_TIMEOUT,
        )
    except (subprocess.TimeoutExpired, KeyboardInterrupt):
        try:
            subprocess.run(
                [docker, "rm", "--force", name], capture_output=True, timeout=SANDBOX_TIMEOUT,
            )
        except subprocess.TimeoutExpired as error:
            raise SystemExit(f"Docker timed out while cleaning up container {name}.") from error
        raise


def evaluate_tests(docker, solution, example):
    payload = json.dumps([example["test_setup_code"], solution, example["test_list"]])
    try:
        result = run_in_sandbox(docker, payload)
    except subprocess.TimeoutExpired:
        return {"passed": False, "tests": [], "execution_error": "Test execution timed out."}
    if result.returncode in (125, 126, 127):
        raise SystemExit(f"Docker could not run the MBPP test container (exit code {result.returncode}).")
    if result.returncode not in (1, TESTS_PASSED) or not result.stdout:
        return {"passed": False, "tests": [], "execution_error": f"No test results (exit code {result.returncode})."}
    try:
        details = json.loads(result.stdout)
    except json.JSONDecodeError:
        return {"passed": False, "tests": [], "execution_error": "The test runner returned invalid JSON."}
    return {**details, "passed": result.returncode == TESTS_PASSED}


def extract_signatures(reference_code, tests):
    functions = [
        node for node in ast.parse(reference_code).body
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
    ]
    if len(functions) > 1:
        called_names = {
            node.func.id
            for test in tests
            for node in ast.walk(ast.parse(test))
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
        }
        functions = [function
         for function in functions
           if function.name in called_names]

    signatures = []
    for function in functions:
        prefix = "async def" if isinstance(function, ast.AsyncFunctionDef) else "def"
        returns = f" -> {ast.unparse(function.returns)}" if function.returns else ""
        signatures.append(f"{prefix} {function.name}({ast.unparse(function.args)}){returns}:")
    return signatures


def build_prompt(example, prompt_mode):
    signatures = extract_signatures(example["code"], example["test_list"])
    prompt = USER_PROMPT_TEMPLATE.format(
        problem_description=example["text"],
        function_signatures="\n".join(signatures),
    )
    if prompt_mode == "one-example":
        if not example["test_list"]:
            raise ValueError(f'MBPP {example["task_id"]} has no standard test to show.')
        prompt += f'\n\nExample test case:\n{example["test_list"][0]}'
    return prompt


def prompt_messages(prompt):
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": prompt},
    ]


def generate_solution(
    model,
    tokenizer,
    example: dict[str, Any],
    generation_config: GenerationConfig,
    *,
    prompt_mode: str = "zero-shot",
):
    prompt = build_prompt(example, prompt_mode)
    inputs = tokenizer.apply_chat_template(
        prompt_messages(prompt),
        add_generation_prompt=True,
        return_dict=True,
        return_tensors="pt",
    ).to(model.device)
    with torch.inference_mode():
        started_at = perf_counter()
        output = model.generate(**inputs, generation_config=generation_config)
        generation_time = perf_counter() - started_at

    input_token_ids = inputs["input_ids"][0].tolist()
    output_token_ids = output[0, len(input_token_ids):].tolist()
    generation_record = build_record(tokenizer, example, prompt, input_token_ids, output_token_ids)
    return generation_time, [(example, generation_record)]


def generate_vllm_solutions(
    model: LLM,
    tokenizer: PreTrainedTokenizerBase,
    examples: Iterable[dict[str, Any]],
    sampling_params: SamplingParams,
    adapter: LoRARequest | None,
    prompt_mode: str,
):
    for batch in batched(examples, VLLM_BATCH_SIZE):
        prompts = [build_prompt(example, prompt_mode) for example in batch]
        encoded = tokenizer.apply_chat_template(
            [prompt_messages(prompt) for prompt in prompts],
            add_generation_prompt=True,
            tokenize=True,
            return_dict=True,
        )
        input_ids = encoded["input_ids"]
        batched_input_ids = [{"prompt_token_ids": ids} for ids in input_ids]

        started_at = perf_counter()
        outputs = model.generate(
            batched_input_ids,
            sampling_params=sampling_params,
            lora_request=adapter,
            use_tqdm=False,
        )
        generation_seconds = perf_counter() - started_at

        generation_records = []
        for example, prompt, ids, output in zip(batch, prompts, input_ids, outputs, strict=True):
            record = build_record(tokenizer, example, prompt, ids, list(output.outputs[0].token_ids))
            generation_records.append((example, record))

        yield generation_seconds, generation_records


def build_record(tokenizer, example, prompt, input_token_ids, output_token_ids):
    answer = tokenizer.decode(output_token_ids, skip_special_tokens=True)
    completion_format, has_other_top_level_statement = classify_completion_format(answer)
    blocks = [block["code"] for block in PYTHON_FENCE.finditer(answer.strip())]
    return {
        "task_id": example["task_id"],
        "system_prompt": SYSTEM_PROMPT,
        "prompt": prompt,
        "input_token_ids": input_token_ids,
        "output_token_ids": output_token_ids,
        "output_text": answer,
        "completion_format": completion_format,
        "has_other_top_level_statement": has_other_top_level_statement,
        "starts_with_markdown": bool(FENCE_START.match(answer.lstrip())),
        "solution": "\n\n".join(blocks) if blocks else answer.strip(),
        "reference_solution": example["code"],
    }


def read_memory_capacity() -> dict[str, int]:
    fields = {"MemTotal": "ram_total_kib", "SwapTotal": "swap_total_kib"}
    try:
        lines = Path("/proc/meminfo").read_text().splitlines()
    except OSError:
        return {}

    capacity = {}
    for line in lines:
        name, _, value = line.partition(":")
        if name in fields:
            capacity[fields[name]] = int(value.split()[0])
    return capacity


def main():
    started_at = perf_counter()
    parser = argparse.ArgumentParser(description="Measure MBPP pass@1 for the base model or a trained checkpoint.")
    parser.add_argument(
        "--limit", type=int, default=10, help="Number of examples from the test split.",
    )
    parser.add_argument(
        "--note", default="", help="Free-form note shown at the top of the HTML report.",
    )
    parser.add_argument(
        "--kind", type=parse_run_kind, help="Short folder prefix. Defaults to baseline or sft.",
    )
    parser.add_argument(
        "--prompt-mode", choices=("zero-shot", "one-example"), default="zero-shot",
        help="Show the first standard test as an example in one-example mode.",
    )
    parser.add_argument(
        "--engine", choices=("transformers", "vllm"), default="transformers",
        help="Inference engine to use (default: %(default)s).",
    )
    parser.add_argument(
        "--enforce-eager", action="store_true",
        help="Run vLLM in eager mode with CUDA Graphs disabled.",
    )
    parser.add_argument(
        "--experiment-dir", type=Path, default=DEFAULT_EXPERIMENT_DIR,
        help="Benchmark Framework experiment directory (default: %(default)s).",
    )
    checkpoint = parser.add_mutually_exclusive_group()
    checkpoint.add_argument("--adapter", type=Path, help="Local PEFT LoRA adapter directory.")
    checkpoint.add_argument("--model-path", type=Path, help="Local directory containing the full model weights.")
    args = parser.parse_args()
    if args.limit < 1:
        parser.error("--limit must be at least 1.")
    if args.enforce_eager and args.engine != "vllm":
        parser.error("--enforce-eager requires --engine vllm.")
    if args.adapter is not None and not (args.adapter / "adapter_config.json").is_file():
        parser.error("--adapter must contain adapter_config.json.")
    if args.model_path is not None and not (args.model_path / "config.json").is_file():
        parser.error("--model-path must contain config.json.")

    if args.engine == "vllm":
        try:
            from vllm import LLM, SamplingParams
            from vllm.lora.request import LoRARequest
        except ModuleNotFoundError as error:
            if error.name != "vllm":
                raise

            parser.error(
                f"Install vllm into {sys.executable} before using --engine vllm."
            )

    try:
        from benchmark_framework.benchmark import BenchmarkConfig, ResultTable
        from benchmark_framework.experiment import Experiment

    except ModuleNotFoundError as error:
        if error.name != "benchmark_framework":
            raise

        parser.error(
            "Install benchmark-framework into this Python environment before evaluating."
        )

    environment = read_memory_capacity()
    docker = shutil.which("docker")
    if docker is None:
        raise SystemExit("Docker is required to run MBPP tests.")

    try:
        docker_probe = run_in_sandbox(docker)
    except subprocess.TimeoutExpired as error:
        raise SystemExit("Docker timed out while starting the MBPP test container.") from error
    if docker_probe.returncode:
        raise SystemExit(
            f"Could not start the MBPP test container. Check Docker and run 'docker pull {DOCKER_IMAGE}'.\n"
            f"{docker_probe.stderr.strip()}"
        )

    if not torch.cuda.is_available():
        raise SystemExit("PyTorch cannot access CUDA. Run the script in a GPU-enabled WSL session.")

    test_split = load_mbpp_dataset(revision=MBPP_REVISION)["test"]
    num_examples = min(args.limit, len(test_split))
    examples = test_split.select(range(num_examples))

    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_ID,
        revision=MODEL_REVISION,
        local_files_only=True,
    )
    model_source = MODEL_ID if args.model_path is None else str(args.model_path.resolve())
    model_revision = MODEL_REVISION if args.model_path is None else None
    if args.engine == "vllm":
        try:
            hf_generation_config = GenerationConfig.from_pretrained(
                model_source, revision=model_revision, local_files_only=True,
            )
        except OSError:
            model_config = AutoConfig.from_pretrained(
                model_source, revision=model_revision, local_files_only=True,
            )
            hf_generation_config = GenerationConfig.from_model_config(model_config)
        eos_ids = hf_generation_config.eos_token_id
        if isinstance(eos_ids, int):
            eos_ids = [eos_ids]
        generation_settings = {
            "temperature": 0.0,
            "max_tokens": MAX_NEW_TOKENS,
            "repetition_penalty": hf_generation_config.repetition_penalty,
            "stop_token_ids": eos_ids or [],
        }
        engine_settings = {
            "max_model_len": 4096,
            "gpu_memory_utilization": 0.75,
            "max_num_seqs": VLLM_BATCH_SIZE,
            "enforce_eager": args.enforce_eager,
        }

        model_init_start = perf_counter()
        model = LLM(
            model=model_source,
            revision=model_revision,
            tokenizer=MODEL_ID,
            tokenizer_revision=MODEL_REVISION,
            dtype="float16",
            enable_lora=args.adapter is not None,
            generation_config="vllm",
            **engine_settings,
        )
        model_init_time = perf_counter() - model_init_start

        adapter = None
        if args.adapter is not None:
            adapter = LoRARequest(args.adapter.name, 1, str(args.adapter.resolve()))
        generated_records = generate_vllm_solutions(
            model, tokenizer, examples, SamplingParams(**generation_settings), adapter, args.prompt_mode,
        )
    else:
        model_init_start = perf_counter()
        model = AutoModelForCausalLM.from_pretrained(
            model_source,
            revision=model_revision,
            local_files_only=True,
            dtype=torch.float16,
            device_map=0,
        )
        model_init_time = perf_counter() - model_init_start
        if args.adapter is not None:
            from peft import PeftModel

            lora_load_start = perf_counter()
            model = PeftModel.from_pretrained(model, str(args.adapter.resolve()), local_files_only=True)
            lora_load_time = perf_counter() - lora_load_start

            model_init_time += lora_load_time

        model.eval()
        generation_config = deepcopy(model.generation_config)
        generation_config.update(
            max_new_tokens=MAX_NEW_TOKENS,
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id,
        )
        generation_settings = generation_config.to_dict()
        engine_settings = {}
        generated_records = (
            generate_solution(model, tokenizer, example, generation_config, prompt_mode=args.prompt_mode)
            for example in examples
        )

    run_kind = "sft" if args.adapter is not None or args.model_path is not None else "baseline"
    kind = args.kind or run_kind
    settings = {
        "run_kind": run_kind,
        "engine": args.engine,
        "prompt_mode": args.prompt_mode,
        "model_id": model_source,
        "model_revision": model_revision,
        "adapter_path": str(args.adapter.resolve()) if args.adapter is not None else None,
        "tokenizer_id": MODEL_ID,
        "tokenizer_revision": MODEL_REVISION,
        "model_dtype": "torch.float16" if args.engine == "vllm" else str(model.dtype),
        "dataset": {
            "id": "google-research-datasets/mbpp",
            "config": "full",
            "split": "test",
            "revision": MBPP_REVISION,
        },
        "limit": args.limit,
        "num_examples": num_examples,
        "docker_image": DOCKER_IMAGE,
        "sandbox_timeout_seconds": SANDBOX_TIMEOUT,
        "generation_config": generation_settings,
    }
    if engine_settings:
        settings["engine_settings"] = engine_settings

    contracts = {
        "settings_contract": MBPPSettings,
        "record_contract": MBPPRecord,
        "report_renderer": render_mbpp_report,
    }
    if (args.experiment_dir / "config.json").is_file():
        experiment = Experiment.load(args.experiment_dir, **contracts)
    else:
        experiment = Experiment.create(
            args.experiment_dir,
            title="MBPP evaluation",
            methodology="Generate one Python solution per task and run all standard MBPP tests.",
            **contracts,
        )
    config = BenchmarkConfig(
        benchmark="mbpp", short_title=kind, note=args.note, settings=settings, environment=environment,
    )
    run_id = experiment.start_benchmark(config)
    print(f"Saving task results in {experiment.benchmarks_dir / run_id}")
    records = []
    first_generation_time = None
    total_generation_time = 0.0
    total_evaluation_time = 0.0
    for generation_time, generation_records in generated_records:
        if first_generation_time is None:
            first_generation_time = generation_time

        total_generation_time += generation_time
        for example, record in generation_records:
            evaluation_start = perf_counter()
            evaluation = evaluate_tests(docker, record["solution"], example)
            evaluation_time = perf_counter() - evaluation_start

            total_evaluation_time += evaluation_time

            record.update(evaluation)
            experiment.update_benchmark(run_id, [record])
            records.append(record)
            status = "PASS" if record["passed"] else "FAIL"
            print(f"MBPP {example['task_id']}: {status}")

    passed_count = sum(record["passed"] for record in records)
    pass_at_1 = passed_count / num_examples
    completion_formats = Counter(record["completion_format"] for record in records)
    elapsed_seconds = perf_counter() - started_at
    run_dir = experiment.finish_benchmark(
        run_id,
        tables=[ResultTable(
            title="MBPP summary",
            columns=["Measure", "Value"],
            rows=[
                ["pass_at_1", pass_at_1],
                ["passed", passed_count],
                ["total", num_examples],
                ["elapsed_seconds", elapsed_seconds],
                ["model_init_time", model_init_time],
                ["first_generation_time", first_generation_time],
                ["generation_seconds", total_generation_time],
                ["evaluation_seconds", total_evaluation_time],
                *[[name, completion_formats[name]] for name in COMPLETION_FORMATS],
                ["starts_with_markdown_count", sum(record["starts_with_markdown"] for record in records)],
                ["other_top_level_statement_count", sum(record["has_other_top_level_statement"] for record in records)],
            ],
        )],
    )

    comparison_report = experiment.write_report(metrics={
        "Elapsed time (s)": lambda result: f"{seconds:.2f}" if (seconds := mbpp_get_summary_table_element(result, "elapsed_seconds")) is not None else "",
        "Model init time (s)": lambda result: f"{seconds:.2f}" if (seconds := mbpp_get_summary_table_element(result, "model_init_time")) is not None else "",
        "First generation time (s)": lambda result: f"{seconds:.2f}" if (seconds := mbpp_get_summary_table_element(result, "first_generation_time")) is not None else "",
        "Generation time (s)": lambda result: f"{seconds:.2f}" if (seconds := mbpp_get_summary_table_element(result, "generation_seconds")) is not None else "",
        "Evaluation time (s)": lambda result: f"{seconds:.2f}" if (seconds := mbpp_get_summary_table_element(result, "evaluation_seconds")) is not None else "",
        "Pass@1": lambda result: f'{sum(row["passed"] for row in result["records"]) / len(result["records"]):.1%}',
        "Raw Python": lambda result: f'{sum(row["completion_format"] == "raw_python" for row in result["records"]) / len(result["records"]):.1%}',
    })
    print(f"pass@1: {passed_count}/{num_examples} ({pass_at_1:.1%})")
    print(f"Elapsed time: {elapsed_seconds:.2f} s")
    print(f"HTML report: {run_dir / 'report.html'}")
    print(f"Experiment comparison: {comparison_report}")


if __name__ == "__main__":
    main()
