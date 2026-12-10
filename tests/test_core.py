import json

import pytest

from quantlab.config import load_run_config
from quantlab import benchmark
from quantlab.devices import get_device
from quantlab.evaluate import answer_matches, parse_llama_perplexity, perplexity_chunk_starts
from quantlab.estimator import estimate_memory, parse_parameter_count
from quantlab.formats import get_format
from quantlab.orchestrate import parse_methods, run_matrix
from quantlab.report import pareto_frontier, write_html_report
from quantlab.runner import parse_bits
from quantlab.storage import RunStore, validate_run_id


def test_memory_estimate_and_format_lookup():
    estimate = estimate_memory(1, get_format("q4_k_m"), runtime_reserve_gib=0)
    assert estimate.weights_gib == pytest.approx(4.8 * 1_000_000_000 / 8 / 1024**3)
    assert estimate.total_gib == estimate.weights_gib


@pytest.mark.parametrize("model, expected", [("Qwen2.5-14B-Instruct", 14), ("org/model-0.5b", 0.5), ("model 7 B v2", 7)])
def test_parameter_count_parsing(model, expected):
    assert parse_parameter_count(model) == expected


def test_invalid_parameter_count_and_format_fail_clearly():
    with pytest.raises(ValueError, match="Could not infer"):
        parse_parameter_count("model-without-size")
    with pytest.raises(ValueError, match="Unknown format"):
        get_format("not-a-format")


def test_config_validation_and_list_normalization(tmp_path):
    config_path = tmp_path / "run.json"
    config_path.write_text(json.dumps({"model": "org/model", "methods": ["gguf:Q4_K_M", "bnb:4"], "tasks": ["mmlu"]}))
    config = load_run_config(config_path)
    assert config["methods"] == "gguf:Q4_K_M,bnb:4"
    assert config["tasks"] == "mmlu"

    config_path.write_text('{"surprise": true}')
    with pytest.raises(ValueError, match="Unknown configuration keys"):
        load_run_config(config_path)


def test_method_matrix_validation():
    assert parse_methods("GGUF:q4_k_m,bnb:NF4,gptq:4BIT") == [("gguf", "Q4_K_M"), ("bnb", "nf4"), ("gptq", "4bit")]
    with pytest.raises(ValueError, match="Duplicate"):
        parse_methods("gguf:Q4_K_M,GGUF:q4_k_m")
    with pytest.raises(ValueError, match="Unsupported"):
        parse_methods("unknown:4")


def test_benchmark_sweep_runs_each_parameter_combination(monkeypatch):
    calls = []

    def fake_benchmark(model_path, **kwargs):
        calls.append((model_path, kwargs))
        return {"tok_s": 10.0}

    monkeypatch.setattr(benchmark, "benchmark_gguf", fake_benchmark)
    results = benchmark.benchmark_sweep(
        "model.gguf", "llama.cpp", 2, [1, 2], [128], [16, 32], ["auto"]
    )
    assert len(calls) == 4
    assert len(results) == 4
    assert results[0]["kv_cache_dtype"] == "f16"
    assert {row["batch_size"] for row in results} == {1, 2}


def test_benchmark_sweep_rejects_empty_dimensions():
    with pytest.raises(ValueError, match="dimension"):
        benchmark.benchmark_sweep("model.gguf", "llama.cpp", 1, [], [128], [16], ["f16"])


def test_run_store_round_trip_and_run_id_validation(tmp_path):
    store = RunStore(tmp_path / "results.sqlite")
    store.create_run("run-1", "org/model", "test-device", {"methods": [["gguf", "Q4_K_M"]]})
    run = store.get_run("run-1")
    assert run["config"] == {"methods": [["gguf", "Q4_K_M"]]}
    assert store.run_exists("run-1")
    with pytest.raises(ValueError, match="Run ID"):
        validate_run_id("../outside")


def test_resume_rejects_different_configuration_and_reuses_matching_run(tmp_path, monkeypatch):
    def fake_quantize(model, method, variant, output_dir, calibration_file=None):
        output_dir.mkdir(parents=True, exist_ok=True)
        artifact = output_dir / "model.gguf"
        artifact.write_bytes(b"model")
        return artifact

    monkeypatch.setattr("quantlab.orchestrate.quantize_model", fake_quantize)
    options = dict(
        model="org/model",
        methods=[("gguf", "Q4_K_M")],
        device="test-device",
        output_root=tmp_path,
        repeats=1,
    )
    run_id, rows = run_matrix(**options, run_id="resume-test")
    assert run_id == "resume-test"
    assert rows[0]["status"] == "completed"

    with pytest.raises(ValueError, match="different configuration"):
        run_matrix(**{**options, "model": "org/other-model"}, run_id=run_id)

    resumed_id, resumed_rows = run_matrix(**options, run_id=run_id)
    assert resumed_id == run_id
    assert resumed_rows[0]["status"] == "completed"


def test_pareto_frontier_and_html_escaping(tmp_path):
    rows = [
        {"method": "gguf", "variant": "Q4", "status": "completed", "perplexity": 5, "size_gib": 4, "tok_s": 10},
        {"method": "gguf", "variant": "Q5", "status": "completed", "perplexity": 6, "size_gib": 5, "tok_s": 8},
        {"method": "gguf", "variant": "Q6", "status": "failed", "perplexity": 2, "size_gib": 2, "tok_s": 20},
    ]
    assert [row["variant"] for row in pareto_frontier(rows)] == ["Q4"]
    report_path = write_html_report("run<&", rows, tmp_path / "report.html")
    content = report_path.read_text(encoding="utf-8")
    assert "run&lt;&amp;" in content
    assert "Q5" in content


def test_pareto_frontier_ignores_rows_missing_measured_metrics():
    def row(variant, perplexity, size, speed=None):
        return {"method": "gguf", "variant": variant, "status": "completed", "perplexity": perplexity, "size_gib": size, "tok_s": speed}

    # No benchmark ran: the frontier is perplexity vs size, and a row without perplexity is not on it.
    rows = [row("Q4", 6.0, 4.0), row("Q5", 6.5, 5.0), row("Q8", None, 8.0)]
    assert [item["variant"] for item in pareto_frontier(rows)] == ["Q4"]
    # A row missing throughput while others have it is not assumed optimal.
    rows = [row("Q4", 6.0, 4.0, 20.0), row("Q5", 5.5, 5.0, 15.0), row("Q8", 5.0, 8.0)]
    assert [item["variant"] for item in pareto_frontier(rows)] == ["Q4", "Q5"]
    # Size alone is not a trade-off.
    assert pareto_frontier([row("Q4", None, 4.0)]) == []


def test_perplexity_protocol_matches_llama_perplexity():
    assert perplexity_chunk_starts(4096, 2048) == [0, 2048]
    assert perplexity_chunk_starts(7000, 2048) == [0, 2048, 4096]
    with pytest.raises(ValueError, match="at least 4096 tokens"):
        perplexity_chunk_starts(4095, 2048)
    output = (
        "perplexity: calculating perplexity over 4 chunks, n_ctx=2048\n"
        "perplexity: 2.34 seconds per pass - ETA 0.15 minutes\n"
        "[1]6.1234,[2]6.5432,[3]6.7000,[4]6.8123,\n"
        "Final estimate: PPL = 6.8123 +/- 0.04567\n"
    )
    assert parse_llama_perplexity(output) == 6.8123


def test_answer_matching_accepts_trailing_text_only_at_a_word_boundary():
    assert answer_matches("  Paris. It is the capital of France.", "paris")
    assert answer_matches("New   York", "new york")
    assert not answer_matches("Parisian food", "Paris")
    assert not answer_matches("42", "4")
    assert not answer_matches("The answer is Paris", "Paris")


def test_bit_width_parsing_is_case_insensitive():
    assert parse_bits("4") == parse_bits("4bit") == parse_bits("4BIT") == parse_bits("4bits") == 4
    with pytest.raises(ValueError, match="bit width"):
        parse_bits("four")
