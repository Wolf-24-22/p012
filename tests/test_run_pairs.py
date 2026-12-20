"""Tests for eval.run_pairs (all systems, benchmarks, 3-seed CIs, resume)."""

from __future__ import annotations

from eval.run_pairs import ALL_SYSTEMS, run_pairs_evaluation
from models.client import GroqClient, HTTPResponse
from models.config import load_config


def test_run_pairs_dry_run_lists_all_nine_systems(tmp_path) -> None:
    dry = run_pairs_evaluation(output_dir=tmp_path, dry_run=True, limit=20)
    assert dry["dry_run"] is True
    assert dry["n_test_pairs_per_seed"] == 20
    assert dry["systems"] == list(ALL_SYSTEMS)
    assert "sim_ft" in dry["systems"]
    assert "llm_judge_verified" in dry["systems"]
    assert "cross_encoder_ots" in dry["systems"]
    assert "cross_encoder_ft" in dry["systems"]
    assert len(dry["systems"]) == 10
    assert dry["seeds"] == [42, 1337, 2026]
    assert "split_counts" in dry
    assert len(dry["protocol_sha256"]) == 64


def test_run_pairs_three_seed_aggregation_and_external_loaders(tmp_path) -> None:
    qqp = tmp_path / "qqp.tsv"
    qqp.write_text(
        "id\tqid1\tqid2\tquestion1\tquestion2\tis_duplicate\n"
        "1\t10\t11\tHow to sort a list in Python?\tWhat is the way to sort a Python list?\t1\n"
        "2\t12\t13\tHow to boil eggs?\tHow to bake bread?\t0\n",
        encoding="utf-8",
    )
    paws = tmp_path / "paws.tsv"
    paws.write_text(
        "id\tsentence1\tsentence2\tlabel\n"
        "1\tAlice met Bob in Rome.\tBob met Alice in Rome.\t0\n",
        encoding="utf-8",
    )
    stsb = tmp_path / "stsb.tsv"
    stsb.write_text(
        "index\tsentence1\tsentence2\tscore\n"
        "1\tA man plays guitar.\tA man is playing a guitar.\t4.8\n"
        "2\tA bird flies.\tA car drives.\t0.2\n",
        encoding="utf-8",
    )

    def fake_transport(url, headers, payload, timeout):
        return HTTPResponse(
            status_code=200,
            headers={},
            json_data={
                "choices": [{"message": {"content": '{"equivalent": false, "confidence": 0.9}'}}],
                "usage": {"prompt_tokens": 100, "completion_tokens": 15},
            },
        )

    fake_client = GroqClient(
        load_config(),
        api_key="test-key",
        cache_path=tmp_path / "c.sqlite",
        log_path=tmp_path / "l.jsonl",
        transport=fake_transport,
    )

    res = run_pairs_evaluation(
        output_dir=tmp_path,
        offline_smoke=True,
        limit=16,
        seeds=(42, 1337, 2026),
        include_lofo=False,
        include_ablations=False,
        resume=False,
        qqp_path=qqp,
        paws_path=paws,
        stsb_path=stsb,
        groq_client=fake_client,
    )
    assert "sim_ft" in res["systems"]
    assert "llm_judge_verified" in res["systems"]
    assert "bi_encoder_borderline" in res["systems"]
    agg = res["systems_aggregated"]["bi_encoder_borderline"]
    assert agg["across_seeds"]["false_positive_hit_rate"]["ci_type"] == "across_seeds_t_interval"
    assert agg["across_seeds"]["false_positive_hit_rate"]["n_seeds"] == 3
    assert agg["pooled_over_pairs"]["ci_type"] == "pooled_pairs_wilson_95"
    assert (tmp_path / "pairs_results.json").exists()
    assert (tmp_path / "checkpoints" / "pairs" / "seed_42.json").exists()

    # Second call should resume cleanly from disk.
    res2 = run_pairs_evaluation(
        output_dir=tmp_path,
        offline_smoke=True,
        limit=16,
        seeds=(42, 1337, 2026),
        include_lofo=False,
        include_ablations=False,
        resume=True,
        qqp_path=qqp,
        paws_path=paws,
        stsb_path=stsb,
        groq_client=fake_client,
    )
    assert res2["run_fingerprint"] == res["run_fingerprint"]


def test_scaled_loader_returns_frozen_split_without_resplitting(monkeypatch) -> None:
    """--scaled must hand back build_scaled_dataset's FROZEN split, never a re-split."""
    import eval.run_pairs as rp
    from data import PromptPair
    from data.splits import DatasetSplit

    def _pair(pid: str, label: int) -> PromptPair:
        return PromptPair(
            pair_id=pid,
            prompt_a=f"a {pid}",
            prompt_b=f"b {pid}",
            label=label,
            source="perturb",
            family="numeric" if label == 0 else "eq_word_order",
            source_question_id=f"src_{pid}",
        )

    frozen = DatasetSplit(
        name="frozen",
        train=[_pair("tr1", 1), _pair("tr2", 0)],
        dev=[_pair("dv1", 1)],
        test=[_pair("te1", 0)],
    )
    all_pairs = frozen.train + frozen.dev + frozen.test

    def _fake_build(**_: object):
        return all_pairs, frozen, {"easy_negatives": {}}, None

    monkeypatch.setattr(rp, "build_scaled_dataset", _fake_build)
    pairs, sources, _, split = rp._load_all_datasets(seed=42, scaled=True, encoder=object())

    assert split is frozen
    assert [p.pair_id for p in split.test] == ["te1"]
    assert len(pairs) == 4
    assert sources == ["scaled(qqp_hard_neg+paws+perturb)"]
