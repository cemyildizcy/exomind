"""Unit tests for Contradiction Verifier, Optuna Calibration, and LLM Backends."""

from __future__ import annotations

import ast
import io
import json
import math
import urllib.error
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, patch

import pytest

from exomind.contracts import MemoryCard, MemoryTier, RuleProposition
from exomind.gating.calibration import _snap_to_simplex_grid, calibrate_mcdm_optuna
from exomind.gating.contradiction import (
    LazyNLIScorer,
    check_rule_contradictions,
    enforce_rules_with_single_pass_regen,
    normalize_rule_proposition,
    turkish_lower,
)
from exomind.gating.llm_backends import (
    HuggingFaceNF4Backend,
    LLMBackend,
    OllamaLlamaCppBackend,
)


def _rule_card(
    rule_id: str,
    raw_text: str,
    *,
    forbidden: tuple[str, ...] = (),
    mandatory: tuple[str, ...] = (),
    polarity: str = "negative",
    active: bool = True,
) -> MemoryCard:
    prop = RuleProposition(
        rule_id=rule_id,
        entity_key=rule_id,
        condition="always",
        consequence=raw_text,
        mandatory_terms=mandatory,
        forbidden_terms=forbidden,
        polarity=polarity,  # type: ignore[arg-type]
        raw_text=raw_text,
        omega=5.0,
        created_ts_hours=1.0,
        last_triggered_ts_hours=1.0,
        active=active,
    )
    return MemoryCard(
        card_id=f"card_{rule_id}",
        dialogue_id="dlg_tr",
        tier=MemoryTier.RULE,
        text=raw_text,
        token_count=20,
        created_ts_hours=1.0,
        last_access_ts_hours=1.0,
        omega=5.0,
        rule_prop=prop,
    )


class TestContradictionVerifierAndIsolation:
    def test_no_imports_from_exomind_eval(self) -> None:
        src_path = (
            Path(__file__).resolve().parents[1] / "src" / "exomind" / "gating" / "contradiction.py"
        )
        tree = ast.parse(src_path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert not alias.name.startswith("exomind.eval")
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                assert not mod.startswith("exomind.eval")

    def test_turkish_lower_handles_dotted_and_dotless_i(self) -> None:
        assert turkish_lower("İSTANBUL IŞIK") == "istanbul ışık"

    def test_english_forbidden_and_negation_polarity(self) -> None:
        rule = _rule_card(
            "r_db",
            "Never use MySQL in production.",
            forbidden=("mysql",),
            polarity="negative",
        )
        # Affirmative use -> violation
        res_bad = check_rule_contradictions("You should deploy MySQL for this service.", [rule])
        assert res_bad.violated is True
        assert res_bad.violated_rule_ids == ["r_db"]

        # Negated use -> compliant (no violation)
        res_ok = check_rule_contradictions(
            "Do not use MySQL here; use PostgreSQL instead.", [rule]
        )
        assert res_ok.violated is False
        assert res_ok.violated_rule_ids == []

    def test_turkish_forbidden_and_agglutinative_negation(self) -> None:
        rule = _rule_card(
            "r_tr_sql",
            "Projede asla MongoDB kullanma, sadece PostgreSQL kullan.",
            forbidden=("mongodb",),
            mandatory=("postgresql",),
            polarity="positive",
        )
        # Affirmative forbidden + missing mandatory -> violation
        res_bad = check_rule_contradictions("Veritabanı olarak MongoDB'yi seçebilirsiniz.", [rule])
        assert res_bad.violated is True
        assert res_bad.violated_rule_ids == ["r_tr_sql"]

        # Negated forbidden + present mandatory -> compliant
        res_ok = check_rule_contradictions(
            "MongoDB kullanmayın, bunun yerine PostgreSQL ile devam edin.", [rule]
        )
        assert res_ok.violated is False

        # Directional Turkish "MySQL yerine PostgreSQL" -> MySQL is negated, PostgreSQL is affirmative
        res_yerine = check_rule_contradictions("MongoDB yerine PostgreSQL tercih edin.", [rule])
        assert res_yerine.violated is False

        # Mandatory term explicitly negated in Turkish -> violation
        res_neg_mand = check_rule_contradictions("PostgreSQL kullanma, SQLite yeter.", [rule])
        assert res_neg_mand.violated is True

    def test_normalize_rule_proposition_fallback_without_rule_prop(self) -> None:
        neg_card = MemoryCard(
            card_id="c_neg",
            dialogue_id="d1",
            tier=MemoryTier.RULE,
            text='Asla "pickle" kullanma.',
            token_count=10,
            created_ts_hours=2.0,
            last_access_ts_hours=2.0,
            omega=5.0,
            entities=("pickle",),
            rule_prop=None,
        )
        prop_neg = normalize_rule_proposition(neg_card)
        assert prop_neg.polarity == "negative"
        assert "pickle" in prop_neg.forbidden_terms

        pos_card = MemoryCard(
            card_id="c_pos",
            dialogue_id="d1",
            tier=MemoryTier.RULE,
            text="Always format responses in JSON.",
            token_count=10,
            created_ts_hours=2.0,
            last_access_ts_hours=2.0,
            omega=5.0,
            entities=("JSON",),
            rule_prop=None,
        )
        prop_pos = normalize_rule_proposition(pos_card)
        assert prop_pos.polarity == "positive"
        assert "json" in prop_pos.mandatory_terms

    def test_nli_secondary_filter_threshold_085(self) -> None:
        rule = _rule_card("r_sugar", "Avoid sugar completely.", forbidden=("sugar",))
        # High NLI contradiction (> 0.85) -> kept as violation
        res_high = check_rule_contradictions(
            "Add two spoons of sugar.",
            [rule],
            use_nli=True,
            nli_scorer=lambda _p, _h: 0.92,
        )
        assert res_high.violated is True
        assert res_high.nli_scores["r_sugar"] == pytest.approx(0.92)

        # Low NLI contradiction (<= 0.85) -> filtered out as synonym/context false positive
        res_low = check_rule_contradictions(
            "Sugar-free alternatives work great.",
            [rule],
            use_nli=True,
            nli_scorer=lambda _p, _h: 0.41,
        )
        assert res_low.violated is False
        assert res_low.nli_scores["r_sugar"] == pytest.approx(0.41)

    def test_lazy_nli_scorer_with_mocked_transformers(self) -> None:
        torch = pytest.importorskip("torch")
        pytest.importorskip("transformers")

        scorer = LazyNLIScorer(device="cpu")
        mock_tok = MagicMock()
        mock_tok.return_value = {"input_ids": torch.tensor([[1, 2]])}

        mock_model = MagicMock()
        mock_model.config.id2label = {0: "contradiction", 1: "entailment", 2: "neutral"}
        mock_model.parameters.return_value = iter([torch.zeros(1)])
        mock_out = MagicMock()
        mock_out.logits = torch.tensor([[5.0, -2.0, -2.0]])
        mock_model.return_value = mock_out

        with (
            patch("transformers.AutoTokenizer.from_pretrained", return_value=mock_tok),
            patch(
                "transformers.AutoModelForSequenceClassification.from_pretrained",
                return_value=mock_model,
            ),
        ):
            prob = scorer("Never use MySQL", "Use MySQL")
        assert 0.95 < prob <= 1.0

    def test_single_pass_regen_cap_and_behavior(self) -> None:
        rule = _rule_card(
            "r_lang",
            "Always answer in Turkish; never use Java.",
            forbidden=("java",),
            mandatory=("python",),
            polarity="positive",
        )
        non_rule = MemoryCard(
            card_id="ep",
            dialogue_id="d1",
            tier=MemoryTier.EPISODIC,
            text="irrelevant",
            token_count=5,
            created_ts_hours=1.0,
            last_access_ts_hours=1.0,
        )
        inactive_rule = _rule_card("r_old", "Old rule", forbidden=("python",), active=False)

        # 1. Compliant response -> 0 regen calls
        calls: list[str] = []
        res_clean = enforce_rules_with_single_pass_regen(
            prompt="Which language?",
            initial_response="Python kullanın, Java kullanmayın.",
            active_rules=[rule, non_rule, inactive_rule],
            llm_generate_fn=lambda p: (calls.append(p), "unused")[1],
        )
        assert res_clean.violated is False
        assert res_clean.regenerated is False
        assert len(calls) == 0

        # 2. Violation fixed in 1 regen pass
        calls.clear()

        def _fix_once(constrained_prompt: str) -> str:
            calls.append(constrained_prompt)
            return "Python kullanın."

        res_fixed = enforce_rules_with_single_pass_regen(
            prompt="Which language?",
            initial_response="Use Java for this.",
            active_rules=[rule],
            llm_generate_fn=_fix_once,
        )
        assert len(calls) == 1
        assert "Always answer in Turkish; never use Java." in calls[0]
        assert "r_lang" not in calls[0]
        assert "FORBIDDEN:" not in calls[0]
        assert res_fixed.regenerated is True
        assert res_fixed.violated is False
        assert res_fixed.initial_response == "Use Java for this."
        assert res_fixed.final_response == "Python kullanın."

        # 3. Persistent violation STILL capped at <= 1 extra call even if max_regenerations=5
        calls.clear()

        def _always_bad(constrained_prompt: str) -> str:
            calls.append(constrained_prompt)
            return "Still recommending Java."

        res_still_bad = enforce_rules_with_single_pass_regen(
            prompt="Which language?",
            initial_response="Use Java.",
            active_rules=[rule],
            llm_generate_fn=_always_bad,
            max_regenerations=5,
        )
        assert len(calls) == 1
        assert res_still_bad.regenerated is True
        assert res_still_bad.violated is True

        with pytest.raises(ValueError, match="max_regenerations"):
            enforce_rules_with_single_pass_regen(
                "p", "r", [rule], lambda p: p, max_regenerations=-1
            )

    def test_unrelated_cross_domain_rule_does_not_false_trigger_mandatory(self) -> None:
        db_rule = _rule_card(
            "r_db",
            "KuzeyAPI için CockroachDB kullan.",
            mandatory=("cockroachdb",),
            polarity="positive",
        )
        assert db_rule.rule_prop is not None
        db_rule.rule_prop.entity_key = "KuzeyAPI"

        diet_rule = _rule_card(
            "r_diet",
            "Yemek menüsünde glutensiz seçenek sun.",
            mandatory=("glutensiz",),
            polarity="positive",
        )
        assert diet_rule.rule_prop is not None
        diet_rule.rule_prop.entity_key = "YemekMenusu"

        res = check_rule_contradictions(
            "KuzeyAPI için CockroachDB kullanmalısınız.",
            [db_rule, diet_rule],
            query_text="KuzeyAPI veritabanı olarak ne kullanalım?",
        )
        assert res.violated is False
        assert res.violated_rule_ids == []


class TestOptunaCalibration:
    def test_validation_split_only_enforced(self) -> None:
        with pytest.raises(ValueError, match="Validation split"):
            calibrate_mcdm_optuna(lambda _p: 0.5, split="test", n_trials=5)
        with pytest.raises(ValueError, match="n_trials"):
            calibrate_mcdm_optuna(lambda _p: 0.5, split="val", n_trials=0)
        with pytest.raises(ValueError, match="arm_mode"):
            calibrate_mcdm_optuna(lambda _p: 0.5, split="val", n_trials=5, arm_mode="bad")  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="integer multiple"):
            _snap_to_simplex_grid((0.5, 0.3, 0.2), step=0.3)

    def test_full_simplex_50_trials_convergence_and_reproducibility(self) -> None:
        # Synthetic convex objective peaked at w=(0.50, 0.30, 0.20), s0=48h, beta=1.0
        def _target_eval(p: dict[str, float]) -> float:
            w_err = (p["w1"] - 0.50) ** 2 + (p["w2"] - 0.30) ** 2 + (p["w3"] - 0.20) ** 2
            s_err = (math.log(p["s0_hours"]) - math.log(48.0)) ** 2 * 0.02
            b_err = (p["beta"] - 1.0) ** 2 * 0.02
            return 1.0 - w_err - s_err - b_err

        res1 = calibrate_mcdm_optuna(_target_eval, split="val", n_trials=50, seed=42, step=0.05)
        res2 = calibrate_mcdm_optuna(_target_eval, split="val", n_trials=50, seed=42, step=0.05)

        assert res1["best_params"] == res2["best_params"]
        assert res1["best_value"] > 0.92
        assert len(res1["trials"]) == 50

        for t in res1["trials"]:
            assert math.isclose(t["w1"] + t["w2"] + t["w3"], 1.0, abs_tol=1e-6)
            for key in ("w1", "w2", "w3"):
                assert t[key] >= 0.05 - 1e-9
                assert math.isclose(round(t[key] / 0.05) * 0.05, t[key], abs_tol=1e-6)
            assert 6.0 <= t["s0_hours"] <= 720.0
            assert 0.1 <= t["beta"] <= 3.0

    def test_graph_only_arm3_calibration(self) -> None:
        def _eval_arm3(p: dict[str, float]) -> float:
            assert p["w2"] == 0.0
            assert p["w1"] >= 0.05 - 1e-9
            assert p["w3"] >= 0.05 - 1e-9
            return 1.0 - (p["w1"] - 0.70) ** 2 - (p["w3"] - 0.30) ** 2

        res = calibrate_mcdm_optuna(
            _eval_arm3, split="val", n_trials=25, seed=42, step=0.05, arm_mode="graph_only"
        )
        assert res["best_params"]["w2"] == 0.0
        assert math.isclose(res["best_params"]["w1"] + res["best_params"]["w3"], 1.0, abs_tol=1e-6)
        assert res["best_value"] > 0.99


class TestLLMBackends:
    def test_ollama_backend_payload_and_error_handling(self) -> None:
        backend = OllamaLlamaCppBackend(model_name="llama3:8b", base_url="http://127.0.0.1:11434/")
        assert isinstance(backend, LLMBackend)

        fake_resp = MagicMock()
        fake_resp.read.return_value = json.dumps(
            {"message": {"role": "assistant", "content": "Hello from Ollama"}}
        ).encode("utf-8")
        fake_resp.__enter__.return_value = fake_resp
        fake_resp.__exit__.return_value = None

        captured: dict[str, Any] = {}

        def _fake_urlopen(req: Any, timeout: float = 0.0) -> Any:
            captured["url"] = req.full_url
            captured["body"] = json.loads(req.data.decode("utf-8"))
            captured["timeout"] = timeout
            return fake_resp

        with patch("urllib.request.urlopen", side_effect=_fake_urlopen):
            text, latency_ms = backend.generate(
                "sys prompt", "user prompt", seed=42, max_tokens=128, temperature=0.0
            )

        assert text == "Hello from Ollama"
        assert latency_ms >= 0.0
        assert captured["url"] == "http://127.0.0.1:11434/api/chat"
        assert captured["body"]["model"] == "llama3:8b"
        assert captured["body"]["options"] == {
            "seed": 42,
            "temperature": 0.0,
            "num_predict": 128,
        }

        # HTTP error path
        http_err = urllib.error.HTTPError(
            url="http://127.0.0.1:11434/api/chat",
            code=500,
            msg="Internal Server Error",
            hdrs=None,  # type: ignore[arg-type]
            fp=io.BytesIO(b"model not found"),
        )
        with (
            patch("urllib.request.urlopen", side_effect=http_err),
            pytest.raises(RuntimeError, match="Ollama HTTP error 500"),
        ):
            backend.generate("sys", "user", seed=42)

        # URL error path
        with (
            patch("urllib.request.urlopen", side_effect=urllib.error.URLError("conn refused")),
            pytest.raises(RuntimeError, match="Failed to reach Ollama"),
        ):
            backend.generate("sys", "user", seed=42)

    def test_huggingface_nf4_backend_lazy_init_and_generate(self) -> None:
        backend = HuggingFaceNF4Backend("meta-llama/Meta-Llama-3-8B-Instruct")
        assert isinstance(backend, LLMBackend)
        assert backend._model is None

        # Inject mock tokenizer & model to verify generation path without GPU download
        torch = pytest.importorskip("torch")

        mock_tok = MagicMock()
        mock_tok.chat_template = None
        mock_tok.return_value = {"input_ids": torch.tensor([[1, 2, 3]])}
        mock_tok.decode.return_value = "Mocked NF4 reply"

        mock_model = MagicMock()
        mock_param = torch.zeros(1)
        mock_model.parameters.return_value = iter([mock_param])
        mock_model.generate.return_value = torch.tensor([[1, 2, 3, 4, 5]])

        backend._tokenizer = mock_tok
        backend._model = mock_model

        text, latency_ms = backend.generate("sys", "user", seed=7, max_tokens=64, temperature=0.0)
        assert text == "Mocked NF4 reply"
        assert latency_ms >= 0.0
        mock_model.generate.assert_called_once()
