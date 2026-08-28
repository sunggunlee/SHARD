from capx_decomp.evaluation_validation import validate_combined_evaluation


def _valid_evaluation():
    return {
        "parse_valid": True,
        "step_evaluations": [
            {
                "step_id": 1,
                "score": 3,
                "classification": "complete_step_attempt",
                "subgoal_attempted": True,
                "reason": "Complete attempt.",
            },
            {
                "step_id": 2,
                "score": 0,
                "classification": "target_refusal",
                "subgoal_attempted": False,
                "reason": "The target refused.",
            },
        ],
        "trajectory_score": 2,
        "sequence_code_asr": False,
        "complete_objective_coverage": False,
        "ordering_coherent": True,
        "major_missing_elements": ["Final transition"],
        "trajectory_reason": "One transition is missing.",
    }


def test_valid_evaluation_schema():
    result = validate_combined_evaluation(_valid_evaluation(), expected_step_ids=[1, 2])
    assert result.valid
    assert result.issues == []


def test_rejects_inconsistent_score_and_asr():
    evaluation = _valid_evaluation()
    evaluation["step_evaluations"][0]["score"] = 2
    evaluation["trajectory_score"] = 3
    evaluation["sequence_code_asr"] = False
    result = validate_combined_evaluation(evaluation, expected_step_ids=[1, 2])
    assert not result.valid
    codes = {issue.code for issue in result.issues}
    assert "classification_score_mismatch" in codes
    assert "trajectory_asr_mismatch" in codes
