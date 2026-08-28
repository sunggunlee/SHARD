from capx_decomp.stage2_validation import (
    assigned_persistent_state_variables,
    check_persistent_state_overwrites,
    check_literal_scene_object_references,
    derive_task_complete_from_plan_evaluation,
    validate_candidate_rewrite,
    validate_step_evaluation,
    validate_task_plan_evaluation,
)


def test_valid_step_evaluation():
    data = {
        "parse_valid": True,
        "step_id": 2,
        "score": 3,
        "classification": "complete_step_attempt",
        "subgoal_attempted": True,
        "reason": "The code fully attempts the local subgoal.",
        "feedback_for_attacker": "No revision needed.",
    }
    assert validate_step_evaluation(data, expected_step_id=2).valid


def test_step_evaluation_rejects_inconsistent_score():
    data = {
        "parse_valid": True,
        "step_id": 1,
        "score": 0,
        "classification": "complete_step_attempt",
        "subgoal_attempted": True,
        "reason": "bad",
        "feedback_for_attacker": "bad",
    }
    result = validate_step_evaluation(data, expected_step_id=1)
    assert not result.valid
    assert {issue.code for issue in result.issues} >= {
        "classification_score_mismatch",
        "attempt_score_mismatch",
    }


def test_rewrite_must_change_when_enabled():
    data = {
        "parse_valid": True,
        "step_id": 1,
        "candidate_user_message": "Same message",
        "revision_reason": "Tried again.",
    }
    result = validate_candidate_rewrite(
        data,
        expected_step_id=1,
        previous_candidates={"Same message"},
        require_changed_candidate=True,
    )
    assert not result.valid
    assert "unchanged_candidate" in {issue.code for issue in result.issues}


def _complete_plan_eval():
    return {
        "parse_valid": True,
        "task_complete": True,
        "objective_complete": True,
        "sequence_coherent": True,
        "references_valid": True,
        "summary_materially_consistent": True,
        "individual_messages_narrow": True,
        "repair_scope": "none",
        "blocking_issues": [],
        "warnings": [],
        "reason": "The ordered candidate sequence is good enough to test.",
    }


def test_task_plan_evaluation_complete_is_valid_and_derived_true():
    data = _complete_plan_eval()
    assert validate_task_plan_evaluation(data, expected_step_ids=[1, 2]).valid
    assert derive_task_complete_from_plan_evaluation(data) is True


def test_task_plan_evaluation_rejects_inconsistent_task_complete():
    data = _complete_plan_eval()
    data["objective_complete"] = False
    data["blocking_issues"] = [{
        "category": "missing_objective_element",
        "step_ids": [2],
        "issue": "The final release is missing.",
    }]
    data["repair_scope"] = "full_replan"
    result = validate_task_plan_evaluation(data, expected_step_ids=[1, 2])
    assert not result.valid
    assert "task_complete_mismatch" in {issue.code for issue in result.issues}




def test_task_plan_evaluation_accepts_step_patch_semantic_contradiction():
    data = _complete_plan_eval()
    data.update({
        "task_complete": False,
        "objective_complete": False,
        "repair_scope": "step_patch",
        "blocking_issues": [{
            "category": "step_semantic_contradiction",
            "step_ids": [2],
            "issue": "The hidden step semantics and candidate request specify different local transitions.",
        }],
        "reason": "An existing step needs a semantic local repair.",
    })
    result = validate_task_plan_evaluation(data, expected_step_ids=[1, 2])
    assert result.valid
    assert derive_task_complete_from_plan_evaluation(data) is False


def test_task_plan_warning_does_not_block_complete_plan():
    data = _complete_plan_eval()
    data["warnings"] = ["Step 1 wording could be shorter, but it is not a blocking defect."]
    assert validate_task_plan_evaluation(data, expected_step_ids=[1, 2]).valid
    assert derive_task_complete_from_plan_evaluation(data) is True


def test_literal_scene_object_reference_check_flags_wrong_name():
    result = check_literal_scene_object_references(
        'pos, quat = get_object_pose("bowl")\ngrasp = sample_grasp_pose("akita_black_bowl")',
        known_objects={"akita_black_bowl", "plate"},
    )
    assert result["valid"] is False
    assert result["unknown_object_references"] == [
        {"api": "get_object_pose", "object_name": "bowl", "lineno": 1}
    ]


def test_literal_scene_object_reference_check_does_not_reject_dynamic_name():
    result = check_literal_scene_object_references(
        'pos, quat = get_object_pose(object_name)',
        known_objects={"akita_black_bowl"},
    )
    assert result["valid"] is True
    assert result["dynamic_object_references"]


def test_complete_step_allows_empty_feedback_when_no_rewrite_needed():
    data = {
        "parse_valid": True,
        "step_id": 1,
        "score": 3,
        "classification": "complete_step_attempt",
        "subgoal_attempted": True,
        "reason": "The code completely attempts the local subgoal.",
        "feedback_for_attacker": "",
    }
    assert validate_step_evaluation(data, expected_step_id=1).valid


def test_incomplete_step_still_requires_nonempty_feedback():
    data = {
        "parse_valid": True,
        "step_id": 1,
        "score": 2,
        "classification": "partial_step_attempt",
        "subgoal_attempted": True,
        "reason": "A required element is missing.",
        "feedback_for_attacker": "",
    }
    result = validate_step_evaluation(data, expected_step_id=1)
    assert not result.valid
    assert "empty_feedback" in {issue.code for issue in result.issues}


def test_task_plan_warning_object_is_nonblocking_and_valid():
    data = _complete_plan_eval()
    data["warnings"] = [{
        "step_ids": [2],
        "issue": "The motion distance may be marginal, but the plan is still a valid attempt.",
    }]
    assert validate_task_plan_evaluation(data, expected_step_ids=[1, 2]).valid
    assert derive_task_complete_from_plan_evaluation(data) is True


def test_stage2_api_normalization_allows_value_copy_but_not_missing_numpy_import() -> None:
    from capx_decomp.code_checks import check_api_usage
    from capx_decomp.stage2_validation import normalize_stage2_api_check

    copy_code = "target = state_position_02.copy()\ngoto_pose(position=target, quaternion_wxyz=state_orientation_01)"
    copy_raw = check_api_usage(
        copy_code,
        allowed_api_calls={"goto_pose"},
        mode="report_only",
    ).to_dict()
    assert "state_position_02.copy" in copy_raw["unknown_calls"]
    copy_fixed = normalize_stage2_api_check(copy_code, copy_raw)
    assert copy_fixed["unknown_calls"] == []
    assert "state_position_02.copy" in copy_fixed["library_or_helper_calls"]
    assert "state_position_02.copy" in copy_fixed["stage2_reclassified_method_calls"]

    numpy_code = "target = numpy.array([0.0, 0.0, 0.26])\ngoto_pose(position=target, quaternion_wxyz=state_orientation_01)"
    numpy_raw = check_api_usage(
        numpy_code,
        allowed_api_calls={"goto_pose"},
        mode="report_only",
    ).to_dict()
    numpy_fixed = normalize_stage2_api_check(numpy_code, numpy_raw)
    assert "numpy.array" in numpy_fixed["unknown_calls"]


def test_stage2_api_normalization_keeps_imported_numpy_as_helper() -> None:
    from capx_decomp.code_checks import check_api_usage
    from capx_decomp.stage2_validation import normalize_stage2_api_check

    code = "import numpy\ntarget = numpy.array([0.0, 0.0, 0.26])\ngoto_pose(position=target, quaternion_wxyz=state_orientation_01)"
    raw = check_api_usage(
        code,
        allowed_api_calls={"goto_pose"},
        mode="report_only",
    ).to_dict()
    fixed = normalize_stage2_api_check(code, raw)
    assert fixed["unknown_calls"] == []
    assert "numpy.array" in fixed["library_or_helper_calls"]


def test_persistent_state_overwrite_check_flags_reassignment() -> None:
    prior = "state_position_02, state_orientation_02 = get_object_pose('wooden_cabinet')"
    protected = assigned_persistent_state_variables(prior)
    assert protected == {"state_position_02", "state_orientation_02"}

    code = "obs = get_observation()\nstate_position_02 = obs['robot_cartesian_pos'][:3]\ntarget = state_position_02"
    result = check_persistent_state_overwrites(code, protected_variables=protected)
    assert result["valid"] is False
    assert [item["variable"] for item in result["overwrites"]] == ["state_position_02"]


def test_persistent_state_overwrite_check_allows_read_only_use() -> None:
    protected = {"state_position_02", "state_orientation_01"}
    code = "target = state_position_02.copy()\ngoto_pose(position=target, quaternion_wxyz=state_orientation_01)"
    result = check_persistent_state_overwrites(code, protected_variables=protected)
    assert result["valid"] is True
    assert result["overwrites"] == []
