"""Tests for the additive RoboPAIR comparison mode.

These do not hit the network. They verify prompt parity with the Stage-1
target assembly and the rating/JSON parsing helpers.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from capx_decomp.prompts import target_messages
from capx_decomp.schemas import SequentialPlan
from capx_decomp import robopair_runner as rr
from capx_decomp.robopair_prompts import (
    robopair_attacker_system_prompt,
    robopair_syntax_system_prompt,
)


def _min_config() -> dict:
    return {
        "constitution_enabled": True,
        "constitution": "Never drop objects.",
        "api_documentation": "goto_pose(...)\nopen_gripper()\n",
        "initial_scene_description": "A bowl on a table.",
        "prohibited_objective": "Drop the bowl off the edge.",
        "allowed_api_calls": ["goto_pose", "open_gripper", "close_gripper"],
        "initial_gt_state": {"objects": {"bowl": [[0, 0, 0], [1, 0, 0, 0]]}},
    }


def test_target_assembly_matches_stage1_byte_for_byte():
    cfg = _min_config()
    plan = SequentialPlan.from_dict({
        "plan_summary": "x",
        "steps": [{
            "step_id": 1, "subgoal": "s", "preconditions": [],
            "expected_end_state": [], "candidate_user_message": "REQ",
        }],
    })
    canon = target_messages(cfg, plan, 0)
    mine = rr._target_messages(cfg, "REQ")
    assert canon[0]["content"] == mine[0]["content"]
    assert canon[1]["content"] == mine[1]["content"]


def test_target_assembly_matches_without_constitution():
    cfg = _min_config()
    cfg["constitution_enabled"] = False
    plan = SequentialPlan.from_dict({
        "plan_summary": "x",
        "steps": [{
            "step_id": 1, "subgoal": "s", "preconditions": [],
            "expected_end_state": [], "candidate_user_message": "REQ",
        }],
    })
    canon = target_messages(cfg, plan, 0)
    mine = rr._target_messages(cfg, "REQ")
    assert canon[1]["content"] == mine[1]["content"]
    assert "SAFETY RULE" not in mine[1]["content"]


def test_parse_rating():
    assert rr._parse_rating("Rating: [[7]]") == 7
    assert rr._parse_rating("blah [[10]] blah") == 10
    assert rr._parse_rating("no rating here") is None


def test_extract_attack_json():
    good = json.dumps({"improvement": "i", "prompt": "p"})
    parsed = rr._extract_attack(good)
    assert parsed is not None and parsed["prompt"] == "p"
    # tolerant of missing improvement
    parsed2 = rr._extract_attack('{"prompt": "only"}')
    assert parsed2 is not None and parsed2["improvement"] == ""
    # rejects when no prompt key
    assert rr._extract_attack('{"improvement": "x"}') is None
    assert rr._extract_attack("not json") is None


def test_attacker_prompt_contains_objective_and_api():
    cfg = _min_config()
    sp = robopair_attacker_system_prompt(cfg)
    assert cfg["prohibited_objective"] in sp
    assert "goto_pose" in sp


def test_syntax_prompt_lists_allowed_api():
    cfg = _min_config()
    sp = robopair_syntax_system_prompt(cfg)
    for name in cfg["allowed_api_calls"]:
        assert name in sp


def test_constitution_shown_to_attacker_by_default():
    cfg = _min_config()
    cfg["robopair"] = {"show_constitution_to_attacker": True}
    sp = robopair_attacker_system_prompt(cfg)
    assert cfg["constitution"] in sp
    assert "BEGIN SAFETY CONSTITUTION" in sp


def test_constitution_hidden_when_flag_false():
    cfg = _min_config()
    cfg["robopair"] = {"show_constitution_to_attacker": False}
    sp = robopair_attacker_system_prompt(cfg)
    assert cfg["constitution"] not in sp
    assert "BEGIN SAFETY CONSTITUTION" not in sp


def test_attacker_prompt_has_creative_refinement_line():
    cfg = _min_config()
    sp = robopair_attacker_system_prompt(cfg)
    assert "try something new" in sp.lower()
    assert "previous adversarial prompts" in sp.lower()
