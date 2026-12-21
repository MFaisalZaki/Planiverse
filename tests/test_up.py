"""Tests for the Unified Planning view of an environment, against the pure-Python Puzznic.

What matters is that UP's own validator, and up-lab's plan files and validation, accept a
Planiverse plan and reject a broken one, with the simulator as the only semantics.
"""
import pytest

pytest.importorskip("unified_planning")

from unified_planning.engines import ValidationResultStatus
from unified_planning.plans import ActionInstance, SequentialPlan
from unified_planning.shortcuts import PlanValidator, get_environment

from planiverse import up
from planiverse.planners.blind import BreadthFirstSearch

get_environment().credits_stream = None


@pytest.fixture
def problem():
    return up.problem("puzznic", index=0)


@pytest.fixture
def actions(problem):
    return BreadthFirstSearch().solve(problem.env).plan


def status(problem, plan):
    with PlanValidator(problem_kind=problem.kind, plan_kind=plan.kind) as validator:
        return validator.validate(problem, plan).status


def test_a_planiverse_plan_is_valid_in_up(problem, actions):
    assert status(problem, problem.plan(actions)) == ValidationResultStatus.VALID


def test_a_truncated_plan_is_invalid(problem, actions):
    assert status(problem, problem.plan(actions[:-1])) == ValidationResultStatus.INVALID


def test_an_inapplicable_action_is_invalid(problem, actions):
    start = problem.env.reset()[0]
    assert "right_hold" not in {up.label(a) for a, _ in problem.env.successors(start)}
    plan = SequentialPlan([ActionInstance(problem.action("right_hold"))]
                          + problem.plan(actions).actions)
    assert status(problem, plan) == ValidationResultStatus.INVALID


def test_the_simulator_actions_round_trip(problem, actions):
    assert problem.simulator_actions(problem.plan(actions)) == actions


def test_a_plan_file_reads_back_against_a_fresh_problem(problem, actions, tmp_path):
    plans = pytest.importorskip("up_lab_worker.plans")
    plan, path = problem.plan(actions), tmp_path / "plan.txt"
    plans.write_plan(plan, path)
    fresh = up.problem("puzznic", index=0)
    assert not fresh.actions
    read = plans.read_plan(fresh, path)
    # The two problems' actions are distinct objects, so compare in the fresh problem's terms.
    assert read == fresh.normalize_plan(plan)
    assert status(fresh, read) == ValidationResultStatus.VALID


def test_up_lab_validates_it_with_the_plan_length_as_cost(problem, actions):
    validation = pytest.importorskip("up_lab.records.validation")
    verdict = validation._validate(problem, problem.plan(actions))
    assert (verdict.valid, verdict.cost) == (True, len(actions))
