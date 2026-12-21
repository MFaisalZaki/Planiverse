"""Planiverse environments as Unified Planning problems, for tools that speak only UP.

The simulator is the semantics: a fluent holds the id of the current simulator state in a
table the problem keeps, and every action is a *simulated effect* that steps that state.
Which actions exist is only known state by state, so an action is created the first time its
name is asked for, which is what lets a plan file be read back against a fresh problem. An
action the current state does not offer raises `UPInvalidActionError`, which UP's validator
reports as inapplicable. `problem` is the factory up-lab calls for a `format: python` task.
"""
import re

from unified_planning.exceptions import UPInvalidActionError
from unified_planning.model import Fluent, InstantaneousAction, Problem, SimulatedEffect
from unified_planning.plans import ActionInstance, SequentialPlan
from unified_planning.shortcuts import BoolType, IntType

from planiverse.environments import make


def label(action):
    """The UP action name of a simulator action."""
    return re.sub(r"\W+", "_", str(action))


def _successors(env, state):
    """`env.successors` keyed on label: (action, successor) by name."""
    pairs = env.successors(state)
    successors = {label(a): (a, s) for a, s in pairs}
    assert len(successors) == len(pairs), "two actions share a label"
    return successors


class SimulatorProblem(Problem):
    """A UP `Problem` whose actions are made on demand and stepped by the simulator."""

    def __init__(self, env, name):
        super().__init__(name)
        self.env = env
        self.states = [env.reset()[0]]
        self.state = Fluent("simulator_state", IntType())
        self.goal = Fluent("simulator_goal", BoolType())
        self.add_fluent(self.state, default_initial_value=0)
        self.add_fluent(self.goal, default_initial_value=env.is_goal(self.states[0]))
        self.add_goal(self.goal)

    def has_action(self, name):
        if not super().has_action(name):
            self.add_action(self._make(name))
        return True

    def action(self, name):
        self.has_action(name)
        return super().action(name)

    def has_name(self, name):
        # UP asks this before adding any element; answering through `has_action` would
        # create an action for every fluent name, and loop forever on a fresh-name search.
        return (any(a.name == name for a in self.actions) or self.has_fluent(name)
                or self.has_object(name) or self.has_type(name))

    @property
    def kind(self):
        # Declared even before any action exists, so a planner picked on the kind of a fresh
        # problem is one that can run simulated effects.
        kind = super().kind
        kind.set_simulated_entities("SIMULATED_EFFECTS")
        return kind

    def _make(self, name):
        def step(problem, state, parameters):
            current = self.states[state.get_value(self.state()).int_constant_value()]
            successors = _successors(self.env, current)
            if name not in successors:
                raise UPInvalidActionError(f"{name} is not applicable here")
            self.states.append(successors[name][1])
            em = self.environment.expression_manager
            return [em.Int(len(self.states) - 1), em.Bool(self.env.is_goal(self.states[-1]))]

        action = InstantaneousAction(name)
        action.set_simulated_effect(SimulatedEffect([self.state(), self.goal()], step))
        return action

    def plan(self, actions):
        """A `SequentialPlan` of these simulator actions."""
        return SequentialPlan([ActionInstance(self.action(label(a))) for a in actions],
                              self.environment)

    def simulator_actions(self, plan):
        """The simulator actions of a UP plan, replayed from the initial state."""
        state, actions = self.env.reset()[0], []
        for instance in plan.actions:
            action, state = _successors(self.env, state)[instance.action.name]
            actions.append(action)
        return actions


def problem(env, index=None, seed=None, **options):
    """The UP problem of an environment's instance; arguments as for `make`."""
    environment = make(env, index=index, seed=seed, **options)
    return SimulatorProblem(environment, f"{env}_{seed if index is None else index}")
