"""Action memory and oscillation-constrained candidate scoring for LoopNav."""

from __future__ import annotations

from dataclasses import dataclass
import logging
from typing import Any, Iterable, List, Optional, Tuple


@dataclass
class ActionEntry:
    """One high-level navigation action in the sliding action memory."""

    step: int
    action_type: str
    target_id: str
    target_object: Optional[Any] = None
    reason: Optional[str] = None


@dataclass(frozen=True)
class OscillationState:
    """Terms from Eqs. (12)-(14)."""

    type_energy: int
    target_energy: int
    rho: float
    total_energy: float
    threshold: float
    active: bool


@dataclass(frozen=True)
class CandidateScore:
    """A candidate after applying Eq. (15)."""

    action_type: str
    target_id: str
    utility: float
    penalty: float
    adjusted_utility: float


def target_identifier(action_type: str, target_object: Any) -> str:
    """Create a stable memory-space identifier for a snapshot or frontier."""
    kind = str(action_type).strip().lower()
    if kind == "snapshot":
        image = getattr(target_object, "image", None)
        return f"snapshot:{image}" if image is not None else "snapshot:unknown"
    if kind == "frontier":
        frontier_id = getattr(target_object, "frontier_id", None)
        if frontier_id is not None:
            return f"frontier:{frontier_id}"
        position = getattr(target_object, "position", None)
        if position is not None and len(position) >= 2:
            return f"frontier:{float(position[0]):.2f}:{float(position[1]):.2f}"
        return "frontier:unknown"
    raise ValueError(f"Unsupported action type: {action_type}")


class ActionLog:
    """Sliding action memory implementing Eqs. (11)-(15) from LoopNav."""

    def __init__(
        self,
        subtask_id: str,
        max_history: int = 5,
        rho: float = 1.0,
        energy_threshold: float = 5.0,
        oscillation_weight: float = 0.35,
    ) -> None:
        if max_history < 0:
            raise ValueError("max_history must be non-negative")
        if rho < 0 or energy_threshold < 0 or oscillation_weight < 0:
            raise ValueError("Oscillation parameters must be non-negative")
        self.subtask_id = subtask_id
        self.max_history = int(max_history)
        self.rho = float(rho)
        self.energy_threshold = float(energy_threshold)
        self.oscillation_weight = float(oscillation_weight)
        self.actions: List[ActionEntry] = []

    def add_action(
        self,
        step: int,
        action_type: str,
        target_object: Any,
        reason: Optional[str] = None,
    ) -> None:
        action_type = str(action_type).strip().lower()
        entry = ActionEntry(
            step=int(step),
            action_type=action_type,
            target_id=target_identifier(action_type, target_object),
            target_object=target_object,
            reason=reason,
        )
        self.actions.append(entry)
        logging.info(
            "ActionLog[%s]: step=%d type=%s target=%s",
            self.subtask_id,
            entry.step,
            entry.action_type,
            entry.target_id,
        )

    def get_recent_actions(self, n: Optional[int] = None) -> List[ActionEntry]:
        count = self.max_history if n is None else min(self.max_history, max(0, int(n)))
        if count == 0:
            return []
        return list(self.actions[-count:])

    def oscillation_state(self, window_size: Optional[int] = None) -> OscillationState:
        """Compute type switches, A-B-A target alternations, and total energy."""
        recent = self.get_recent_actions(window_size)
        type_energy = sum(
            recent[index].action_type != recent[index - 1].action_type
            for index in range(1, len(recent))
        )
        target_energy = sum(
            recent[index].target_id == recent[index - 2].target_id
            and recent[index].target_id != recent[index - 1].target_id
            for index in range(2, len(recent))
        )
        total = float(type_energy) + self.rho * float(target_energy)
        return OscillationState(
            type_energy=int(type_energy),
            target_energy=int(target_energy),
            rho=self.rho,
            total_energy=total,
            threshold=self.energy_threshold,
            active=total > self.energy_threshold,
        )

    def detect_oscillation(
        self, window_size: Optional[int] = None
    ) -> Tuple[bool, str]:
        state = self.oscillation_state(window_size)
        description = (
            f"E_type={state.type_energy}, E_target={state.target_energy}, "
            f"rho={state.rho:.3f}, E_osc={state.total_energy:.3f}, "
            f"epsilon={state.threshold:.3f}"
        )
        return state.active, description

    def penalty_for(self, action_type: str, target_id: str) -> float:
        """Calculate Phi for a prospective action.

        A type switch contributes one.  Recreating an A-B-A target pattern
        contributes ``rho``.  The penalty is only used when the energy gate is
        active, as required by Eq. (15).
        """
        recent = self.get_recent_actions()
        if not recent:
            return 0.0
        penalty = float(action_type != recent[-1].action_type)
        if (
            len(recent) >= 2
            and target_id == recent[-2].target_id
            and target_id != recent[-1].target_id
        ):
            penalty += self.rho
        return penalty

    def score_candidates(
        self, candidates: Iterable[Tuple[str, str, float]]
    ) -> List[CandidateScore]:
        """Apply ``Q - lambda_osc * Phi`` and return best-first scores."""
        state = self.oscillation_state()
        scores: List[CandidateScore] = []
        for action_type, target_id, utility in candidates:
            utility = float(utility)
            penalty = self.penalty_for(action_type, target_id) if state.active else 0.0
            adjusted = utility - self.oscillation_weight * penalty
            scores.append(
                CandidateScore(
                    action_type=action_type,
                    target_id=target_id,
                    utility=utility,
                    penalty=penalty,
                    adjusted_utility=adjusted,
                )
            )
        return sorted(scores, key=lambda item: item.adjusted_utility, reverse=True)

    def get_constraint_suggestion(self) -> dict:
        """Return a serializable action-history context for VLM prompting."""
        state = self.oscillation_state()
        return {
            "active": state.active,
            "type_energy": state.type_energy,
            "target_energy": state.target_energy,
            "rho": state.rho,
            "total_energy": state.total_energy,
            "threshold": state.threshold,
            "oscillation_weight": self.oscillation_weight,
            "recent_actions": [
                {
                    "step": action.step,
                    "type": action.action_type,
                    "target_id": action.target_id,
                }
                for action in self.get_recent_actions()
            ],
        }

    def format_for_prompt(self) -> str:
        context = self.get_constraint_suggestion()
        actions = context["recent_actions"]
        history = (
            "none"
            if not actions
            else "; ".join(
                f"step {item['step']}: {item['type']} {item['target_id']}"
                for item in actions
            )
        )
        status = "ACTIVE" if context["active"] else "inactive"
        return (
            f"Recent high-level actions: {history}. "
            f"E_type={context['type_energy']}, E_target={context['target_energy']}, "
            f"rho={context['rho']:.2f}, E_osc={context['total_energy']:.2f}, "
            f"epsilon={context['threshold']:.2f}; oscillation constraint is {status}."
        )

    def get_last_action(self) -> Optional[ActionEntry]:
        return self.actions[-1] if self.actions else None

    def clear(self) -> None:
        self.actions.clear()

    def __len__(self) -> int:
        return len(self.actions)

    def __repr__(self) -> str:
        return f"ActionLog(subtask_id={self.subtask_id!r}, actions={len(self.actions)})"
