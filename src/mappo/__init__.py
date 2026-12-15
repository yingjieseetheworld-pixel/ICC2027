"""
Multi-Agent PPO (MAPPO) Package for Downlink MIMO-NOMA Power Allocation (Phase 04).
Implements CTDE (Centralized Training with Decentralized Execution).
"""

from .environment import MIMONOMAMultiAgentEnv
from .models import ActorNetwork, CentralizedCriticNetwork
from .mappo_agent import MAPPOAgent, MAPPOConfig

__all__ = [
    "MIMONOMAMultiAgentEnv",
    "ActorNetwork",
    "CentralizedCriticNetwork",
    "MAPPOAgent",
    "MAPPOConfig",
]

