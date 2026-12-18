"""Agent main loop + prompts + rules.

Entry point: `run_agent(state, cfg, engine)` from .agent.
"""
from .agent import AgentConfig, run_agent

__all__ = ["AgentConfig", "run_agent"]
