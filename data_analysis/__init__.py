"""RADAR is an auditable runtime for agentic data analysis."""

__all__ = ["RADAR", "AnalysisResult"]


def __getattr__(name: str):
    if name in __all__:
        from .api import AnalysisResult, RADAR
        return {"RADAR": RADAR, "AnalysisResult": AnalysisResult}[name]
    raise AttributeError(name)
