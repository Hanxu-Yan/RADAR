"""Executor subpackage."""
from .context import make_default_conn
from .state import ExecState, ExecBudget, IntermResult, StructuredFailure, TrajectoryStep, TableInfo, Need
def __getattr__(name: str):
    if name in {"execute_typed_op", "OpExecError"}:
        from .op_executor import OpExecError, execute_typed_op
        return {
            "execute_typed_op": execute_typed_op,
            "OpExecError": OpExecError,
        }[name]
    raise AttributeError(name)


__all__ = [
    "make_default_conn",
    "ExecState", "ExecBudget", "IntermResult",
    "StructuredFailure", "TrajectoryStep", "TableInfo", "Need",
    "execute_typed_op", "OpExecError",
]
