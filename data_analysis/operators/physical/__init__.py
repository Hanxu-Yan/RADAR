"""Physical operator impls — one subdirectory per logical op.

Entry points are `execute_<op>(op, state) -> IntermResult` (module-level
function). Callers dispatch by `isinstance(op, <Logical>)` to the matching
execute_ function.

| logical op | physical module              | execute fn           |
|------------|------------------------------|----------------------|
| Scan       | physical.scan.execute        | execute_scan         |
| UnionScan  | physical.scan.execute        | execute_union_scan   |
| Discover   | physical.discover.bm25_rrf   | execute_discover     |
| Probe      | physical.probe.execute       | execute_probe        |
| Query      | physical.query.sql           | execute_query        |
| Python     | physical.python_op.native    | execute_python       |
| Bash       | physical.bash.execute        | execute_bash         |
| Answer     | physical.answer.execute       | execute_answer       |

Each impl raises a subclassed `*Error`; op_executor wraps them uniformly as
OpExecError.
"""
from .answer import execute_answer
from .bash import BashExecError, execute_bash
from .discover import execute_discover
from .probe import execute_probe, ProbeError
from .python_op import execute_python
from .python_op.native import PythonExecError
from .query import execute_query
from .query.sql import QuerySQLError
from .scan import execute_scan, execute_union_scan

__all__ = [
    "execute_scan", "execute_union_scan",
    "execute_discover",
    "execute_probe",    "ProbeError",
    "execute_query",    "QuerySQLError",
    "execute_python",   "PythonExecError",
    "execute_bash",     "BashExecError",
    "execute_answer",
]
