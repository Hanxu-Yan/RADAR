"""KramaBench's System contract backed by the public RADAR API."""
from benchmark.benchmark_api import System

from benchmarks.common import BenchmarkAdapter


class RADAR(BenchmarkAdapter, System):
    benchmark = "kramabench"

    def __init__(self, verbose=False, output_dir=None, **kwargs):
        System.__init__(self, system_name=type(self).__name__, verbose=verbose)
        BenchmarkAdapter.__init__(self, verbose=verbose, output_dir=output_dir, **kwargs)
