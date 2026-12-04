from collections.abc import Callable

RawData = tuple[list[bytes], bytes, bytes | None, list[float] | None]
RawJob = tuple[str, list[str], list[bytes], bytes, bytes | None, list[float] | None]
History = tuple[int, int, list[float], list[float]]
Summary = tuple[list[str], list[float], float, str, str, int, float]
RawResult = tuple[Summary, History]

class Model:
    @property
    def params(self) -> list[str]: ...
    @property
    def variables(self) -> list[str]: ...
    @property
    def linear(self) -> list[int]: ...
    def fit(self, raw: RawData, budget_ms: float) -> RawResult: ...

def compile(expr: str, variables: list[str], params: list[str] | None = None) -> Model: ...
def fit_many(
    jobs: list[RawJob],
    budget_ms: float,
    threads: int,
    progress: Callable[[int], object] | None = None,
) -> list[tuple[RawResult | None, str]]: ...
