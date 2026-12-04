from collections.abc import Callable

RawData = tuple[list[bytes], bytes, bytes | None, list[float] | None]
Summary = tuple[list[str], list[float], float, str, str, int, float]
RawResult = tuple[Summary, tuple[int, int, _History]]

class _History:
    @property
    def ms(self) -> list[float]: ...
    @property
    def loss(self) -> list[float]: ...

class Model:
    @property
    def params(self) -> list[str]: ...
    @property
    def variables(self) -> list[str]: ...
    @property
    def linear(self) -> list[int]: ...
    def fit(self, raw: RawData, budget_ms: float) -> RawResult: ...
    def evaluate(self, x: list[bytes], p: list[float], jacobian: bool) -> list[list[float]]: ...

RawJob = tuple[Model | None, str, list[str], RawData]

def compile(expr: str, variables: list[str], params: list[str] | None = None) -> Model: ...
def fit_many(
    jobs: list[RawJob],
    budget_ms: float,
    threads: int,
    progress: Callable[[int], object] | None = None,
) -> list[tuple[RawResult | None, str]]: ...
