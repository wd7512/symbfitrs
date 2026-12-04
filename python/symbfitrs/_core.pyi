from collections.abc import Callable

RawData = tuple[list[bytes], bytes, bytes | None, list[float] | None]
_History = tuple[list[float], list[float]]
RawSummary = tuple[list[str], list[float], float, str, str, int, float]
RawResult = tuple[RawSummary, tuple[int, int, _History | None]]

class Model:
    @property
    def params(self) -> list[str]: ...
    @property
    def variables(self) -> list[str]: ...
    @property
    def linear(self) -> list[int]: ...
    def fit(self, raw: RawData, options: tuple[float, bool]) -> RawResult: ...
    def evaluate(self, x: list[bytes], p: list[float], jacobian: bool) -> list[list[float]]: ...

RawJob = tuple[Model | None, str, list[str], RawData]

def compile(expr: str, variables: list[str], params: list[str] | None = None) -> Model: ...
def fit_many(
    jobs: list[RawJob],
    options: tuple[float, bool],
    threads: int,
    progress: Callable[[int], object] | None = None,
) -> list[tuple[RawResult | None, str]]: ...
