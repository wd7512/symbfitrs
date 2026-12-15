from collections.abc import Callable

RawData = tuple[list[bytes], bytes, bytes | None, list[float] | list[list[float]] | None]
RawBounds = tuple[list[float], list[float]]
Extra = tuple[
    tuple[list[float], list[float]] | None,
    list[list[float]] | None,
    tuple[list[float], list[list[float]]] | None,
]
Stats = tuple[int, float, int, int, Extra | None]
RawResult = tuple[list[str], list[float], float, str, str, Stats]

RANK_RTOL: float  # rank cut-off: singular values below RANK_RTOL·σ_max·max(m, n) are zero

class Model:
    @property
    def params(self) -> list[str]: ...
    @property
    def variables(self) -> list[str]: ...
    @property
    def linear(self) -> list[int]: ...
    def fit(
        self,
        raw: RawData,
        budget_ms: float,
        history: bool,
        lower: list[float] | None = None,
        upper: list[float] | None = None,
        trace: bool = False,
        max_steps: int | None = None,
    ) -> RawResult: ...
    def evaluate(self, x: list[bytes], p: list[float], jacobian: bool) -> list[list[float]]: ...

RawJob = tuple[Model | None, str, list[str], RawData, RawBounds | None]

def compile(expr: str, variables: list[str], params: list[str] | None = None) -> Model: ...
def fit_many(
    jobs: list[RawJob],
    options: tuple[float, bool, bool, int | None],
    threads: int,
    progress: Callable[[int], object] | None = None,
) -> list[tuple[RawResult | None, str]]: ...
