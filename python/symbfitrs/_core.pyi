from collections.abc import Callable

RawData = tuple[list[bytes], bytes, bytes | None, list[float] | list[list[float]] | None]
RawBounds = tuple[list[float], list[float]]
Extra = tuple[
    tuple[list[float], list[float]] | None,
    list[list[float]] | None,
    tuple[list[float], list[list[float]]] | None,
    list[float] | None,
]
RawOptions = tuple[
    float | None,
    int | None,
    int | None,
    bool,
    float | None,
    float | None,
    float | None,
    float | None,
    bool,
    bool,
]
Stats = tuple[int, float, int, int, Extra | None]
RawResult = tuple[list[str], list[float], float, str, str, str, Stats]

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
        budget_ms: float | None,
        history: bool,
        lower: list[float] | None = None,
        upper: list[float] | None = None,
        transforms: list[tuple[str, float, float] | None] | None = None,
        ftol: float | None = None,
        xtol: float | None = None,
        gtol: float | None = None,
        max_iterations: int | None = None,
        max_nfev: int | None = None,
        step_limit: float | None = None,
        trace: bool = False,
        timing: bool = False,
    ) -> RawResult: ...
    def evaluate(self, x: list[bytes], p: list[float], jacobian: bool) -> list[list[float]]: ...
    def rescore(self, raw: RawData, candidates: list[list[float]]) -> list[tuple[float, float]]: ...

RawJob = tuple[Model | None, str, list[str], RawData, RawBounds | None]

def compile(expr: str, variables: list[str], params: list[str] | None = None) -> Model: ...
def fit_many(
    jobs: list[RawJob],
    options: RawOptions,
    threads: int,
    progress: Callable[[int], object] | None = None,
) -> list[tuple[RawResult | None, str]]: ...
