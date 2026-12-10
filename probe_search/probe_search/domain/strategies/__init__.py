from probe_search.domain.params import SearchParams
from probe_search.domain.strategies.frontier import Chase, Frontier
from probe_search.domain.strategies.greedy import Greedy
from probe_search.domain.strategies.horizon import Horizon
from probe_search.domain.strategies.meander import Meander

STRATEGIES = {s.name: s for s in (Greedy, Horizon, Meander, Frontier, Chase)}


def make_strategy(params: SearchParams):
    name = params.planner.strategy
    if name not in STRATEGIES:
        raise ValueError(f'nieznana strategia {name!r}; dostępne: {sorted(STRATEGIES)}')
    return STRATEGIES[name](params)
