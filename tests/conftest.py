import pytest

from provenance_bench.models import ProvenanceEvent, ProvenanceGraph


@pytest.fixture
def make_graph():
    def build(rows, **modes):
        events = tuple(ProvenanceEvent(i, *row) for i, row in enumerate(rows))
        return ProvenanceGraph(events, modes)
    return build
