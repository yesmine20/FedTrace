from federation.server import _anchor_failure_detail


class _Queue:
    def __init__(self, state):
        self.state = state
        self.requested_key = None

    def get(self, key):
        self.requested_key = key
        return self.state


class _Service:
    def __init__(self, state):
        self.queue = _Queue(state)


def test_anchor_failure_detail_reads_the_actual_model_queue_key():
    service = _Service({
        "status": "pending",
        "attempts": 1,
        "last_error": "Fabric indisponible",
    })

    detail = _anchor_failure_detail(service, 0)

    assert service.queue.requested_key == "model:r000"
    assert detail == "statut=pending, essais=1, erreur=Fabric indisponible"
