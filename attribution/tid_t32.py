"""TID on the 32-node Karras quadrature, with its own K-FAC factors."""

from attribution.tid import Attributor as _Base


class Attributor(_Base):

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.loss_time_samples = 32
