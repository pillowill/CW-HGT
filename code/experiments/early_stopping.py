"""Validation-loss stopping rule, independent of model and test data."""
from dataclasses import dataclass
import math


@dataclass
class EarlyStopping:
    patience: int = 20
    best_loss: float = math.inf
    best_epoch: int = 0
    bad_epochs: int = 0
    stopped_epoch: int = 0

    def __post_init__(self):
        if self.patience < 1:
            raise ValueError("patience must be positive")

    def update(self, epoch, validation_loss):
        """Return True only when the selected checkpoint improves before stopping."""
        if self.stopped_epoch:
            return False
        improved = math.isfinite(validation_loss) and validation_loss < self.best_loss
        if improved:
            self.best_loss = float(validation_loss)
            self.best_epoch = int(epoch)
            self.bad_epochs = 0
        else:
            self.bad_epochs += 1
            if self.bad_epochs >= self.patience:
                self.stopped_epoch = int(epoch)
        return improved
