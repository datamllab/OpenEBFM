import pytest
import torch
from lightning.pytorch import LightningModule, Trainer
from torch.utils.data import DataLoader

from ebfm.disk_aware_checkpoint import DiskAwareFinalCheckpoint, HFCheckpointSelection


class CountingModel(LightningModule):
    """Each SGD update increments the weight by one."""

    def __init__(self, optimum):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.tensor(0.0))
        self.optimum = optimum
        self.validated_weights = []

    def train_dataloader(self):
        return DataLoader(torch.ones(16), batch_size=1)

    def val_dataloader(self):
        return DataLoader(torch.ones(1), batch_size=1)

    def training_step(self, batch, batch_idx):
        return -self.weight

    def validation_step(self, batch, batch_idx):
        weight = self.weight.detach()
        if not self.trainer.sanity_checking:
            self.validated_weights.append(int(weight.item()))
        self.log("valid_bpb", (weight - self.optimum).abs())
        self.log("valid_loss", 10 - weight)

    def configure_optimizers(self):
        return torch.optim.SGD(self.parameters(), lr=1)


def make_trainer(tmp_path, max_steps):
    selection = HFCheckpointSelection(tmp_path, min_free_gb=0)
    final = DiskAwareFinalCheckpoint(
        dirpath=tmp_path, model_size="tiny", context_length=1, save_top_k=1, min_free_gb=0,
    )
    trainer = Trainer(
        accelerator="cpu", devices=1, logger=False, enable_progress_bar=False,
        enable_model_summary=False, default_root_dir=tmp_path, max_steps=max_steps,
        accumulate_grad_batches=2, val_check_interval=4, num_sanity_val_steps=1,
        callbacks=[selection, final], enable_checkpointing=False,
    )
    return trainer, selection, final


@pytest.mark.parametrize(
    ("max_steps", "optimum", "validations", "winner"),
    [(3, 3, [2, 3], 3), (3, 2, [2, 3], 2), (4, 2, [2, 4], 2), (1, 1, [1], 1)],
)
def test_hf_selects_best_validated_weights(tmp_path, max_steps, optimum, validations, winner):
    trainer, selection, final = make_trainer(tmp_path, max_steps)
    model = CountingModel(optimum)
    trainer.fit(model)
    chosen = selection.select_for_export(trainer, model, final.final_model_path)
    assert model.validated_weights == validations
    assert chosen["global_step"] == winner
    assert chosen["valid_bpb"] == abs(winner - optimum)
    saved = torch.load(chosen["checkpoint"], weights_only=False)
    assert saved["state_dict"]["weight"].item() == winner
    assert torch.load(final.final_model_path, weights_only=False)["global_step"] == max_steps


@pytest.mark.parametrize("optimum", [2, 3])
def test_resume_preserves_earlier_bpb_minimum(tmp_path, optimum):
    trainer, selection, final = make_trainer(tmp_path, 3)
    model = CountingModel(optimum)
    trainer.fit(model)
    selection.select_for_export(trainer, model, final.final_model_path)

    resumed, selection, next_final = make_trainer(tmp_path, 5)
    model = CountingModel(optimum)
    resumed.fit(model, ckpt_path=final.final_model_path, weights_only=False)
    chosen = selection.select_for_export(resumed, model, next_final.final_model_path)
    assert chosen["global_step"] == optimum
    assert torch.load(chosen["checkpoint"], weights_only=False)["state_dict"]["weight"].item() == optimum


def test_select_for_export_without_final_checkpoint(tmp_path):
    trainer, selection, _ = make_trainer(tmp_path, max_steps=3)
    model = CountingModel(optimum=2)
    trainer.fit(model)
    chosen = selection.select_for_export(trainer, model, None)
    assert chosen is not None
    assert chosen["global_step"] == 2
    assert chosen["valid_bpb"] == 0.0
