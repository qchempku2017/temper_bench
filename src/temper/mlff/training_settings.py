"""Model settings shared by specification builders and training programs."""

from typing import Final

# MACE normally exports the best checkpoint. Saving every epoch and
# disabling weight averaging lets TEMPER evaluate the final epoch.
MACE_FINAL_EPOCH_SETTINGS: Final[dict[str, bool | int]] = {
    "ema": False,
    "swa": False,
    "save_all_checkpoints": True,
    "eval_interval": 1,
    "restart_latest": False,
}

# TEMPER supplies these arguments from the execution device and the
# packaged file locations when it writes the MatterSim command.
MATTERSIM_MANAGED_ARGUMENTS: Final[frozenset[str]] = frozenset({
    "device",
    "train_data_path",
    "valid_data_path",
    "load_model_path",
    "save_path",
    "save_checkpoint",
})
