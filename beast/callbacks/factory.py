"""Factory for the Lightning callbacks used during training."""

from lightning.pytorch import Callback
from lightning.pytorch import callbacks as pl_callbacks


def get_callbacks(
    checkpointing: bool = True,
    lr_monitor: bool = True,
    ckpt_every_n_epochs: int | None = None,
    last_ckpt_every_n_epochs: int | None = None,
) -> list[Callback]:
    """Build list of Lightning callbacks shared by all models.

    Model-specific callbacks (e.g. validation visualization) are provided by each model's
    ``configure_callbacks`` method; Lightning merges them with this list.

    Parameters
    ----------
    checkpointing: whether to save the best checkpoint by validation loss
    lr_monitor: whether to log learning rate each epoch
    ckpt_every_n_epochs: if set, also save a checkpoint every n epochs
    last_ckpt_every_n_epochs: if set, keep one rolling checkpoint (model, optimizer, and
        scheduler state), refreshed every n epochs and linked as ``last.ckpt``, so interrupted
        runs can be resumed

    Returns
    -------
    list of configured Lightning callbacks

    """
    callbacks = []

    if lr_monitor:
        lr_monitor_cb = pl_callbacks.LearningRateMonitor(logging_interval='epoch')
        callbacks.append(lr_monitor_cb)

    # always save out best model
    if checkpointing:
        ckpt_best_callback = pl_callbacks.ModelCheckpoint(
            monitor='val_loss',
            mode='min',
            filename='{epoch}-{step}-best',
        )
        callbacks.append(ckpt_best_callback)

    if ckpt_every_n_epochs:
        # if ckpt_every_n_epochs is not None, save separate checkpoint files
        ckpt_callback = pl_callbacks.ModelCheckpoint(
            monitor=None,
            every_n_epochs=ckpt_every_n_epochs,
            save_top_k=-1,
        )
        callbacks.append(ckpt_callback)

    if last_ckpt_every_n_epochs:
        # a rolling checkpoint: save_top_k=1 keeps only the newest file and save_last='link'
        # points last.ckpt at it. (save_top_k=0 would never write last.ckpt mid-training:
        # Lightning only saves it after a top-k save.) The distinct filename avoids colliding
        # with the periodic checkpoints above.
        last_callback = pl_callbacks.ModelCheckpoint(
            monitor=None,
            filename='{epoch}-{step}-rolling',
            every_n_epochs=last_ckpt_every_n_epochs,
            save_top_k=1,
            save_last='link',
        )
        callbacks.append(last_callback)

    return callbacks
