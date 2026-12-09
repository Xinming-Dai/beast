"""Training loop and callback setup for BEAST models."""

import logging
import os
import random
import re
import sys
import uuid
from pathlib import Path

import lightning.pytorch as pl
import numpy as np
import torch
import yaml
from lightning.pytorch import loggers as pl_loggers
from lightning.pytorch.utilities import rank_zero_only

import beast
from beast.callbacks.factory import get_callbacks
from beast.logging import log_step
from beast.models.base import BaseLightningModel

_logger = logging.getLogger('BEAST.TRAIN')


class _ConfigLoader(yaml.SafeLoader):
    """Safe loader for saved ``config.yaml`` files that tolerates python-specific tags.

    ``yaml.dump`` writes values such as ``pathlib.Path`` as ``!!python/object`` tags, which
    ``SafeLoader`` refuses to construct; here they load as None, since only plain scalar settings
    are read back.
    """


_ConfigLoader.add_multi_constructor('tag:yaml.org,2002:python/', lambda loader, suffix, node: None)


def reset_seeds(seed: int = 0) -> None:
    """Reset all random seeds for reproducible training.

    Parameters
    ----------
    seed: seed value for all random number generators

    """
    os.environ["PYTHONHASHSEED"] = str(seed)
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


@rank_zero_only
def pretty_print_config(config: dict) -> None:
    """Log the config dict section by section."""
    log_step('config file:')
    for key, val in config.items():
        log_step('--------------------')
        log_step(f'{key} parameters')
        log_step('--------------------')
        if isinstance(val, dict):
            for k, v in val.items():
                log_step(f'{k}: {v}')
        else:
            log_step(f'{val}')
    log_step('')


def resolve_resume_ckpt(resume: str | Path | None, output_dir: str | Path) -> Path | None:
    """Resolve the checkpoint to resume training from.

    Parameters
    ----------
    resume: None for a fresh run, 'last' for the newest ``last.ckpt`` under
        ``<output_dir>/tb_logs/version_*/checkpoints``, or an explicit checkpoint path
    output_dir: run directory where checkpoints were saved

    Returns
    -------
    path to the checkpoint, or None for a fresh run

    Raises
    ------
    FileNotFoundError: if no matching checkpoint exists

    """
    if resume is None:
        return None
    if str(resume) != 'last':
        ckpt_path = Path(resume)
        if not ckpt_path.is_file():
            raise FileNotFoundError(f'resume checkpoint {ckpt_path} does not exist')
        return ckpt_path
    candidates = list((Path(output_dir) / 'tb_logs').glob('version_*/checkpoints/last.ckpt'))
    if not candidates:
        raise FileNotFoundError(f'no last.ckpt found under {Path(output_dir) / "tb_logs"}')
    # newest logger version wins
    return max(candidates, key=lambda path: int(path.parent.parent.name.split('_')[-1]))


def _tb_version_from_ckpt(ckpt_path: Path | None) -> int | None:
    """Return the TensorBoard ``version_N`` number a checkpoint was saved under, if any."""
    if ckpt_path is None or ckpt_path.parent.name != 'checkpoints':
        return None
    match = re.fullmatch(r'version_(\d+)', ckpt_path.parent.parent.name)
    return int(match.group(1)) if match else None


def build_loggers(
    config: dict,
    output_dir: str | Path,
    resume_ckpt: Path | None = None,
) -> list[pl_loggers.Logger]:
    """Build the Lightning loggers for a run.

    TensorBoard is always first: Lightning derives the default checkpoint directory from the
    first logger, so checkpoints stay in ``<output_dir>/tb_logs/version_N/checkpoints``. When
    resuming, the logger reuses the checkpoint's version directory and the wandb run id saved by
    the original run, so metrics and checkpoints continue in the same place.

    Parameters
    ----------
    config: full experiment configuration dict
    output_dir: run directory
    resume_ckpt: checkpoint being resumed from, or None for a fresh run

    Returns
    -------
    list of loggers

    """
    output_dir = Path(output_dir)
    loggers: list[pl_loggers.Logger] = [
        pl_loggers.TensorBoardLogger(
            str(output_dir / 'tb_logs'),
            name='',
            version=_tb_version_from_ckpt(resume_ckpt),
        ),
    ]
    if config['training']['use_wandb']:
        # the run id is persisted so every resumed (e.g. re-queued Slurm) job continues one run
        id_file = output_dir / 'wandb_run_id.txt'
        if resume_ckpt is not None and id_file.is_file():
            run_id = id_file.read_text().strip()
        else:
            run_id = uuid.uuid4().hex[:8]
            id_file.write_text(run_id)
        wandb_logger = pl_loggers.WandbLogger(
            project=config['training']['wandb_project'],
            name=config['training']['wandb_run_name'],
            save_dir=str(output_dir),
            id=run_id,
            resume='allow',
        )
        wandb_logger.log_hyperparams(config)
        loggers.append(wandb_logger)
    return loggers


def _warn_if_config_changed(config: dict, saved_config_file: Path) -> None:
    """Warn if the schedule settings differ from the config saved by the original run.

    The restored scheduler state keeps its own ``total_steps``, so changing the optimizer
    section or ``training.num_epochs`` between resumed jobs does not take effect as expected.
    """
    with open(saved_config_file) as file:
        saved = yaml.load(file, Loader=_ConfigLoader)
    changed = {
        'optimizer': (saved['optimizer'], config['optimizer']),
        'training.num_epochs': (saved['training']['num_epochs'], config['training']['num_epochs']),
    }
    for key, (old, new) in changed.items():
        if old != new:
            _logger.warning(
                f'{key} differs from the config saved in {saved_config_file} ({old} -> {new})'
                '; the restored scheduler state may ignore the new value'
            )


def train(
    config: dict,
    model: BaseLightningModel,
    datamodule: pl.LightningDataModule,
    output_dir: str | Path,
    resume: str | Path | None = None,
) -> BaseLightningModel:
    """Set up the trainer and callbacks, then train the model.

    Parameters
    ----------
    config: full experiment configuration dict
    model: initialized Lightning model to train
    datamodule: set-up datamodule providing the train and val data loaders; must expose a
        ``use_distributed_sampler`` attribute
    output_dir: directory where config, checkpoints, and logs are saved
    resume: checkpoint to resume from (model, optimizer, and scheduler state are restored), or
        'last' for the newest ``last.ckpt`` in ``output_dir``; None starts a fresh run

    Returns
    -------
    trained model

    Raises
    ------
    FileNotFoundError: if ``resume`` does not resolve to an existing checkpoint

    """
    output_dir = Path(output_dir)
    resume_ckpt = resolve_resume_ckpt(resume, output_dir)

    # Only print from rank 0
    if rank_zero_only.rank == 0:
        log_step("Entering train() function", level='debug')
        log_step(f'output directory: {output_dir}')
        log_step(f'model type: {type(model)}')

    # reset all seeds
    if rank_zero_only.rank == 0:
        log_step("Resetting seeds", level='debug')
    reset_seeds(seed=0)

    # record beast version
    if rank_zero_only.rank == 0:
        log_step("Recording beast version", level='debug')
    config['model']['beast_version'] = beast.version

    if rank_zero_only.rank == 0:
        log_step("Printing config", level='debug')
    pretty_print_config(config)

    # ----------------------------------------------------------------------------------
    # Save configuration in output directory
    # ----------------------------------------------------------------------------------
    # Done before training; files will exist even if script dies prematurely.

    # save config file
    if rank_zero_only.rank == 0:
        log_step(f'Saving config to {output_dir}', level='debug')
    output_dir.mkdir(parents=True, exist_ok=True)
    dest_config_file = Path(output_dir) / 'config.yaml'
    if resume_ckpt is not None and dest_config_file.is_file():
        # keep the original config of the run being resumed
        _warn_if_config_changed(config, dest_config_file)
    else:
        with open(dest_config_file, 'w') as file:
            yaml.dump(config, file)
    if rank_zero_only.rank == 0:
        log_step('Config saved', level='debug')
    # stashed after saving so it is not written to config.yaml; read by the models'
    # configure_callbacks (e.g. to locate where validation visuals are saved)
    model.config['training']['output_dir'] = str(output_dir)

    # ----------------------------------------------------------------------------------
    # Set up and run training
    # ----------------------------------------------------------------------------------

    # loggers
    if rank_zero_only.rank == 0:
        log_step('Creating loggers', level='debug')
    loggers = build_loggers(config, output_dir, resume_ckpt)
    if rank_zero_only.rank == 0:
        names = [type(logger).__name__ for logger in loggers]
        log_step(f'Loggers created: {names}', level='debug')

    # learning rate monitoring and model checkpointing; model-specific callbacks come from
    # model.configure_callbacks
    if rank_zero_only.rank == 0:
        log_step('Setting up callbacks', level='debug')
    callbacks = get_callbacks(
        lr_monitor=True,
        ckpt_every_n_epochs=config['training']['ckpt_every_n_epochs'],
        last_ckpt_every_n_epochs=config['training']['last_ckpt_every_n_epochs'],
    )
    if rank_zero_only.rank == 0:
        log_step(f'Callbacks created: {len(callbacks)} callbacks', level='debug')

    if rank_zero_only.rank == 0:
        log_step('Creating PyTorch Lightning Trainer', level='debug')
        log_step('  - accelerator: gpu', level='debug')
        log_step(f"  - devices: {config['training']['num_gpus']}", level='debug')
        log_step(f"  - num_nodes: {config['training']['num_nodes']}", level='debug')
        log_step(f"  - num_epochs: {config['training']['num_epochs']}", level='debug')
    trainer = pl.Trainer(
        accelerator='gpu',
        devices=config['training']['num_gpus'],
        num_nodes=config['training']['num_nodes'],
        precision=config['training']['precision'],
        check_val_every_n_epoch=config['training']['check_val_every_n_epoch'],
        log_every_n_steps=config['training']['log_every_n_steps'],
        callbacks=callbacks,
        logger=loggers,
        accumulate_grad_batches=config['optimizer']['accumulate_grad_batches'],
        sync_batchnorm=True,
        use_distributed_sampler=datamodule.use_distributed_sampler,  # type: ignore[attr-defined]
        max_epochs=config['training']['num_epochs'],
        min_epochs=config['training']['num_epochs'],
    )
    if rank_zero_only.rank == 0:
        log_step("Trainer created", level='debug')

    # train model!
    if rank_zero_only.rank == 0:
        log_step(
            "About to call trainer.fit() - this may hang here if there are issues"
            ' with data loading or GPU setup',
            level='debug',
        )
    if resume_ckpt is not None:
        log_step(f'Resuming training from {resume_ckpt}')
    trainer.fit(
        model=model,
        datamodule=datamodule,
        ckpt_path=str(resume_ckpt) if resume_ckpt is not None else None,
    )
    if rank_zero_only.rank == 0:
        log_step("trainer.fit() completed", level='debug')

    # when devices > 0, lightning creates a process per device.
    # kill processes other than the main process, otherwise they all go forward.
    if not trainer.is_global_zero:
        sys.exit(0)

    # return trained model
    return model
