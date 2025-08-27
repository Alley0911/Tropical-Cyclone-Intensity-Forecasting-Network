import yaml
from pprint import pprint
from utils.datamodule import MyDataModule
import lightning as L
from lightning.pytorch import seed_everything
from lightning.pytorch.callbacks.early_stopping import EarlyStopping
from lightning.pytorch.callbacks.model_checkpoint import ModelCheckpoint
from lightning.pytorch.callbacks.lr_monitor import LearningRateMonitor
from lightning.pytorch.loggers import CSVLogger
from easydict import EasyDict
from LitNet import LitNet
import torch
torch.autograd.set_detect_anomaly(True)


def _get_logger(config):
    csv_logger = CSVLogger(
        save_dir=config.experiment.run_dir,
        version=config.experiment.minor_version,
        )
    return csv_logger

def _get_callbacks(config):
    early_stop_callback = EarlyStopping(
        monitor='val_loss',
        mode="min", patience=config.train.num_early_stop
        )
    checkpoint_callback = ModelCheckpoint(
        dirpath=config.experiment.ckpt_dir,
        filename=f"{config.experiment.minor_version}_best",
        monitor='val_loss',
        )
    lr_monitor = LearningRateMonitor(logging_interval='epoch')
    return early_stop_callback, checkpoint_callback, lr_monitor

def main(config, dm, ckpt=None, device='cpu'):
    seed_everything(42)
    csv_logger = _get_logger(config)

    model = LitNet(config)
    if ckpt is not None:
        model = LitNet.load_from_checkpoint(ckpt, config=config)
        
    if config.experiment.get('fine_tune', False):
        for name, param in model.net.named_parameters():
            if 'head' not in name:
                param.requires_grad = False

    early_stop_callback, checkpoint_callback, lr_monitor = _get_callbacks(config)

    trainer = L.Trainer(
        max_epochs=config.train.num_epoch,
        logger=[csv_logger],
        devices='auto',
        accelerator=device,
        enable_progress_bar=True,
        check_val_every_n_epoch=1,
        callbacks=[
            early_stop_callback,
            checkpoint_callback,
            lr_monitor,
            ],
        num_sanity_val_steps=0,
        log_every_n_steps=1,
        deterministic=True,
        )

    trainer.fit(model=model, datamodule=dm)
    trainer.test(model=model, datamodule=dm)


if __name__ == '__main__':
    config = EasyDict(yaml.load(open('config.yaml', 'r'), Loader=yaml.FullLoader))
    pprint(config)
    
    # get datamodule
    dm = MyDataModule(config)

    ckpt = None
    main(config, dm, ckpt, device='gpu')