from model import create_model, create_normalizer
import torch
import torch.nn as nn
import lightning as L
from cosine_annealing_warmup import CosineAnnealingWarmupRestarts


class LitNet(L.LightningModule):
    def __init__(self, config=None):
        super().__init__()
        self.config = config
        self.net = create_model(config.train)
        self.X_1d_normalizer, self.X_surface_normalizer, self.X_isobar_normalizer, self.Y_normalizer = create_normalizer()
        self.test_outputs = []
        self.save_hyperparameters(self.config.train)
        self.loss = self._get_loss()
        
    def _get_loss(self):
        if self.config.train.regression_loss_type == 'mse': 
            return nn.functional.mse_loss
        else:
            raise NotImplementedError
    
    def _norm_X(self, encoder_X, decoder_X):
        encoder_X_surface, encoder_X_isobar, encoder_X_1d = encoder_X
        decoder_X_surface, decoder_X_isobar = decoder_X
        encoder_X_surface_norm = self.X_surface_normalizer.normalize(encoder_X_surface)
        encoder_X_isobar_norm = self.X_isobar_normalizer.normalize(encoder_X_isobar)
        encoder_X_1d_norm = self.X_1d_normalizer.normalize(encoder_X_1d)
        decoder_X_surface_norm = self.X_surface_normalizer.normalize(decoder_X_surface)
        decoder_X_isobar_norm = self.X_isobar_normalizer.normalize(decoder_X_isobar)   
        return encoder_X_surface_norm, encoder_X_isobar_norm, encoder_X_1d_norm, decoder_X_surface_norm, decoder_X_isobar_norm
    
    def process_Vmax(self, Vmax, init_vmax, Y_mask, inverse=False):
        if inverse:
            Vmax = Vmax + init_vmax.reshape(-1, 1)
        else:
            Vmax = Vmax - init_vmax.reshape(-1, 1)
        Vmax = Vmax * Y_mask
        return Vmax    
        
    def forward(self, batch, batch_idx, mode='train',):
        encoder_X, decoder_X, Vmax, ty_id, init_datetime, Y_mask = batch
        Y = self.process_Vmax(Vmax, encoder_X[-1][:, -1, 0], Y_mask, inverse=False)
        X_norm = self._norm_X(encoder_X, decoder_X)
        Y_norm = self.Y_normalizer.normalize(Y) * Y_mask 
        Y_hat_norm = self.net(*X_norm) * Y_mask 
        assert Y_hat_norm.shape == Y_norm.shape, f"Y_hat_norm({Y_hat_norm.shape}) not equal to Y_norm({Y_norm.shape})"
        loss = self.loss(Y_hat_norm, Y_norm) * Y_norm.numel() / Y_mask.sum() 
        self.log(f'{mode}_loss', loss, on_step=False, on_epoch=True)
        return loss
                
    def training_step(self, batch, batch_idx):
        loss = self.forward(batch, batch_idx, mode='train')
        return loss
            
    def validation_step(self, batch, batch_idx):
        loss = self.forward(batch, batch_idx,mode='val')
        return loss
    
    def test_step(self, batch, batch_idx):
        loss = self.forward(batch, batch_idx, mode='test')
        return loss
    
    def _get_optimizer(self):
        optimizer = torch.optim.Adam(
            self.parameters(),
            lr=self.config.train.min_lr,
            weight_decay=self.config.train.weight_decay
            )
        return optimizer

    def _get_scheduler(self, optimizer):
        if self.config.train.scheduler_type == 'cosine_annealing_warmup':
            scheduler = CosineAnnealingWarmupRestarts(
                optimizer,
                first_cycle_steps=self.config.train.cycle_epoch,
                cycle_mult=1.0,
                max_lr=self.config.train.max_lr,
                min_lr=self.config.train.min_lr,
                warmup_steps=self.config.train.warmup_epoch,
                gamma=self.config.train.gamma
                )
        else:
            raise NotImplementedError
        return scheduler

    def configure_optimizers(self):
        optimizer = self._get_optimizer()
        scheduler = self._get_scheduler(optimizer)
        return {
            "optimizer": optimizer,
            "lr_scheduler": scheduler,
        }   
    