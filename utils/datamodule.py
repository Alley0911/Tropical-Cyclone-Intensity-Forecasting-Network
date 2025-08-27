import os
from lightning import LightningDataModule
from torch.utils.data import DataLoader, Dataset
import numpy as np
import torch


class MyDataset(Dataset):
    def __init__(self, data_dir, encoder_max_len=5, decoder_max_len=20, 
                 batch_size=1, selected_latlon_dim=72, center='ERA5'):
        self.batch_size = batch_size
        self.encoder_max_len = encoder_max_len
        self.decoder_max_len = decoder_max_len
        self.data_dir = data_dir
        self.samples = os.listdir(data_dir)
        self.selected_latlon_dim = selected_latlon_dim
        print(f"Total samples in {data_dir}: {len(self.samples)}")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        sample = self.samples[idx]
        Vmax = np.load(f"{self.data_dir}/{sample}/Vmax.npy") # (T)
        encoder_X_1d = np.load(f"{self.data_dir}/{sample}/encoder_X_1d.npy") # (T, variable)
        encoder_X_surface = np.load(f"{self.data_dir}/{sample}/encoder_X_surface.npy") # (variable, T, height, width)
        encoder_X_isobar = np.load(f"{self.data_dir}/{sample}/encoder_X_isobar.npy") # (variable, T, L, height, width)
        decoder_X_surface = np.load(f"{self.data_dir}/{sample}/decoder_X_surface.npy") # (variable, T, height, width)
        decoder_X_isobar = np.load(f"{self.data_dir}/{sample}/decoder_X_isobar.npy") # (variable, T, L, height, width)
        mask = np.ones_like(Vmax)
        
        if Vmax.shape[0] < self.decoder_max_len and self.batch_size > 1:
            mask = np.pad(mask, (0, self.decoder_max_len-Vmax.shape[0]), 'constant', constant_values=0)
            Vmax = np.pad(Vmax, (0, self.decoder_max_len-Vmax.shape[0]), 'constant', constant_values=0)
            decoder_X_surface = np.pad(decoder_X_surface, ((0, 0), (0, self.decoder_max_len-decoder_X_surface.shape[1]), (0, 0), (0, 0)), 'constant', constant_values=0)
            decoder_X_isobar = np.pad(decoder_X_isobar, ((0, 0), (0, self.decoder_max_len-decoder_X_isobar.shape[1]), (0, 0), (0, 0), (0, 0)), 'constant', constant_values=0)

        if encoder_X_1d.shape[0] < self.encoder_max_len and self.batch_size > 1:
            encoder_X_1d = np.pad(encoder_X_1d, ((self.encoder_max_len-encoder_X_1d.shape[0], 0), (0, 0)), 'constant', constant_values=0)
            encoder_X_surface = np.pad(encoder_X_surface, ((0, 0), (self.encoder_max_len-encoder_X_surface.shape[1], 0), (0, 0), (0, 0)), 'constant', constant_values=0)
            encoder_X_isobar = np.pad(encoder_X_isobar, ((0, 0), (self.encoder_max_len-encoder_X_isobar.shape[1], 0), (0, 0), (0, 0), (0, 0)), 'constant', constant_values=0)

        # crop
        current_h = encoder_X_surface.shape[-2]
        if current_h > self.selected_latlon_dim:
            start_h = (current_h - self.selected_latlon_dim) // 2
            end_h = start_h + self.selected_latlon_dim
        if self.selected_latlon_dim != decoder_X_isobar.shape[-1]:
            encoder_X_surface = encoder_X_surface[:, :, start_h:end_h, start_h:end_h]
            encoder_X_isobar = encoder_X_isobar[:, :, :, start_h:end_h, start_h:end_h]
            decoder_X_surface = decoder_X_surface[:, :, start_h:end_h, start_h:end_h]
            decoder_X_isobar = decoder_X_isobar[:, :, :, start_h:end_h, start_h:end_h]

        ty_id, init_datetime = int(sample.split('_')[0]), int(sample.split('_')[1])

        encoder_X = [torch.from_numpy(x) for x in [encoder_X_surface, encoder_X_isobar, encoder_X_1d]]
        decoder_X = [torch.from_numpy(x) for x in [decoder_X_surface, decoder_X_isobar]]
        return encoder_X, decoder_X, torch.from_numpy(Vmax), \
            torch.from_numpy(np.array([ty_id])).to(torch.int32), torch.from_numpy(np.array([init_datetime])).to(torch.int32), \
            torch.from_numpy(mask).to(torch.int32)

class MyDataModule(LightningDataModule):
    def __init__(self, config):
        super().__init__()
        self.config = config

    def setup(self, stage=None):
        if stage == 'fit':
            self.train_dataset = MyDataset(
                self.config.experiment.train_dir,
                self.config.train.encoder_max_len, self.config.train.decoder_max_len, 
                self.config.train.batch_size,
                self.config.train.selected_latlon_dim,
                self.config.experiment.center)
            self.val_dataset = MyDataset(
                self.config.experiment.val_dir,
                self.config.train.encoder_max_len, self.config.train.decoder_max_len, 
                self.config.train.batch_size,
                self.config.train.selected_latlon_dim,
                self.config.experiment.center)
        elif stage == 'test':
            self.test_dataset = MyDataset(
                self.config.experiment.test_dir,
                self.config.train.encoder_max_len,
                self.config.train.decoder_max_len, 
                self.config.train.batch_size,
                self.config.train.selected_latlon_dim,
                self.config.experiment.center)
        else:
            raise ValueError(f"Unknown stage: {stage}")

    def train_dataloader(self):
        train_dataloader = DataLoader(
            dataset=self.train_dataset,
            batch_size=self.config.train['batch_size'],
            num_workers=self.config.train['num_workers'],
            # pin_memory=True,
        )
        return train_dataloader

    def val_dataloader(self):
        return DataLoader(
            dataset=self.val_dataset,
            batch_size=self.config.train['batch_size'],
            num_workers=self.config.train['num_workers'],
            # pin_memory=True,
        )

    def test_dataloader(self):
        return DataLoader(
            dataset=self.test_dataset,
            batch_size=self.config.train['batch_size'],
            num_workers=self.config.train['num_workers'],
            # pin_memory=True,
        )
