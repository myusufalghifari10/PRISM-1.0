import torch
import torch.nn as nn
import torch.nn.functional as F
import pytorch_lightning as pl

class AIS_LSTM(pl.LightningModule):
    def __init__(self, state_dim, context_dim, action_dim, latent_dim, hidden_dim=128, lr=1e-3, shifted=False):
        super().__init__()
        self.save_hyperparameters()
        self.validation_step_outputs = []
        
        self.gen = nn.Sequential(
            nn.Linear(state_dim + context_dim + action_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.LSTM(hidden_dim, latent_dim, batch_first=True),
            ExtractRNNOutput(),
        )
        self.pred = nn.Sequential(
            nn.Linear(latent_dim + action_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, state_dim),
        )
        self.gen.apply(weight_init)
        self.pred.apply(weight_init)
    
    def forward(self, x):
        h = self.gen(x)
        return h
    
    def _get_prediction_mse_loss(self, batch):
        curr_obs, curr_dem, prev_act, curr_act, next_obs, mask = self.process_batch(batch)
        curr_input = torch.cat([curr_obs, curr_dem, prev_act], dim=-1)
        curr_hidden = self.gen(curr_input)
        curr_ha = torch.cat([curr_hidden, curr_act], dim=-1)
        pred_obs = self.pred(curr_ha)
        mse = torch.mean(torch.square(next_obs - pred_obs)[~mask])
        return mse
    
    def _get_prediction_nll_loss(self, batch):
        curr_obs, curr_dem, prev_act, curr_act, next_obs, mask = self.process_batch(batch)
        
        # Forward pass
        curr_input = torch.cat([curr_obs, curr_dem, prev_act], dim=-1)
        curr_hidden = self.gen(curr_input)
        curr_ha = torch.cat([curr_hidden, curr_act], dim=-1)
        pred_obs = self.pred(curr_ha)
        
        # Gaussian negative log likelihood loss
        pred_dist = torch.distributions.MultivariateNormal(pred_obs, torch.eye(pred_obs.shape[-1], device=self.device))
        logprobs = pred_dist.log_prob(next_obs)
        logprobs[mask] = 0.0   # log probability of masked out timestep is log(1) = 0
        loss = -logprobs.sum(axis=1).mean()
        
        return loss
    
    def training_step(self, batch, batch_idx):
        loss = self._get_prediction_nll_loss(batch)
        self.log('train_loss', loss, prog_bar=True, logger=True)
        return {'loss': loss}
    
    def validation_step(self, batch, batch_idx):
        loss = self._get_prediction_nll_loss(batch)
        mse = self._get_prediction_mse_loss(batch)
        self.log('val_loss', loss, prog_bar=True, logger=True)
        self.log('val_mse', mse, prog_bar=True, logger=True)
        self.validation_step_outputs.append({'val_loss': loss, 'val_mse': mse})
        return {'val_loss': loss, 'val_mse': mse}
    
    def on_validation_epoch_end(self):
        avg_loss = torch.stack([x['val_loss'] for x in self.validation_step_outputs]).mean()
        avg_mse = torch.stack([x['val_mse'] for x in self.validation_step_outputs]).mean()
        self.log('avg_val_loss', avg_loss)
        self.log('avg_val_mse', avg_mse)
        self.validation_step_outputs.clear()
    
    def configure_optimizers(self):
        return torch.optim.Adam(self.parameters(), lr=self.hparams.lr)
    
    def process_batch(self, batch):
        dem, obs, act, lng = batch
        
        # Shift observations to make current-next observation pairs
        curr_obs, next_obs = obs[:, :-1, :], obs[:, 1:, :]
        curr_dem = dem[:, :-1, :]
        
        # Compute mask for extra appended rows of observations (all zeros along dim 2)
        mask = (next_obs == 0).all(dim=2)

        # In shifted data, SplitSepsisCohort_shifted already pairs obs_t with raw_act[t+1].
        # Use act[:, :-1, :] as the action transitioning obs_t -> obs_{t+1}, and zero-pad
        # the prior action at t=0 so no future action leaks into prev_act.
        if getattr(self.hparams, "shifted", False):
            prev_act = torch.cat([torch.zeros_like(act[:, :1, :]), act[:, :-2, :]], dim=1)
            curr_act = act[:, :-1, :]
        else:
            prev_act = act[:, :-1, :]
            curr_act = act[:, 1:, :]
        
        return curr_obs, curr_dem, prev_act, curr_act, next_obs, mask


class ExtractRNNOutput(nn.Module):
    def forward(self, x):
        out, _ = x
        return out

import torch.nn.init as init
def weight_init(m):
    if isinstance(m, nn.Conv1d):
        init.normal_(m.weight.data)
        if m.bias is not None:
            init.normal_(m.bias.data)
    elif isinstance(m, nn.Conv2d):
        init.xavier_normal_(m.weight.data)
        if m.bias is not None:
            init.normal_(m.bias.data)
    elif isinstance(m, nn.Conv3d):
        init.xavier_normal_(m.weight.data)
        if m.bias is not None:
            init.normal_(m.bias.data)
    elif isinstance(m, nn.ConvTranspose1d):
        init.normal_(m.weight.data)
        if m.bias is not None:
            init.normal_(m.bias.data)
    elif isinstance(m, nn.ConvTranspose2d):
        init.xavier_normal_(m.weight.data)
        if m.bias is not None:
            init.normal_(m.bias.data)
    elif isinstance(m, nn.ConvTranspose3d):
        init.xavier_normal_(m.weight.data)
        if m.bias is not None:
            init.normal_(m.bias.data)
    elif isinstance(m, nn.BatchNorm1d):
        init.normal_(m.weight.data, mean=1, std=0.02)
        init.constant_(m.bias.data, 0)
    elif isinstance(m, nn.BatchNorm2d):
        init.normal_(m.weight.data, mean=1, std=0.02)
        init.constant_(m.bias.data, 0)
    elif isinstance(m, nn.BatchNorm3d):
        init.normal_(m.weight.data, mean=1, std=0.02)
        init.constant_(m.bias.data, 0)
    elif isinstance(m, nn.Linear):
        init.xavier_normal_(m.weight.data)
        init.normal_(m.bias.data)
    elif isinstance(m, nn.LSTM):
        for param in m.parameters():
            if len(param.shape) >= 2:
                init.orthogonal_(param.data)
            else:
                init.normal_(param.data)
    elif isinstance(m, nn.LSTMCell):
        for param in m.parameters():
            if len(param.shape) >= 2:
                init.orthogonal_(param.data)
            else:
                init.normal_(param.data)
    elif isinstance(m, nn.GRU):
        for param in m.parameters():
            if len(param.shape) >= 2:
                init.orthogonal_(param.data)
            else:
                init.normal_(param.data)
    elif isinstance(m, nn.GRUCell):
        for param in m.parameters():
            if len(param.shape) >= 2:
                init.orthogonal_(param.data)
            else:
                init.normal_(param.data)
