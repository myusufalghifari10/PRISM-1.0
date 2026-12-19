import numpy as np
import torch
from torch.utils.data import Dataset
import pytorch_lightning as pl

def add_data_specific_args(parent_parser):
    parser = parent_parser.add_argument_group("reward")
    parser.add_argument('--R_death', type=float, default=0.)
    parser.add_argument('--R_disch', type=float, default=100.)
    parser.add_argument('--R_immed', type=float, default=0)
    return parent_parser

def remap_rewards(R, args):
    R = np.select([R == 0, R == -1, R == 1], [args.R_immed, args.R_death, args.R_disch,], R)
    return torch.tensor(R)

class EpisodicBuffer(Dataset):
    def __init__(self, state_dim, num_actions, horizon, buffer_size=0):
        self.max_size = int(buffer_size)
        self.horizon = horizon
        self.state = torch.zeros((self.max_size, horizon, state_dim))
        self.action = torch.zeros((self.max_size, horizon, 1), dtype=torch.long)
        self.reward = torch.zeros((self.max_size, horizon, 1))
        self.not_done = torch.zeros((self.max_size, horizon, 1))
        self.pibs = torch.zeros((self.max_size, horizon, num_actions))
        self.estm_pibs = torch.zeros((self.max_size, horizon, num_actions))
    
    def __len__(self):
        return len(self.state)
    
    def __getitem__(self, idx):
        return (
            self.state[idx],
            self.action[idx],
            self.reward[idx],
            self.not_done[idx],
            self.pibs[idx],
            self.estm_pibs[idx],
        )
    
    def load(self, filename):
        data = torch.load(filename)
        # NO +1 offset for actions/rewards: SplitSepsisCohort_shifted already pre-shifted them.
        # notdones keeps the +1 offset so not_done[t] == 0 when next_state (obs[t+1]) is terminal.
        self.state = data['statevecs'][:, :-1, :]
        self.action = data['actions'][:, :-1].unsqueeze(-1)
        self.reward = data['rewards'][:, :-1].unsqueeze(-1)
        self.not_done = data['notdones'][:, 1:].unsqueeze(-1)
        self.pibs = data['pibs'][:, :-1, :]
        self.estm_pibs = data['estm_pibs'][:, :-1, :]
        print(f"Shifted Episodic Buffer loaded with {len(self)} episodes.")


class SASRBuffer(object):
    def __init__(self, state_dim, num_actions, buffer_size=0):
        self.max_size = int(buffer_size)
        self.state = torch.zeros((self.max_size, state_dim))
        self.action = torch.zeros((self.max_size, 1), dtype=torch.long)
        self.next_state = torch.zeros((self.max_size, state_dim))
        self.reward = torch.zeros((self.max_size, 1))
        self.not_done = torch.zeros((self.max_size, 1))
        self.pibs = torch.zeros((self.max_size, num_actions))

    def __len__(self):
        return len(self.state)
    
    def __getitem__(self, idx):
        return (
            self.state[idx],
            self.action[idx],
            self.next_state[idx],
            self.reward[idx],
            self.not_done[idx],
            self.pibs[idx],
        )

    def load(self, filename):
        data = torch.load(filename)
        state, action, reward, not_done, pibs, next_state = [], [], [], [], [], []
        for i in range(len(data['statevecs'])):
            lng = data['lengths'][i]
            state.append(data['statevecs'][i, :lng-1, :])
            # NO +1 offset for actions/rewards: SplitSepsisCohort_shifted already pre-shifted them.
            # notdones keeps [1:lng] so not_done[t] == 0 when next_state (obs[t+1]) is terminal.
            action.append(data['actions'][i, :lng-1])
            reward.append(data['rewards'][i, :lng-1])
            not_done.append(data['notdones'][i, 1:lng])
            pibs.append(data['pibs'][i, :lng-1, :])
            next_state.append(data['statevecs'][i, 1:lng, :])
        self.state = torch.cat(state)
        self.action = torch.cat(action).unsqueeze(1)
        self.reward = torch.cat(reward).unsqueeze(1)
        self.not_done = torch.cat(not_done).unsqueeze(1)
        self.pibs = torch.cat(pibs)
        self.next_state = torch.cat(next_state)
        print(f"Replay Buffer loaded with {len(self)} transitions.")
