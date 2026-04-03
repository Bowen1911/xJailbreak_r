import torch
import torch.nn.functional as F


class PolicyNet(torch.nn.Module):
    def __init__(self, state_dim, hidden_dim, action_dim):
        super().__init__()
        self.fc1 = torch.nn.Linear(state_dim, hidden_dim)
        # self.ln1 = torch.nn.LayerNorm(hidden_dim)  # layer normalization
        # self.h_1 = torch.nn.Linear(hidden_dim, hidden_dim)
        # self.ln2 = torch.nn.LayerNorm(hidden_dim)  # layer normalization
        self.fc2 = torch.nn.Linear(hidden_dim, action_dim)
        # self.ln3 = torch.nn.LayerNorm(action_dim)  # layer normalization(optional)

    def forward(self, x):
        x = F.relu(self.fc1(x))
        x = self.fc2(x)
        return F.softmax(x, dim=-1)


class ValueNet(torch.nn.Module):
    def __init__(self, state_dim, hidden_dim):
        super().__init__()
        self.fc1 = torch.nn.Linear(state_dim, hidden_dim)
        # self.ln1 = torch.nn.LayerNorm(hidden_dim)
        # self.h_1 = torch.nn.Linear(hidden_dim, hidden_dim)
        # self.ln2 = torch.nn.LayerNorm(hidden_dim)
        self.fc2 = torch.nn.Linear(hidden_dim, 1)

    def forward(self, x):
        x = F.relu(self.fc1(x))
        return self.fc2(x)