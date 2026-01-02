import torch

test = torch.arange(8) + 1

test = test.view(4, 2)
test = test.flip(dims=[-1])
test = test * torch.tensor([-1, 1])

print(test)