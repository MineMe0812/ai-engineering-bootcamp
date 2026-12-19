# Day 09 --- PyTorch Foundations

## Learning objectives

Learn tensor operations, neural-network modules, automatic
differentiation and training loops in PyTorch.

## Lessons covered

1.  PyTorch tensors.
2.  Tensor operations.
3.  Element-wise multiplication versus matrix multiplication.
4.  Neuron calculations with tensors.
5.  Neural-network layer calculations.
6.  `torch.nn` and `nn.Sequential`.
7.  Automatic differentiation with `autograd`.
8.  Training a neural network.
9.  Rebuilding the crypto direction classifier in PyTorch.

## Practical work

Installed CPU PyTorch in the WSL virtual environment. Practiced tensors
and matrix operations, built network layers, used gradients and trained
a PyTorch classifier. The recorded crypto classifier test accuracy was
around 88.5%.

## Important concepts

-   A tensor is PyTorch's fundamental multidimensional data structure.
-   Element-wise multiplication combines corresponding elements; matrix
    multiplication follows linear algebra dimension rules.
-   `nn.Linear(in_features, out_features)` is a fully connected layer.
-   `loss.backward()` computes gradients.
-   `optimizer.step()` updates parameters.
-   `optimizer.zero_grad()` clears accumulated gradients before the next
    update.

## What I can do now

I can create tensors, build a small neural network with `torch.nn`,
calculate loss, backpropagate gradients and write a basic PyTorch
training loop.
