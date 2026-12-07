# Mathematical Functions in Neural Networks

An educational overview of mathematical foundations for neural networks, focusing on activation functions, loss functions, optimization and gradient descent.

**[Read the original Jupyter notebook](NN_f_Article.ipynb)**

## Topics

- Activation functions and nonlinear transformations
- Loss functions and learning objectives
- Optimization algorithms and gradient descent
- Mathematical equations underlying neural networks

## Intended audience

Students of mathematics, data science and machine learning who want to connect neural network concepts with mathematical notation.

## Getting started

Open the notebook directly on GitHub, or clone the repository and use Jupyter locally.

```bash
git clone https://github.com/AliRezaKhatibi/Mathematical-Functions-in-Neural-Networks.git
cd Mathematical-Functions-in-Neural-Networks
python -m pip install jupyter
jupyter notebook
```

Additional dependencies may be needed to run individual cells.

## Original article introduction

# Mathematical-Functions-in-Neural-Networks
The primary objective of this paper is to explore and analyze the essential mathematical functions and equations that underpin neural networks

# <font color='green'>**Mathematical Functions and Equations in Neural Networks: A Comprehensive Overview**</font>



# Table of Contents:

1. Introduction
2. Importance of Mathematical Functions in Neural Networks
3. Key Mathematical Functions in Neural Networks
A. Activation Functions
B. Loss Functions
C. Optimization Algorithms
4. Mathematical Equations in Neural Networks
5. Gradient Descent and Its Variants
6. Conclusion

# Introduction
Neural networks are computational systems inspired by the structure and functioning of the
human brain. These networks consist of processing units called neurons, which are
connected in layers. Each neuron receives inputs, applies an activation function, and
produces an output that is transmitted to other neurons. Neural networks use learning
algorithms such as backpropagation to adjust the weights between neurons and improve
their performance based on data. These networks are capable of simulating complex
patterns and are used in various tasks such as natural language processing, computer vision,
pattern recognition, and analyzing complex datasets. Since neural networks can respond to
data and improve themselves, they can make intelligent predictions and decisions without
requiring precise programming. For this reason, neural networks have become one of the
main tools in artificial intelligence and machine learning research.
and more in : [NN_f_Article.ipynb](https://github.com/AliRezaKhatibi/Mathematical-Functions-in-Neural-Networks/blob/942dd3fb45634009e6641662f95ee123cfa90757/NN_f_Article.ipynb)


## Numerical implementation notes

For logits `z`, compute softmax after subtracting `max(z)` to avoid exponential overflow. This leaves the normalized probabilities unchanged. For cross-entropy, prefer a library function that accepts logits and evaluates log-softmax internally instead of taking the logarithm of rounded probabilities. The binary logistic loss can be expressed as `max(z, 0) - z*y + log1p(exp(-abs(z)))` for binary target `y`. These equivalent forms improve floating-point stability without changing the mathematical objectives.

Run the dependency-free [numerical example](examples/stable_losses.py) with `python examples/stable_losses.py`. It checks extreme logits, normalization, shift invariance and invalid inputs.
