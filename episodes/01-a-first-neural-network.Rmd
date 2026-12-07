---
title: "A First Neural Network"
teaching: 10 # teaching time in minutes
exercises: 2 # exercise time in minutes
---

:::::::::::::::::::::::::::::::::::::: questions 

- What is a neural network?

::::::::::::::::::::::::::::::::::::::::::::::::

::::::::::::::::::::::::::::::::::::: objectives

- Explain how one can use data to generate a function

::::::::::::::::::::::::::::::::::::::::::::::::

## Introduction

A first exercise is to create a function that reproduces the XOR function.
The XOR function takes in 2 inputs which can be either 0 or 1 and produces
one output.


| X | Y | Output |
|-- |-- |--      |
| 0 | 0 | 0      |
| 1 | 0 | 1      |
| 0 | 1 | 1      |
| 1 | 1 | 1      |

The XOR function is also used in logic gates.

::::::::::::::::::::::::::::::::::::: challenge 

## Challenge 1: Can you do it?

What other two input functions are used in logic gates?


:::::::::::::::::::::::: solution 

Examples of other functions are AND, NAND and OR.
 

:::::::::::::::::::::::::::::::::

::::::::::::::::::::::::::::::::::::::::::::::::


Our first neural network is composed of 2 input layers,
a hidden layer with one node followed by a hidden
layer with 2 nodes followed by a single output layer. The
[GENANN library](https://github.com/codeplea/genann) uses
Sigmoid layers by default

$f(x) = \begin{cases} 1 & \text{if $x > 45$} \\
                      \frac{1}{1+\exp{-x}} & \text{if $-45 \geq x \geq$ 45}  \\
		      0 & \text{if $x < -45$}
        \end{cases}$

A plot of this function can be created in a Jupyter notebook
by typing the following

```python
import matplotlib.pyplot as plt
import numpy as np
x = np.arange(-7,7,0.1)
f = 1./(1 + np.exp(-x))
plt.plot(x,f)
plt.ylabel('The sigmoid function')
plt.show()
```

![Image of the sigmoid function](fig/sigmoid.png)

The function maps values between $(-\infty,\infty)$
to $(0,1)$.

We can visualize the neural network using the online
tool [NN-svg](https://alexlenail.me/NN-SVG/index.html),
recall that the network has 2 input nodes, followed by
a hidden node followed by 2 hidden nodes and 2 output
nodes.

![Image of the neural network](fig/xor-network.svg)

![Image of using the neural network visualizer](fig/nn-visualizer.png)

The network itself has parameters associated to each inputs to each
node called weights.

![Image of the neural network with labels for nodes and weights](fig/xor-network-labelled.svg)

The input to $N10$ is the output of $N00$ multiplied by $W00$
added to the output of $N01$ multiplied bu $W01$.  The process
of training the network is finding values for the weights
such that the neural network approximates the XOR function.

This is done iteratively, first a random set of initial weights
are choosen. A set of input values are fed into the network and
the resulting output calcualted.  The difference between the
resulting output and the expected output is then calculated.  The
values of the weights are then adjusted to reduce the difference
between the expected output and the calculated output.  This can be
done in several different ways, for example:
- One could randomly adjust a weight a small amount, and accept the
  change if it reduces the difference between the expected output and
  the calculated output
- One could use calculus to determine what small changes in the weights
  would lead to a reduction in the difference between the expected
  output and the calculated output
The process of adjusting the weights is done iteratively until one is
satisfied that the difference between the expected output and the
calculated output is small enought, at which point one has trained
the neural network.

::::::::::::::::::::::::::::::::::::: challenge 

## Challenge 2: Can you do it?

The XOR function takes in values that are 0 or 1.  However,
the neural network can take in values between $(-\infty,\infty)$.
How can we interpret the output of the trained neural network
for out of domain inputs?


:::::::::::::::::::::::: solution 

This is a common problem in machine learning.  For the XOR function,
the domain of inputs is precisely known, so one could filter it.  For
problems in computer vision, the domain of inputs is not precisely
known, and users often want to use neural networks as statistical
models that can interpolate between different but similar inputs that
are not all in the training data set.  One should be careful when using
neural networks when input data is very different from the training
data.
 

:::::::::::::::::::::::::::::::::

::::::::::::::::::::::::::::::::::::::::::::::::



::::::::::::::::::::::::::::::::::::: keypoints 

- Machine learning models require training
- They approximate functions that resemble the training data

::::::::::::::::::::::::::::::::::::::::::::::::

