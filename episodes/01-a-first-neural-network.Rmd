---
title: "A First Neural Network"
teaching: 15 # teaching time in minutes
exercises: 10 # exercise time in minutes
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


## What is a neural network

Our first neural network is composed of 2 input layers,
a hidden layer with one node followed by a hidden
layer with 2 nodes followed by a single output layer. The
[GENANN library](https://github.com/codeplea/genann) uses
Sigmoid layers by default

$f(x) = \begin{cases} 1 & \text{if $x > 45$} \\
                      \frac{1}{1+\exp(-x)} & \text{if $-45 \geq x \geq$ 45}  \\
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

![](fig/sigmoid.png){alt='A function that starts just above 0 at -7, gradually increases until -4 where it increases steeply until 4 and then increases slowly tending to 1' .image-with-shadow width="80%"}

The function maps values between $(-\infty,\infty)$
to $(0,1)$.

We can visualize the neural network using the online
tool [NN-svg](https://alexlenail.me/NN-SVG/index.html),
recall that the network has 2 input nodes, followed by
a hidden node followed by 2 hidden nodes and 2 output
nodes.

![Image of the neural network](fig/xor-network.svg){alt='An image of 2 filled circles representing input nodes followed on the left by a single filled circle representing a single node hidden layer, followed further on the left by 2 filled circles representing hidden layer followed by to filled circles for the output layer.  There are straight lines connecting nodes between layers' .image-with-shadow width="80%"}

![Image of using the neural network visualizer](fig/nn-visualizer.png){alt='Image of the visualizer available at' .image-with-shadow width="80%"}

The network itself has parameters associated to each inputs to each
node called weights.

![](fig/xor-network-labelled.svg){alt='A labelled graph of the neural network with filled dots representing nodes each node with a label and lines connecting nodes, each line with a label for the weignt' .image-with-shadow width="80%"}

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
calculated output is small enough, at which point one has trained
the neural network.

## Building the demonstration XOR application

Within a Jupyter notebook, run the following commands:

### Install linux packages

```bash
!apt-get install libopengl-dev build-essential libgl1-mesa-dev libglu1-mesa-dev freeglut3-dev mesa-utils libglew-dev libglfw3-dev
```

```output
Reading package lists... Done
Building dependency tree... Done
Reading state information... Done
libopengl-dev is already the newest version (1.7.0-1build1).
build-essential is already the newest version (12.10ubuntu1).
The following additional packages will be installed:
  libegl-dev libegl1-mesa-dev libgl-dev libgles-dev libgles1 libglew2.2
  libglfw3 libglu1-mesa libglut-dev libglut3.12 libglvnd-core-dev libglvnd-dev
  libglx-dev libvulkan-dev libwayland-bin libwayland-dev libwayland-server0
  libxcb-xkb1 libxkbcommon-x11-0 libxrandr-dev libxt-dev mesa-utils-bin
Suggested packages:
  glew-utils libosmesa6 libglfw3-doc libwayland-doc libxt-doc
The following NEW packages will be installed:
  freeglut3-dev libegl-dev libegl1-mesa-dev libgl-dev libgl1-mesa-dev
  libgles-dev libgles1 libglew-dev libglew2.2 libglfw3 libglfw3-dev
  libglu1-mesa libglu1-mesa-dev libglut-dev libglut3.12 libglvnd-core-dev
  libglvnd-dev libglx-dev libvulkan-dev libwayland-bin libwayland-dev
  libwayland-server0 libxcb-xkb1 libxkbcommon-x11-0 libxrandr-dev libxt-dev
  mesa-utils mesa-utils-bin
0 upgraded, 28 newly installed, 0 to remove and 0 not upgraded.
Need to get 4,515 kB of archives.
After this operation, 41.5 MB of additional disk space will be used.
Get:1 http://archive.ubuntu.com/ubuntu noble/universe amd64 libglut3.12 amd64 3.4.0-1build1 [98.0 kB]
Get:2 http://archive.ubuntu.com/ubuntu noble/main amd64 libglx-dev amd64 1.7.0-1build1 [14.2 kB]
Get:3 http://archive.ubuntu.com/ubuntu noble/main amd64 libgl-dev amd64 1.7.0-1build1 [102 kB]
Get:4 http://archive.ubuntu.com/ubuntu noble/main amd64 libglvnd-core-dev amd64 1.7.0-1build1 [13.6 kB]
Get:5 http://archive.ubuntu.com/ubuntu noble/main amd64 libegl-dev amd64 1.7.0-1build1 [18.2 kB]
Get:6 http://archive.ubuntu.com/ubuntu noble/main amd64 libgles1 amd64 1.7.0-1build1 [11.6 kB]
Get:7 http://archive.ubuntu.com/ubuntu noble/main amd64 libgles-dev amd64 1.7.0-1build1 [50.5 kB]
Get:8 http://archive.ubuntu.com/ubuntu noble/main amd64 libglvnd-dev amd64 1.7.0-1build1 [3,198 B]
Get:9 http://archive.ubuntu.com/ubuntu noble-updates/main amd64 libgl1-mesa-dev amd64 25.2.8-0ubuntu0.24.04.5 [22.9 kB]
Get:10 http://archive.ubuntu.com/ubuntu noble/main amd64 libglu1-mesa amd64 9.0.2-1.1build1 [152 kB]
Get:11 http://archive.ubuntu.com/ubuntu noble/main amd64 libglu1-mesa-dev amd64 9.0.2-1.1build1 [237 kB]
Get:12 http://archive.ubuntu.com/ubuntu noble/main amd64 libxt-dev amd64 1:1.2.1-1.2build1 [394 kB]
Get:13 http://archive.ubuntu.com/ubuntu noble/universe amd64 libglut-dev amd64 3.4.0-1build1 [125 kB]
Get:14 http://archive.ubuntu.com/ubuntu noble/universe amd64 freeglut3-dev amd64 3.4.0-1build1 [2,022 B]
Get:15 http://archive.ubuntu.com/ubuntu noble-updates/main amd64 libegl1-mesa-dev amd64 25.2.8-0ubuntu0.24.04.5 [26.9 kB]
Get:16 http://archive.ubuntu.com/ubuntu noble/universe amd64 libglew2.2 amd64 2.2.0-4build1 [187 kB]
Get:17 http://archive.ubuntu.com/ubuntu noble/universe amd64 libglew-dev amd64 2.2.0-4build1 [280 kB]
Get:18 http://archive.ubuntu.com/ubuntu noble/universe amd64 libglfw3 amd64 3.3.10-1build1 [80.5 kB]
Get:19 http://archive.ubuntu.com/ubuntu noble/universe amd64 libglfw3-dev amd64 3.3.10-1build1 [41.5 kB]
Get:20 http://archive.ubuntu.com/ubuntu noble/main amd64 libvulkan-dev amd64 1.3.275.0-1build1 [1,239 kB]
Get:21 http://archive.ubuntu.com/ubuntu noble/main amd64 libwayland-server0 amd64 1.22.0-2.1build1 [33.9 kB]
Get:22 http://archive.ubuntu.com/ubuntu noble/main amd64 libxcb-xkb1 amd64 1.15-1ubuntu2 [32.3 kB]
Get:23 http://archive.ubuntu.com/ubuntu noble/main amd64 libxkbcommon-x11-0 amd64 1.6.0-1build1 [14.5 kB]
Get:24 http://archive.ubuntu.com/ubuntu noble/main amd64 libxrandr-dev amd64 2:1.5.2-2build1 [26.4 kB]
Get:25 http://archive.ubuntu.com/ubuntu noble/universe amd64 mesa-utils-bin amd64 9.0.0-2 [164 kB]
Get:26 http://archive.ubuntu.com/ubuntu noble/main amd64 libwayland-bin amd64 1.22.0-2.1build1 [20.6 kB]
Get:27 http://archive.ubuntu.com/ubuntu noble/main amd64 libwayland-dev amd64 1.22.0-2.1build1 [71.3 kB]
Get:28 http://archive.ubuntu.com/ubuntu noble/universe amd64 mesa-utils amd64 9.0.0-2 [1,051 kB]
Fetched 4,515 kB in 2s (2,186 kB/s)
Selecting previously unselected package libglut3.12:amd64.
(Reading database ... 122917 files and directories currently installed.)
Preparing to unpack .../00-libglut3.12_3.4.0-1build1_amd64.deb ...
Unpacking libglut3.12:amd64 (3.4.0-1build1) ...
Selecting previously unselected package libglx-dev:amd64.
Preparing to unpack .../01-libglx-dev_1.7.0-1build1_amd64.deb ...
Unpacking libglx-dev:amd64 (1.7.0-1build1) ...
Selecting previously unselected package libgl-dev:amd64.
Preparing to unpack .../02-libgl-dev_1.7.0-1build1_amd64.deb ...
Unpacking libgl-dev:amd64 (1.7.0-1build1) ...
Selecting previously unselected package libglvnd-core-dev:amd64.
Preparing to unpack .../03-libglvnd-core-dev_1.7.0-1build1_amd64.deb ...
Unpacking libglvnd-core-dev:amd64 (1.7.0-1build1) ...
Selecting previously unselected package libegl-dev:amd64.
Preparing to unpack .../04-libegl-dev_1.7.0-1build1_amd64.deb ...
Unpacking libegl-dev:amd64 (1.7.0-1build1) ...
Selecting previously unselected package libgles1:amd64.
Preparing to unpack .../05-libgles1_1.7.0-1build1_amd64.deb ...
Unpacking libgles1:amd64 (1.7.0-1build1) ...
Selecting previously unselected package libgles-dev:amd64.
Preparing to unpack .../06-libgles-dev_1.7.0-1build1_amd64.deb ...
Unpacking libgles-dev:amd64 (1.7.0-1build1) ...
Selecting previously unselected package libglvnd-dev:amd64.
Preparing to unpack .../07-libglvnd-dev_1.7.0-1build1_amd64.deb ...
Unpacking libglvnd-dev:amd64 (1.7.0-1build1) ...
Selecting previously unselected package libgl1-mesa-dev:amd64.
Preparing to unpack .../08-libgl1-mesa-dev_25.2.8-0ubuntu0.24.04.5_amd64.deb ...
Unpacking libgl1-mesa-dev:amd64 (25.2.8-0ubuntu0.24.04.5) ...
Selecting previously unselected package libglu1-mesa:amd64.
Preparing to unpack .../09-libglu1-mesa_9.0.2-1.1build1_amd64.deb ...
Unpacking libglu1-mesa:amd64 (9.0.2-1.1build1) ...
Selecting previously unselected package libglu1-mesa-dev:amd64.
Preparing to unpack .../10-libglu1-mesa-dev_9.0.2-1.1build1_amd64.deb ...
Unpacking libglu1-mesa-dev:amd64 (9.0.2-1.1build1) ...
Selecting previously unselected package libxt-dev:amd64.
Preparing to unpack .../11-libxt-dev_1%3a1.2.1-1.2build1_amd64.deb ...
Unpacking libxt-dev:amd64 (1:1.2.1-1.2build1) ...
Selecting previously unselected package libglut-dev:amd64.
Preparing to unpack .../12-libglut-dev_3.4.0-1build1_amd64.deb ...
Unpacking libglut-dev:amd64 (3.4.0-1build1) ...
Selecting previously unselected package freeglut3-dev:amd64.
Preparing to unpack .../13-freeglut3-dev_3.4.0-1build1_amd64.deb ...
Unpacking freeglut3-dev:amd64 (3.4.0-1build1) ...
Selecting previously unselected package libegl1-mesa-dev:amd64.
Preparing to unpack .../14-libegl1-mesa-dev_25.2.8-0ubuntu0.24.04.5_amd64.deb ...
Unpacking libegl1-mesa-dev:amd64 (25.2.8-0ubuntu0.24.04.5) ...
Selecting previously unselected package libglew2.2:amd64.
Preparing to unpack .../15-libglew2.2_2.2.0-4build1_amd64.deb ...
Unpacking libglew2.2:amd64 (2.2.0-4build1) ...
Selecting previously unselected package libglew-dev:amd64.
Preparing to unpack .../16-libglew-dev_2.2.0-4build1_amd64.deb ...
Unpacking libglew-dev:amd64 (2.2.0-4build1) ...
Selecting previously unselected package libglfw3:amd64.
Preparing to unpack .../17-libglfw3_3.3.10-1build1_amd64.deb ...
Unpacking libglfw3:amd64 (3.3.10-1build1) ...
Selecting previously unselected package libglfw3-dev:amd64.
Preparing to unpack .../18-libglfw3-dev_3.3.10-1build1_amd64.deb ...
Unpacking libglfw3-dev:amd64 (3.3.10-1build1) ...
Selecting previously unselected package libvulkan-dev:amd64.
Preparing to unpack .../19-libvulkan-dev_1.3.275.0-1build1_amd64.deb ...
Unpacking libvulkan-dev:amd64 (1.3.275.0-1build1) ...
Selecting previously unselected package libwayland-server0:amd64.
Preparing to unpack .../20-libwayland-server0_1.22.0-2.1build1_amd64.deb ...
Unpacking libwayland-server0:amd64 (1.22.0-2.1build1) ...
Selecting previously unselected package libxcb-xkb1:amd64.
Preparing to unpack .../21-libxcb-xkb1_1.15-1ubuntu2_amd64.deb ...
Unpacking libxcb-xkb1:amd64 (1.15-1ubuntu2) ...
Selecting previously unselected package libxkbcommon-x11-0:amd64.
Preparing to unpack .../22-libxkbcommon-x11-0_1.6.0-1build1_amd64.deb ...
Unpacking libxkbcommon-x11-0:amd64 (1.6.0-1build1) ...
Selecting previously unselected package libxrandr-dev:amd64.
Preparing to unpack .../23-libxrandr-dev_2%3a1.5.2-2build1_amd64.deb ...
Unpacking libxrandr-dev:amd64 (2:1.5.2-2build1) ...
Selecting previously unselected package mesa-utils-bin:amd64.
Preparing to unpack .../24-mesa-utils-bin_9.0.0-2_amd64.deb ...
Unpacking mesa-utils-bin:amd64 (9.0.0-2) ...
Selecting previously unselected package libwayland-bin.
Preparing to unpack .../25-libwayland-bin_1.22.0-2.1build1_amd64.deb ...
Unpacking libwayland-bin (1.22.0-2.1build1) ...
Selecting previously unselected package libwayland-dev:amd64.
Preparing to unpack .../26-libwayland-dev_1.22.0-2.1build1_amd64.deb ...
Unpacking libwayland-dev:amd64 (1.22.0-2.1build1) ...
Selecting previously unselected package mesa-utils.
Preparing to unpack .../27-mesa-utils_9.0.0-2_amd64.deb ...
Unpacking mesa-utils (9.0.0-2) ...
Setting up libglfw3:amd64 (3.3.10-1build1) ...
Setting up libwayland-server0:amd64 (1.22.0-2.1build1) ...
Setting up libvulkan-dev:amd64 (1.3.275.0-1build1) ...
Setting up libglvnd-core-dev:amd64 (1.7.0-1build1) ...
Setting up libxcb-xkb1:amd64 (1.15-1ubuntu2) ...
Setting up libwayland-bin (1.22.0-2.1build1) ...
Setting up libxrandr-dev:amd64 (2:1.5.2-2build1) ...
Setting up libxt-dev:amd64 (1:1.2.1-1.2build1) ...
Setting up libglut3.12:amd64 (3.4.0-1build1) ...
Setting up libgles1:amd64 (1.7.0-1build1) ...
Setting up libxkbcommon-x11-0:amd64 (1.6.0-1build1) ...
Setting up libglew2.2:amd64 (2.2.0-4build1) ...
Setting up libglx-dev:amd64 (1.7.0-1build1) ...
Setting up libglu1-mesa:amd64 (9.0.2-1.1build1) ...
Setting up libgl-dev:amd64 (1.7.0-1build1) ...
Setting up libegl-dev:amd64 (1.7.0-1build1) ...
Setting up libwayland-dev:amd64 (1.22.0-2.1build1) ...
Setting up mesa-utils-bin:amd64 (9.0.0-2) ...
Setting up libglu1-mesa-dev:amd64 (9.0.2-1.1build1) ...
Setting up libgles-dev:amd64 (1.7.0-1build1) ...
Setting up libglvnd-dev:amd64 (1.7.0-1build1) ...
Setting up libglew-dev:amd64 (2.2.0-4build1) ...
Setting up mesa-utils (9.0.0-2) ...
Setting up libgl1-mesa-dev:amd64 (25.2.8-0ubuntu0.24.04.5) ...
Setting up libglut-dev:amd64 (3.4.0-1build1) ...
Setting up libegl1-mesa-dev:amd64 (25.2.8-0ubuntu0.24.04.5) ...
Setting up libglfw3-dev:amd64 (3.3.10-1build1) ...
Setting up freeglut3-dev:amd64 (3.4.0-1build1) ...
Processing triggers for man-db (2.12.0-4build2) ...
Processing triggers for libc-bin (2.39-0ubuntu8.12) ...
```

### Get LambdaNative library

```bash
!git clone https://github.com/part-cw/lambdanative
```

```output
Cloning into 'lambdanative'...
remote: Enumerating objects: 11512, done.
remote: Counting objects: 100% (587/587), done.
remote: Compressing objects: 100% (251/251), done.
remote: Total 11512 (delta 421), reused 339 (delta 336), pack-reused 10925 (from 4)
Receiving objects: 100% (11512/11512), 27.79 MiB | 22.28 MiB/s, done.
Resolving deltas: 100% (6799/6799), done.
```

### Setup configuration and build XOR application

```bash
%cd lambdanative
!ls
!cp SETUP.template SETUP
!cp PROFILE.template PROFILE
!./configure DemoGenannXOR
!make
```

```output
apps	      languages      Makefile  PROFILE.template  targets
config.guess  libraries      make.sh   README.md	 templates
configure     LICENSE	     modules   scripts		 tools
docs	      LNCONFIG.h.in  plugins   SETUP		 VERSION
fonts	      loaders	     PROFILE   SETUP.template
==> configured to build DemoGenannXOR for linux in normal mode
 == using source in /content/lambdanative/apps/DemoGenannXOR
=== using profile your profile name here [/content/lambdanative/PROFILE]..
=== configured to build DemoGenannXOR version 1.0 for linux on linux in normal mode

==> checking for required tools..
==> checking for required libraries..
==> checking for lambdanative tools..
 => building lambdanative tool pngtool..
lambdanative: ff0b80f
==> creating libraries needed for pngtool..
 => libz..
 => downloading https://github.com/madler/zlib/releases/download/v1.4/zlib-1.4.tar.gz..
 == hash 6bb95b58fb638ec49d921557bf66183baa4c6522
 => extracting /root/.cache/lambdanative/packages/zlib-1.4.tar.gz..
 => configuring source in /root/.lambdanative/tmp_install/zlib-1.4 ...
 => compiling source..
 => cleaning up..
 => libpng..
 => downloading http://prdownloads.sourceforge.net/libpng/libpng-1.6.59.tar.gz..
 == hash debbdb4fafd99a3dffdd9b3895cd097ca0fe3ed4
 => extracting /root/.cache/lambdanative/packages/libpng-1.6.59.tar.gz..
 => configuring source in /root/.lambdanative/tmp_install/libpng-1.6.59 ...
 => compiling source..
 => compiling source..
 => cleaning up..
 => libjpeg..
 => downloading https://jpegclub.org/reference/wp-content/uploads/2026/01/jpegsrc.v10.tar.gz..
 == hash 73eab5302331c845d3d4b02b83fc1d22c4b276c9
 => extracting /root/.cache/lambdanative/packages/jpegsrc.v10.tar.gz..
 => patching source...
 => configuring source in /root/.lambdanative/tmp_install/jpeg-10 ...
 => compiling source..
 => compiling source..
 => compiling source..
 => compiling source..
 => cleaning up..
 => libfreetype..
 => downloading https://download-mirror.savannah.gnu.org/releases/freetype/freetype-2.15.0.tar.gz..
 == hash 9186627467a616d9a9e3e574748ac0c45fa77398e6364edef3041a8ba8d92f64
 => extracting /root/.cache/lambdanative/packages/freetype-2.15.0.tar.gz..
 => patching source...
 => configuring source in /root/.lambdanative/tmp_install/freetype-2.15.0 ...
 => compiling source..
 => compiling source..
 => cleaning up..
 => libgd..
 => downloading https://github.com/libgd/libgd/releases/download/gd-2.3.3/libgd-2.3.3.tar.gz..
 == hash a275344fb56161df6a06679bf0bf29c30930d8eb
 => extracting /root/.cache/lambdanative/packages/libgd-2.3.3.tar.gz..
 => patching source...
 => applying patches from ../flip_macro.patch
 => configuring source in /root/.lambdanative/tmp_install/libgd-2.3.3 ...
 => compiling source..
 => cleaning up..
 => libgambit..
 => downloading https://github.com/gambit/gambit/archive/v4.9.8/gambit-v4.9.8.tar.gz..
 == hash a42e699c0872c68a36214e8cc22f504f03ce6daa
 => extracting /root/.cache/lambdanative/packages/gambit-v4.9.8.tar.gz..
 => patching source...
 => configuring source in /root/.lambdanative/tmp_install/gambit-4.9.8 ...
 => compiling source..
 => compiling source..
 => cleaning up..
 => liblambdanative..
 => cleaning up..
 => exploding library libgambit..
 => exploding library liblambdanative..
 => exploding library libz..
 => exploding library libpng..
 => exploding library libfreetype..
 => exploding library libjpeg..
 => exploding library libgd..
 => compiling scheme payload..
    /content/lambdanative/modules/config/config.scm ..
    /content/lambdanative/modules/ln_core/ln_core.scm ..
    /content/lambdanative/modules/gd/gd.scm ..
    /content/lambdanative/apps/pngtool/main.scm ..
 => done compiling scheme payload
 => generating hook..
 => assembling payload..
 == /root/.cache/lambdanative/linux/lib/libpayload.a
==> creating linux loader needed for pngtool..
 => processing sounds needed for pngtool..
 => compiling application..
 => cleaning up..
=== /root/.cache/lambdanative/linux/pngtool
==> installing pngtool as a lambdanative tool
 => building lambdanative tool packtool..
lambdanative: ff0b80f
==> creating libraries needed for packtool..
 => liblambdanative..
 => cleaning up..
 => exploding library liblambdanative..
 => compiling scheme payload..
    /content/lambdanative/apps/packtool/main.scm ..
 => done compiling scheme payload
 => generating hook..
 => assembling payload..
 == /root/.cache/lambdanative/linux/lib/libpayload.a
==> creating linux loader needed for packtool..
 => processing sounds needed for packtool..
 => compiling application..
 => cleaning up..
=== /root/.cache/lambdanative/linux/packtool
==> installing packtool as a lambdanative tool
 => building lambdanative tool ttftool..
lambdanative: ff0b80f
==> creating libraries needed for ttftool..
 => liblambdanative..
 => cleaning up..
 => exploding library liblambdanative..
 => compiling scheme payload..
    /content/lambdanative/modules/ttf/ttf.scm ..
    /content/lambdanative/apps/ttftool/main.scm ..
 => done compiling scheme payload
 => generating hook..
 => assembling payload..
 == /root/.cache/lambdanative/linux/lib/libpayload.a
==> creating linux loader needed for ttftool..
 => processing sounds needed for ttftool..
 => compiling application..
 => cleaning up..
=== /root/.cache/lambdanative/linux/ttftool
==> installing ttftool as a lambdanative tool
 => building lambdanative tool lngtool..
lambdanative: ff0b80f
==> creating libraries needed for lngtool..
 => liblambdanative..
 => cleaning up..
 => exploding library liblambdanative..
 => compiling scheme payload..
    /content/lambdanative/apps/lngtool/main.scm ..
 => done compiling scheme payload
 => generating hook..
 => assembling payload..
 == /root/.cache/lambdanative/linux/lib/libpayload.a
==> creating linux loader needed for lngtool..
 => processing sounds needed for lngtool..
 => compiling application..
 => cleaning up..
=== /root/.cache/lambdanative/linux/lngtool
==> installing lngtool as a lambdanative tool
 => building lambdanative tool webassettool..
lambdanative: ff0b80f
==> creating libraries needed for webassettool..
 => liblambdanative..
 => cleaning up..
 => exploding library liblambdanative..
 => compiling scheme payload..
    /content/lambdanative/modules/pregexp/pregexp.scm ..
    /content/lambdanative/modules/url/url.scm ..
    /content/lambdanative/modules/cgi/cgi.scm ..
    /content/lambdanative/modules/base64/base64.scm ..
    /content/lambdanative/modules/website/website.scm ..
    /content/lambdanative/apps/webassettool/main.scm ..
 => done compiling scheme payload
 => generating hook..
 => assembling payload..
 == /root/.cache/lambdanative/linux/lib/libpayload.a
==> creating linux loader needed for webassettool..
 => processing sounds needed for webassettool..
 => compiling application..
 => cleaning up..
=== /root/.cache/lambdanative/linux/webassettool
==> installing webassettool as a lambdanative tool
==> cleaning up build files..
=== using profile your profile name here [/content/lambdanative/PROFILE]..
=== configured to build DemoGenannXOR version 1.0 for linux on linux in normal mode
lambdanative: ff0b80f
==> creating libraries needed for DemoGenannXOR..
 => liblambdanative..
 => cleaning up..
 => libgenann..
 => downloading https://github.com/codeplea/genann/archive/refs/tags/v1.1.1.tar.gz..
 == hash 56a87b3f4b791ed3673df7d169847ce24f80943a
 => extracting /root/.cache/lambdanative/packages/v1.1.1.tar.gz..
 => exploding library libgambit..
 => exploding library liblambdanative..
 => exploding library libgenann..
==> updating embedded files for DemoGenannXOR..
==> updating web assets for DemoGenannXOR..
 => compiling scheme payload..
    /content/lambdanative/modules/config/config.scm ..
    /content/lambdanative/modules/ln_core/ln_core.scm ..
    /content/lambdanative/modules/genann/genann.scm ..
    /content/lambdanative/apps/DemoGenannXOR/main.scm ..
 => done compiling scheme payload
 => generating hook..
 => assembling payload..
 == /root/.cache/lambdanative/linux/lib/libpayload.a
==> creating linux loader needed for DemoGenannXOR..
 => processing sounds needed for DemoGenannXOR..
 => compiling application..
 => cleaning up..
=== /root/.cache/lambdanative/linux/DemoGenannXOR
==> making package..
 => making generic zip archive /root/.cache/lambdanative/packages/DemoGenannXOR-1.0-linux.zip..
=== /root/.cache/lambdanative/packages/DemoGenannXOR-1.0-linux.zip
```

### Run the application

```bash
!ls /root/.cache/lambdanative/linux/DemoGenannXOR/
!/root/.cache/lambdanative/linux/DemoGenannXOR/DemoGenannXOR
```

```output
DemoGenannXOR  DemoGenannXOR.desktop
Genann XOR Test
--XOR Test--
0.
1.
1.
0.
100% PASS!
--OR Test--
0.
1.
1.
1.
100% PASS!
--AND Test--
0.
0.
0.
1.
100% PASS!



BEFORE TRAINING
0   0  =>  0.
0   1  =>  0.
1   0  =>  0.
1   1  =>  0.

Training using backward propagation for 10000 iterations!...


AFTER TRAINING
0   0  =>  0.
0   1  =>  1.
1   0  =>  1.
1   1  =>  0.
```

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

