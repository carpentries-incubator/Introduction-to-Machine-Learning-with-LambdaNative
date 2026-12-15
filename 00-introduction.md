---
title: "Introduction to Edge Machine Learning"
teaching: 5 # teaching time in minutes
exercises: 10 # exercise time in minutes
---

:::::::::::::::::::::::::::::::::::::: questions 

- Why should one develop a machine learning model for the edge?

::::::::::::::::::::::::::::::::::::::::::::::::

::::::::::::::::::::::::::::::::::::: objectives

- Introduce machine learning and computer vision
- Motivate the need for computer vision on mobile devices

::::::::::::::::::::::::::::::::::::::::::::::::

## Introduction

The aim of this lesson is to introduce neural networks and ways to
use them in a cross platform, manner, in particular on mobile phones.

The motivating problem is to classify a skin disease from a photo
taken on a mobile phone.  The lesson focusses on modifying existing
code for that builds on two C libraries
[Genann](https://github.com/codeplea/genann)
and [TinyMaix](https://github.com/sipeed/TinyMaix).  No knowledge of
C is required as the applications are use these libraries through
Scheme.

## Demo

To demonstrate a typical workflo, we will detect a digit using a
mobile phone.  The application is available in the LambdaNative
repository [DemoDigitDetect](https://github.com/part-cw/lambdanative/tree/master/apps/DemoDigitDetect)

![Image of the number 2](fig/2.png)


::::::::::::::::::::::::::::::::::::: challenge 

## Challenge 1: Can you do it?

Why would the ability to classify a skin disease on a mobile phone
without internet access be helpful?  Can you think of other situations
where using a low computational power device without internet access to
classify an image would be useful?


:::::::::::::::::::::::: solution 

## Possible answers

- Such tools can be used to reduce workloads for medical professionals
  by helping people know when to seek advice.  They allow the individual
  choice in choosing who to share the diagnostic information with.

- Other areas of application include disease detection in plants and in
  collecting data, for example classifying objects in a scene.
 

:::::::::::::::::::::::::::::::::

::::::::::::::::::::::::::::::::::::::::::::::::

::::::::::::::::::::::::::::::::::::: keypoints 

- Computer vision and machine learning have the potential to 
  help automate information collection

::::::::::::::::::::::::::::::::::::::::::::::::

