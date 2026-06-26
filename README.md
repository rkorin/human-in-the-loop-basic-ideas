# Human-in-the-Loop Basic Ideas

*Iterative model improvement from a single annotated contour*

A human-in-the-loop computer vision workflow where a model starts from minimal annotation and improves through repeated user corrections.

## Overview

This project explores an interactive annotation workflow built around iterative CNN training.

The process starts with a single user-drawn contour. That small amount of annotation is converted into a training signal, a lightweight CNN is trained, and the model is then used to produce a heatmap for the next round of corrections.

The goal is not full automation. The goal is to make each next model suggestion more useful while keeping manual annotation small and focused.

## Workflow

1. A user draws the first contour on an image.
2. The contour is converted into a simple training target.
3. A CNN is trained on the currently available annotations.
4. The model produces a heatmap over the image.
5. The user reviews the result and adds corrections.
6. The corrected annotations are added back into training.
7. The loop repeats.

## Focus

- iterative CNN improvement from minimal annotation
- heatmap-based visual feedback
- practical annotation correction loops
- low-data computer vision experiments

## Why This Is Interesting

Many image tasks start with almost no labeled data.

This repository focuses on a simple alternative to large upfront labeling: begin with one contour, train a small model, inspect the output, correct the mistakes, and keep improving the result through repetition.

## Scope

This repository is focused on the core loop:

- annotate
- train
- generate heatmap
- correct
- retrain

The emphasis is on the interaction pattern rather than on one final architecture.

## Planned Contents

- annotation-to-target conversion ideas
- small CNN training experiments
- heatmap generation and review flow
- correction and retraining loop notes
- failure cases and practical limitations

## Current Editor

The current local application is a standalone editor for reviewed-point annotation.

It supports:

- image list navigation
- green point editing
- blue ignore point editing
- green line drawing
- promoting visible cached proposal points from red to green when cached proposal files are available

This editor is intentionally kept separate from the older multi-tab workspace app.

## Limitations

- early iterations may be unstable because supervision is very small
- simple training targets may limit the quality of the first predictions
- different model designs may respond differently to the same correction loop

## Notes

- Images for this README should be stored in `assets/readme/`.
