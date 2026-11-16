# 0008. The app's ML code is a Go module in this repository

- Status: Superseded by [0009](0009-only-training-lives-here-the-logbook-runs-the-models.md)
- Date: 2026-11-16

## Context

First proposal of the split on 2026-11-16, replaced the same day.

## Decision

- The ML code the app uses is a Go module in this repository, imported by the app, with the Logbook as a submodule for the command line.
