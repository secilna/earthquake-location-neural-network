# Earthquake Location with a Learned Travel-Time Model

Locating earthquakes (x, y, depth) from P- and S-wave arrival times at 25 stations, using a neural network that learns how long seismic waves take to travel through the ground.

Course project for MATH482 at Boğaziçi University (Kaggle in-class competition).

![Located events](figures/located_events.png)

## Problem

The routine earthquake catalog is systematically wrong: against accurately relocated events, its positions are shifted by more than 1 km. Only 362 of the 1,620 training events have accurate positions, about 2.5% of the arrival times are badly wrong, and one fault is active almost only in the test period.

## Approach

1. **Forward model.** A small neural network predicts travel time as a correction to the straight-line time, plus a correction for each station. A robust loss keeps bad picks from dominating.
2. **Location by gradient descent.** With the network frozen, position and origin time are optimised from five starting points, and the best fit is kept.
3. **Joint training.** The network and the locations of all events are refined together, with trusted events tied to their accurate positions.
4. **Direct network, for comparison.** A second network maps arrival times straight to a position. It is trained on data simulated with the forward model.

## Results

Mean 3D error in km on hidden events, with single errors capped at 10 km. Picks were thinned to match the test set.

| Method | Random events (72) | Entire hidden fault (92) |
|---|---|---|
| Routine catalog | 2.224 | 1.094 |
| Gradient descent, before joint training | 0.569 | 0.810 |
| **Gradient descent, after joint training** | **0.560** | **0.580** |
| Direct network | 0.989 | 1.132 |

- Joint training matters most on a fault the model has no accurate locations for (0.810 to 0.580 km).
- The direct network is less accurate but far faster: about 2 ms for 72 events, against about 4 s.
- Error grows when there are few picks: 0.79 km with 8–14 picks, 0.42 km with 25 or more.

The hidden-fault test is there because a random split alone would be too optimistic: the test period contains a fault with almost no training examples.

## Run it

The competition data is not included. Put these files next to the notebook: `stations.csv`, `quarries.csv`, `train_events.csv`, `train_picks.csv`, `relocated_events.csv`, `test_events.csv`, `test_picks.csv`.

```bash
pip install -r requirements.txt
jupyter notebook earthquake_location.ipynb
```

The saved run used Python 3.13. It writes its predictions to `submission.csv`.

## AI disclosure

This notebook was developed with the help of Claude (Anthropic).
