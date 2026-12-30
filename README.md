# Overfitting for Understanding – Yacht Hydrodynamics

> **Note:** This repository is primarily a personal learning aid. I use it to
> learn and understand machine learning. It was built with the help of AI
> (details at the end of this README).

![Yacht data: polynomial of growing degree in the Froude number; train and held-out losses](assets/yacht_complexity.gif)

*Yacht Hydrodynamics, residuary resistance as a polynomial in the Froude number only. One group split (seed 0): 10 Froude values for training (blue), 4 held out (orange: 0.15, 0.325, 0.35, 0.425). Left: fit of degree 0 to 12. Right: train and test MSE. Same split in every frame.*

## The question

When does a flexible model learn the noise instead of the signal, and how do model complexity and amount of data change the error on new data?

1. How do train, test and true loss behave as the polynomial degree grows (synthetic data with a known truth)?
2. How much data does a high-degree polynomial need before it stops hurting?
3. How much do the fitted curves differ between random datasets (bias and variance)?
4. The Yacht data has only 14 distinct Froude numbers. Does a random split give a different picture of overfitting than a split by Froude number?

## Results

### Yacht Hydrodynamics (real data)

The data has 308 rows: 22 hull configurations, each measured at the same 14 Froude numbers (0.125 to 0.45 in steps of 0.025, 22 rows each). Resistance ranges from 0.01 to 62.42 and its spread grows strongly with the Froude number. A model that sees only the Froude number cannot tell the hulls apart: the within-level spread gives an error floor of MSE 2.47 (RMSE 1.57).

Three split types, 100 seeds each; median test MSE:

| Split (100 seeds) | degree 4 | degree 8 | degree 12 |
|---|---|---|---|
| Random, 75 % of rows for training | 2.55 | 2.59 | 2.63 |
| Group by hull, 16 of 22 hulls for training | 2.81 | 2.76 | 2.76 |
| Group by Froude, 10 of 14 values for training | 1.80 | 2.73 | 527.54 |

- **A random split hides the overfitting.** Every Froude value is in the training set, so even degree 12 stays close to the floor (2.63 vs. 2.47). The test set only asks "another hull at a known Froude number".
- **A group split by Froude shows it.** With 10 training values, degree 9 passes through the 10 level means; from degree 10 on the fit is no longer determined by the data and the median test MSE jumps (78.39 at degree 10, 527.54 at degree 12). In the GIF split (seed 0) the test MSE goes from 2.84 at degree 9 to 76.91 at degree 10; the best degree there is 6 (2.60).
- **Extrapolation is the hardest part.** In 51 of 100 Froude splits the held-out values include 0.125 or 0.45. Their median test MSE at degree 6 is 5.03, against 1.18 for the 49 splits with only interior values; at degree 12 it is 118029.57 against 6.72.
- Caveat: an MSE is dominated by the high-Froude rows, and the three split types average over different held-out rows, so the numbers are comparable within a row of the table only roughly. The "best degree" per seed is unstable (for the hull split, degree 12 wins 47 of 100 seeds, by tiny margins).

![Yacht data: rows per Froude value and resistance against Froude number](assets/yacht_overview.png)

![Yacht data: median test MSE for three split types, and interpolation vs. extrapolation for the Froude split](assets/yacht_split_comparison.png)

### Synthetic data with a known truth

`f(x) = sin(2.5x) + 0.4x` on [-1, 1], noise std 0.3 (noise variance 0.09). Here the true loss can be estimated on a dense grid.

![Synthetic data: true function and one training sample of 20 points](assets/synthetic_setup.png)

| Experiment (synthetic) | Result |
|---|---|
| One dataset, N = 20, seed 0: degree with smallest true loss | 3 |
| 200 datasets, N = 20: expected true loss, degree 1 / degree 3 | 0.187 / 0.124 (noise floor 0.09) |
| Degree 9: median true loss over 100 datasets, N = 10 / 50 / 500 | 4.5e5 / 0.116 / 0.092 |

- The training loss never rises with the degree (nested models, least squares), while test and true loss are lowest around degree 3 and rise for high degrees. The bias–variance sweep over 100 datasets per degree gives the same best degree (3).
- Degree 9 with 20 points is unstable mostly at the edges of the interval, where single fits blow up.
- With enough data the same degree-9 model approaches the noise floor (0.092 at N = 500). This holds because the true function is smooth; it is not a general statement.

![Synthetic data: a polynomial of growing degree fits the training points ever better while test and true loss turn upward](assets/complexity.gif)

![Synthetic data: train, test and true loss against polynomial degree](assets/degree_sweep.png)

![Synthetic data: the same degree-9 model with a growing number of training points](assets/data_growth.gif)

![Synthetic data: median true loss against number of training points at degree 9](assets/data_growth.png)

![Synthetic data: 40 fitted curves each for degree 1, 3 and 9](assets/fit_scatter.png)

![Synthetic data: bias squared, variance and expected true loss against degree](assets/bias_variance.png)

## How it works

- Model: `y_hat(x) = sum_k c_k P_k(z)` with `z = 2(x - min)/(max - min) - 1` (min/max from the training data only) and `P_k` the Legendre polynomials.
- Fit: least squares via `numpy.linalg.lstsq` (SVD). The model is linear in `c`, nonlinear in `x`.
- Why Legendre and scaling: monomials `x^k` become almost linearly dependent at high degree; the notebook prints the condition numbers of both bases.
- True loss on synthetic data: `mean((f - y_hat)^2)` over a dense grid plus the noise variance.
- Bias² and variance: averaged over many datasets and over the interval.
- Everything is in `src/polyfit.py` (NumPy). scikit-learn is used only in `tests/` for comparison.

![Condition number: monomial against Legendre basis functions](assets/basis_functions.png)

## What I learned

- This example shows overfitting at higher polynomial degrees.
- It shows the danger of choosing a too high degree while looking only at the training loss.
- It also shows how a model behaves when the input takes only a few discrete values (here 14 Froude numbers).

### Questions I can answer

**Why does the random split stay close to the floor even at degree 12, but the group split by Froude does not?**

With a random split, every Froude value has about 16 training rows, so the polynomial is pinned at all 14 values. The best it can do there is fit the mean of each level, and the test rows come from the same levels. High degrees have no free region to swing in, so the test error stays near the within-level floor.
With a group split by Froude, the 4 held-out values have no training rows. Between and beyond the 10 training values the curve is not constrained by any data. It is worst when 0.125 or 0.45 is held out, because then the model has to extrapolate past the edge.

**Where does the floor of MSE 2.47 come from, and what could lower it?**

The Froude values are discrete, and at each value the 22 rows differ only by hull. A model that sees only the Froude number gives one prediction per level, so it cannot do better than the level mean. The floor is the average within-level variance.
Removing rows to make the spread smaller would not be honest. The legitimate way to lower it is to give the model more information: the five hull parameters as extra inputs.

**Why is degree 10 no longer unique with 10 training values, and what does lstsq do then?**

A degree-10 polynomial has 11 coefficients, but the 10 distinct x-values give a design matrix of rank 10 only. So infinitely many coefficient vectors reach the same, minimal training error. The data cannot tell them apart.
lstsq does not set a parameter to zero. It returns the minimum-norm solution, the one with the smallest coefficient vector. Between the training values this choice comes from the mathematics, not from the data, which is why the curve swings at the held-out values.

**Why is holding out an edge value (0.125 or 0.45) worse than holding out an interior value?**

An interior held-out value lies between two training values, where the curve is held on both sides (interpolation).
An edge value lies outside the training range, where nothing holds the curve (extrapolation). Polynomials grow fast outside their range, and the effect gets stronger with the degree.
At 0.45 there is also the largest spread and the steepest rise in resistance, so errors there are large in absolute terms.
The numbers: at degree 6 the median test MSE is 5.03 when an edge value is held out, against 1.18 for interior values only.

**The resistance spread grows with the Froude number. What does that mean for the MSE, and what would a log target change?**

MSE squares absolute errors, so the rows with the largest values and spread dominate. The within-level variance is 0.004 at Froude 0.125 but 18.5 at 0.45, and the three highest levels make up 91 % of the floor. The fit is driven almost entirely by the fast runs, and errors at low Froude numbers are almost invisible.
A log target measures relative errors instead of absolute ones. That turns the weighting around: the spread of log values is now largest at 0.125 (std 0.73 against 0.08 at 0.45), because values like 0.01 and 0.1 are far apart on a log scale.
Predictions then have to be transformed back with exp, and the error is no longer comparable to the MSE on the raw scale.


**Why can the training error never increase with the degree?**

The models are nested: a polynomial of degree d is also a polynomial of degree d+1 with the last coefficient set to zero.
Least squares finds the minimum over all allowed coefficients. With more coefficients, the old solution is still available, so the minimum can only stay the same or go down.

**What is the "true loss" here, how is it estimated, and why is it not the same as the test loss?**

The true loss is the expected squared error on new data from the same distribution: E[(y − ŷ(x))²]. Because the true function f and the noise variance σ² are known, it is estimated as the mean of (f − ŷ)² over a dense grid of 4001 points plus σ² = 0.09.
The test loss uses 200 fresh noisy points, so it carries its own random sampling error.
Both are estimates. The grid-based one is much less noisy, but it is only possible because the truth is known, which is never the case with real data.

**With N = 10 and degree 9 the training error is about 0. Why, and why is the true loss still huge?**

A degree-9 polynomial has 10 coefficients, so with 10 points it can pass through every point exactly. Training error ≈ 0, noise included.
It reproduces the noise as if it were signal. To do that it needs large coefficients, which make the curve swing wildly between the points and especially near the edges of [−1, 1]. Away from the 10 points the curve has nothing to do with f.

**Why scale x to [−1, 1] and use Legendre polynomials instead of monomials?**

On [−1, 1] the monomials x^k look more and more alike for large k (all flat near 0, all steep near ±1). The columns of the design matrix become almost linearly dependent, and the condition number explodes: about 1.7 · 10⁷ at degree 20.
Legendre polynomials are orthogonal on [−1, 1], so the columns stay well separated, with a condition number of about 6 at degree 20.
Scaling to [−1, 1] keeps values of size about 1, and the scaling uses the training min and max only.
Both bases describe exactly the same model; only the numerical stability differs, as the test with degree 5 shows.

**Why would a random split on the Yacht data look more optimistic than a group split by Froude, and what should be checked first?**

With few discrete Froude values, a random split puts rows with the same Froude value into both training and test. The test set then only asks about known Froude values, which is a form of leakage for the question "new Froude number".
What to check first: how many distinct values there are (14) and how many rows each has (22). The comparison should be repeated over many seeds rather than one split. This is what section 5 of the notebook does.

## Limitations

- Yacht: only the Froude number is used; the five hull parameters are ignored on purpose, so the within-level spread (MSE 2.47) is a floor for this model, not for the data.
- Yacht: the resistance spread grows strongly with the Froude number. Plain MSE weights the high-Froude rows most; a log target (see "Try it" in the notebook) would change the picture.
- Yacht: the group split holds out 4 of 14 values. Whether a split extrapolates depends on whether 0.125 or 0.45 is held out (51 of 100 seeds); the results are reported separately for that reason.
- Yacht: the comparison of split types uses medians over 100 seeds; the means are dominated by a few exploding fits.
- Synthetic: the truth is smooth and one-dimensional. The scaler uses the min/max of each training sample, so the grid near ±1 is partly extrapolation, which inflates high-degree errors.
- Synthetic: the data-growth experiment uses medians, the bias–variance experiment means (very sensitive to a few datasets).
- All seeds (0 for single runs, 0–99 or more for repetitions) were fixed in advance and not chosen for nicer results.

## How to run

```bash
python -m venv .venv
# Windows:      .venv\Scripts\activate
# macOS/Linux:  source .venv/bin/activate
pip install -r requirements.txt
python -m src.make_all
pytest -q
```

The notebook is `notebooks/overfitting-yacht-resistance.ipynb`; `make_all` executes it and saves it with outputs.

## Data

**Synthetic data:** generated in the notebook from a known function with Gaussian noise (no external source).

**Yacht Hydrodynamics** by J. Gerritsma, R. Onnink and A. Versluis (1981; donated to the UCI Machine Learning Repository in 2013).
Source: https://archive.ics.uci.edu/dataset/243/yacht+hydrodynamics, DOI https://doi.org/10.24432/C5XG7R (source page checked 26 Dec 2026; data file downloaded by me – _date to be filled in_)
License: CC BY 4.0 (https://creativecommons.org/licenses/by/4.0/)
Changes: `yacht_hydrodynamics.data` (whitespace-separated, no header) converted to `data/yacht_hydrodynamics.csv` with the column names `longitudinal_position`, `prismatic_coefficient`, `length_displacement`, `beam_draught`, `length_beam`, `froude_number`, `residuary_resistance`; the trailing empty line was dropped. No rows removed (308 rows, no missing values, no duplicate rows).

The MIT license in `LICENSE` covers the code only, not the data.

## About this project

I built this project to learn and understand machine learning. It accompanies
a university ML course, but it is not a course submission.

**Use of AI:** I created this project with the help of Claude (Anthropic).
The AI generated most of the code, visualizations and text of this draft.

**My part:** 
* Selection of Dataset
* Request for comparison of overfitting parameters
* Interpretation of Outcome

This is a learning project and may contain mistakes. Feedback is welcome.
