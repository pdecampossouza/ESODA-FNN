# Method and reconstruction boundaries

**Source:** P. V. de Campos Souza, E. Lughofer, A. J. Guimaraes (2021), *An interpretable evolving fuzzy neural network based on self-organized direction-aware data partitioning and fuzzy logic neurons*, Applied Soft Computing 112, 107829. [DOI](https://doi.org/10.1016/j.asoc.2021.107829).

This is an independently written, educational Python reconstruction, informed by the paper and the author's historical MATLAB framework. It is not the original experimental release. No MATLAB files, datasets or third-party source files are redistributed.

## Equation-to-code map

| Article | Module | Implementation |
|---|---|---|
| Eqs. 1–9 | `operators.py` | AND / OR with product and probabilistic sum; UNI / NULL with linear relevance transform and scaled operators |
| Eqs. 10–16 | `activations.py` | Six output activations and explicit classification convention |
| Sec. 3.1 | `esoda_fnn.py` | Gaussian membership per cloud and dimension, random rule parameters, bias, one selected logical neuron type |
| Eqs. 18–46 | `soda.py` | Unweighted Euclidean/angular distances, recursive scale statistics, density-ranked DA planes, focal points, Voronoi allocation, fusion |
| Eqs. 47–50 | `interpretability.py` | Highest Gaussian intersection, minimum across dimensions, one minus similarity |
| Eqs. 51–52 | `learning.py` | Offline bootstrap Lasso-LARS consensus, pseudoinverse fit |
| Eqs. 53–55 | `learning.py` | Scalar-output RLS, identity initialization and resizing |
| Eq. 56, Algorithm 1 | `esoda_fnn.py` | Stochastic warm-up architecture selection, followed by Bolasso and online structural/parameter update |
| Sec. 4.1 | `demo.py` | Seeded synthetic streams; not the published experimental protocol |

## Architecture selection

The four logical neuron types and six output activations define 24 candidate pairs. The default randomly samples 20 pairs **with replacement**, as an operational interpretation of the stochastic search, using a seed. All four fuzzy activation matrices are evaluated on the warm-up only, and the 24 scores are exported for diagnosis. Only sampled pairs may win; ties are broken by first occurrence. `--search exhaustive` allows all 24. Common random per-rule weights and operator parameters are reused across candidates; this isolates architecture effects. Parameters for new IDs are deterministically sampled from the seed and ID, not re-randomized on each update. Architecture is fixed after warm-up; clouds and consequent weights continue evolving. This is not a continuous online architecture search.

## Output decision ambiguity

Equation 16 appears to sum transformed per-neuron terms, whereas historical MATLAB `activationNeuron.m` and `terceiraCamada.m` compute the output activation from the full linear aggregation (`tempH=x*w`), with a separate vector-angular RAF branch. We follow the single-output aggregation topology. We use the article's ELU equation rather than the different historical MATLAB branch. RAF uses cosine between the full design vector (including bias) and the coefficient vector, with fixed b=1, rather than the historical randomized batch-dependent scaling. Leaky ReLU/ELU alpha is 0.01, as a documented numerical choice.

A literal sign applied to sigmoid or positive RAF yields only the positive class; ReLU can output zero. This cannot yield a useful binary decision for both labels. The `sign` mode retains that behavior (zero is an abstention and counts as an error), **not** an exact implementation of every historical MATLAB activation branch. The default `centered` mode uses the natural decision boundary: zero for signed linear/Leaky ReLU/ELU, 0.5 for sigmoid, exp(-1) for RAF, strictly positive for ReLU (zero mapped to negative). The code uses the equivalent sign of the latent linear score for numerical reliability. Therefore all six heads have identical classification boundaries for fixed coefficients. The winning logical neuron may differ, but the selected activation is generally not uniquely identified by classification accuracy. No claim is made of an activation-specific accuracy improvement. Candidate-boundary figures always depict the latent signed score, even in `sign` mode.

The published RLS updates a linear consequent. We retain that learning objective, not nonlinear least squares. The local explanation decomposes the latent score exactly, including its bias; nonlinear activated outputs are displayed separately.

## SODA and structural evolution

This model uses **unweighted SODA**, not the weighted SODA/LOFO of EFNN-NullUni (2022). All distances use equal weights. The Euclidean spread and angular spread use exact running sufficient statistics for fixed unweighted geometry, with zero-vector conventions (two zero vectors coincide; a zero/nonzero pair has angular distance one). The initial batch uses unique points with their multiplicities for density and DA-plane statistics, and local peak identification uses deterministic tie-breaking. Online density is estimated from supported DA-plane representatives; online cloud widths are reconstructed from pooled plane moments rather than reassigning the full historical dataset. A sigma floor of 0.08 is used on the standardized feature scale. These are practical approximations of the original stages, not guaranteed numerical equivalence with the MATLAB SODA library. Rule IDs are based on focal plane IDs; an ID can disappear and reappear, and reappearing active IDs without retained RLS state are reinitialized. No historical sample buffer is used for model updates.

## Bolasso and RLS

The offline consensus uses 16 bootstrap replications and a 60% threshold, as reported in Sec. 4.1. The Lasso-LARS alpha is selected on the warm-up using three-fold cross-validation over five fractions of alpha_max; this grid is a reconstruction choice, not the original lambda schedule. The bias is not penalized. If no rule reaches consensus, retain the highest-frequency rule (variance breaks ties). The final output coefficients are refitted by pseudoinverse. Pruned initial IDs remain excluded online unless no active rule remains, in which case the largest supported cloud is restored. Newly discovered modes can enter without another Bolasso pass. For rule removal the surviving RLS submatrix is retained; new coefficients start at zero with covariance 1000. These lifecycle policies fill gaps not specified by the article.

The paper reports psi=0.09; the default demonstration uses 0.99 for smoother updates. A positive eigenvalue floor and upper cap (1e7) guard covariance conditioning. The 0.09 audit is included in `example_output/summary.csv`: 497 of 500 updates required clipping in the rings scenario. Neither setting is claimed optimal. Exact equivalence to the regularized batch objective is only tested for fixed regressors and psi=1 without active clipping; moving fuzzy bases break that interpretation.

## Interpretability

The highest common Gaussian membership occurs at the intersection between centers, with value exp(-0.5 * ((c1-c2)/(sigma1+sigma2))^2). Minimum aggregation gives the degree of antecedent change described in Eqs. 47–50. The metric is insensitive to width changes with identical centers (both curves meet at their common peak). This limitation is intentionally retained rather than substituted with a Bhattacharyya distance or area metric. Rule changes are reported for IDs present in consecutive states; births and retirements are separate events. Checkpoint histories show changes of signed consequent coefficients, which are not calibrated class probabilities. Rule text lists the actual Gaussian parameters and random antecedent weights; for AND, `1-w` indicates sensitivity of the first-level disjunction to membership, not feature importance estimated from data. No claim of causal importance or validated human comprehension is made. Filtering text does not change model inference.

## Provenance and reuse

The educational code is derived from the published formulations and the historical MATLAB framework supplied by the author, reusing the Python SODA structure created in the previous EFNN-NullUni educational project. No third-party implementation files are copied. For underlying SODA, cite the algorithm by Gu, Angelov, Kangin and Principe cited as reference [76] of the paper. License for this new software release remains to be determined by the authors; the original article is CC BY 4.0, which is not a software license grant for separate code.
