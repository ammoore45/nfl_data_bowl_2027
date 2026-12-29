# WARP into the Backfield

**[Track]** · [Author names, affiliations]

---

## Motivation

Part of the NFL Combine experience is taking to the field and showcasing your athleticism. Over recent years, participation in these drills has decreased significantly. With the influx of available data on college performance, are these drills still important for scouting talent? This writeup aims to answer that question as it applies to pass rushers.

Using the provided NFL Next Gen Stats (NGS) Athleticism Score as a proxy, I found that defensive line pressure rates are correlated with athleticism as measured at the Combine. I built upon this link and developed a new athleticism metric called **Weight-Adjusted Rush Potential (WARP)**. This weight-adjusted athleticism score combines official test results with movement measured by the Combine's player tracking. This combination of sources better explains a player's potential to rush the passer effectively. This writeup will step through how WARP was built, how well it explains pass-rushing ability, and how it can be used to scout.

<img src="figures/fig1_motivation.png" width="1000">

*Figure 1. Only defensive-line pressure rate (ρ = 0.42, 71 players) survives correction for the 12 tests. No other outcome is distinguishable from zero.*


## Gervon Dexter: A Case Study

For the sake of illustrating WARP and pointing to its potential, this writeup will focus on **Gervon Dexter**. The Chicago Bears took the defensive tackle 53rd overall in 2023. Six DL/OLB from his class in the provided data were drafted ahead of him, and NGS gave him a lower athleticism score than all six. Among the 17 drafted players from his class with every score (the others had insufficient testing), he ranks 11th in NGS. Despite the lower than average NGS score, Dexter is 2nd in pressures generated versus expected. WARP ranks him 4th.

<img src="figures/fig2_hook.png" width="1000">

*Figure 2. Among the 17 drafted 2023 linemen with every score, the draft put Dexter 5th and NGS put him 11th. WARP puts him 4th, and his pressure rate is 2nd.*

## Methodology

### Data Filtering

Of the 118 edge rushers and interior linemen in the provided 2023–25 Combine classes, 98 have a charted pass rush, for a total of 28,127 rushes. That count already excludes unblocked pressures. Quick throws ($t<2.5$ s) are also dropped (pressure rate 1.9% vs 13.4%), which leaves 18,009 rushes. Requiring at least 50 of these rushes and three official tests leaves 58 prospects: 28 edge rushers and 30 interior rushers.

### Target: Pressures Above Expected (PAE)

Since this sample includes multiple position groups, a fair metric is needed as a grade for performance. The solution is **Pressures Above Expected (PAE)**. This is a pressure metric that is normalized for the player's get-off, alignment, and down and distance. Every rush is graded against what the average player did in the same situation.

Let $p_r = 1$ if rush $r$ produced a pressure. Each rush falls in a context cell $c(r)$: alignment (edge or interior) × passing down (3rd or 4th down, 5+ yards to go) × reaction band. The reaction band is the player's first movement after the snap in game tracking: ≤ 0.2, 0.3, 0.4, 0.5 or ≥ 0.6 s. Let $n_c$ be the number of rushes in cell $c$, and $R_i$ the $n_i$ rushes of player $i$:

$$\bar{p}_{c} = \frac{1}{n_{c}} \sum_{r \in c} p_{r} \qquad \text{and} \qquad P_{i} = \frac{100}{n_{i}} \sum_{r \in R_{i}} \left( p_{r} - \bar{p}_{c(r)} \right)$$

$P_i$ is pressures per 100 rushes above that expectation. 

<img src="figures/fig3_expected_matrix.png" width="1000">

*Figure 3. An average lineman in Dexter's mix of situations would have 76 pressures. He has 95, or +2.7 per 100 rushes.*

### Building WARP

WARP averages two kinds of measurements: official test results, and movement metrics (START, TL and BRK) computed from 10 Hz Combine tracking. Each one is adjusted for weight and standardized the same way. Weight adjustment is not a new concept for athleticism metrics [1,2,3]. Measurement $k$ is regressed on weight $w_i$ by least squares over every pass rusher who has it. Here $s_k = -1$ for timed measurements, so higher is always better. $z_{ik}$ is how many standard deviations a player beat the typical result for his weight:

$$x_{ik} = \alpha_k + \beta_k w_i + \varepsilon_{ik}, \qquad z_{ik} = s_k\thinspace \frac{\hat\varepsilon_{ik} - \overline{\hat\varepsilon}_k}{\operatorname{sd}(\hat\varepsilon_k)}$$

#### Official tests: Athleticism Beyond Size (ABS)

Athleticism Beyond Size (ABS) is the tests-only version of the score. The evaluation uses it to show what the movement metrics add. It uses seven official tests: the 10-yard split, the flying 30 (forty minus split), 3-cone, short shuttle, vertical, broad jump and bench. ABS is the plain average over the tests $K_i$ a player took, and he needs at least three. Every test counts equally. With small samples, fitted weights chase noise. Simple averages predict about as well [4]:

$$\mathrm{ABS}_i = \frac{1}{|K_i|}\sum_{k\in K_i} z_{ik}, \qquad |K_i| \ge 3$$

#### START

The forty starts from a sprinter's stance. An interior lineman rushes from a tight three-point stance into a blocker a yard away. Excluding the first yard of the 10-yard split means eliminating a non-football movement while retaining the observation of his ability to accelerate in a straight line. The steps are:
- Project the forty onto its run direction.
- Interpolate between frames.
- Time the run from 1 to 10 yards.

$$\mathrm{START}_i = t_{10} - t_{1}$$


For interior rushers, START replaces the official 10-yard split. Across all linemen who ran twice, it repeats better than the tracked 0–10 time (r = 0.78 vs 0.65). For interior rushers, it also correlates more strongly with PAE than the official split does ($\rho$ = 0.64 vs 0.30). Edge rushers show the reverse effect ($\rho$ = −0.24 vs 0.36), so their official 10-yard split is retained.

#### TL: Turn Load

The ability to turn at speed is an important trait for pass rushers looking to avoid linemen and reach the quarterback quickly. Of all the on-field drills where we can possibly measure turn load, the end of the wave drill was the most physically demanding. In the wave drill, a lineman shuffles on a coach's signal, then turns and sprints. With speed $v_t$ and direction $\theta_t$, $v_t|\dot\theta_t|$ is centripetal acceleration (yd/s²), the sideways force of a turn:

$$\mathrm{TL}_i = Q_{0.95}\big\lbrace \thinspace v_t\thinspace |\dot\theta_t| \;:\; v_t > 2\ \text{yd/s}\thinspace \big\rbrace $$

TL is his hardest turning while still moving fast. Anyone can spin on the spot. A high turn load means turning hard without slowing down. 85% of the moments that set the score come in the final turn into the sprint.

<img src="figures/fig4_turn_load.gif" width="1000">

*Figure 4. Two interior linemen on similar paths. Both turn at a similar rate at their hardest, but Dexter (89th percentile) does it at about 3.6 yd/s and Elijah Roberts (24th percentile) at about 2.7. That speed is most of the gap in turn load, 6.2 vs 4.3 yd/s².*

#### BRK: Braking

Another important physical trait for a pass rusher is his ability to brake suddenly and change direction. Unlike TL, braking shows up in several drills: the wave drill, four-bag drill, body control drill and short shuttle. A plant is a local minimum of $v_t$ below 1.5 yd/s. Over the window $W_b$, the 0.6 s before plant $b$, braking is:

$$\beta_b = \frac{\max_{t\in W_b}(-\dot v_t)}{\max\negthinspace \big(0.5,\ \max_{t\in W_b} v_t\big)}$$

Each drill's value is the median $\beta_b$ over its plants and attempts. The short shuttle is the exception: it uses raw deceleration, averaged over its first two plants. BRK is the re-standardized mean of the four $z$-scores.

BRK measures how hard he stops relative to how fast he came in. Dividing by entry speed matters, because fast players tend to brake harder in raw terms.

<img src="figures/fig5_braking.gif" width="1000">

*Figure 5. Dexter's wave shuffle in real time. The orange stretches are the 0.6 s of braking into each plant, and each plant scores its steepest slowdown divided by entry speed. Braking isn't his strength: he is average in the wave, slightly below in the four-bag, and slightly below overall.*

#### Putting it together

WARP is simply the mean of the weight-adjusted $z$-scores for the official tests and the movement metrics pulled from the tracking data. The only extra weighting is that turn load and braking are counted twice for edge rushers, which slightly improved the fit to pressure on these players. So $e_i = 2$ if at least half of a player's rushes come from an edge alignment, otherwise $e_i = 1$. Then:

$$\mathrm{WARP}_i = \frac{\sum_{k\in T_i} z_{ik} + z_i^{\mathrm{START}} + e_i\left(z_i^{\mathrm{TL}} + z_i^{\mathrm{BRK}}\right)}{|T_i| + 1 + 2e_i}$$

$T_i$ is the set of official tests he took, other than the 10-yard split. For edge rushers, $z_i^{\mathrm{START}}$ is the $z$-score of the official 10-yard split. Missing components are skipped and leave the denominator too. A player needs at least three official tests.


<img src="figures/fig6_dexter_profile.png" width="1000">

*Figure 6. Dexter's eight components average to a WARP score of +0.66, 12th of the 58 rushers. He ranks 7th in pressure.*


## Evaluation

Every score $S$ gets the same linear model, fit by least squares:

$$P_i = \gamma_{y(i)} + \lambda\thinspace w_i + \beta\thinspace S_i + u_i$$

Here $\gamma_{y(i)}$ is a draft-class intercept and $w_i$ is weight. **In plain terms:** predict each player's pressure rate from his score, after allowing for his class and size. I judge every score two ways:
- **R² out of sample.** I use five-fold cross-validation, stratified by class and repeated 50 times, with $R^2 = 1 - \mathrm{SSE}/\mathrm{SSE}_0$, where $\mathrm{SSE}_0$ predicts each player from his class average. I also train on two classes and predict the third. R² asks how close the predicted rate is.
- **Rank correlation (ρ).** This is Spearman's ρ between score and $P_i$, with weight and class held fixed. It asks whether the score puts rushers in the right order, which is how a draft board is used.

### Results

<img src="figures/fig7_score_ladder.png" width="1000">

*Figure 7. Each movement metric adds to the last. WARP's R² gain over NGS is +0.30 (95% CI +0.12 to +0.47), and ρ rises from 0.41 to 0.70.*

The ABS score alone slightly outperforms the NGS score, though the 95% interval on its R² gain includes zero (−0.02 to +0.17). The tracking elements and unique handling for each type of rusher significantly move the needle. One standard deviation of WARP is worth about two pressures per 100 rushes. Each movement metric also tracks pressure on its own. Turn load correlates at ρ = 0.44 (95% CI 0.19 to 0.63) and braking at 0.37 (0.12 to 0.58). For interior rushers, START correlates at 0.64 (0.33 to 0.83).

<img src="figures/fig8_ngs_vs_warp.png" width="1000">

*Figure 8. The same 58 linemen against each score. NGS leaves a cloud; WARP lines them up.*

When the two scores disagree by 15 or more places, the player's PAE rank sided with WARP for 20 of 21 players, though WARP was built on these players. Some notable discrepancies between NGS and WARP:
- T'Vondre Sweat rose 42 places to 7th (pressure: 15th).
- C.J. West fell from 3rd to 34th (pressure: 36th).

### Confidence

<img src="figures/fig9_fit.png" width="1000">

*Figure 9. WARP's leave-one-out miss on each player. Light blue: accurate on a large sample. Dark blue: notable misses.*

Accuracy grows with sample size. For the 25 rushers with more than 200 rushes, WARP's rank correlation with pressure is 0.83 (95% CI 0.63 to 0.93). Its leave-one-out predictions explain 46% of the variance, with a typical miss of 2.0 pressures per 100. NGS manages 0.67 and 23%. Big misses are mostly small samples. Cedric Johnson, Brenton Cox and Javon Solomon each have 127 rushes or fewer. 52 of the 58 rushers analyzed fall within the 95% confidence interval of WARP compared to rush samples available.

## Limitations

The limitations experienced in creating WARP include, but are not limited to:
- Missing orientation ("o") in the Combine tracking data. It could be used to measure hip flips and turning more effectively. These added features could improve correlation and prediction accuracy even further.
- Participation in the official tests is falling and inconsistent. Fewer missing tests would increase the sample size and limit the variance due to missing scores.
- The pass rush sample is small. More rushes and more players would raise confidence.
- Missing player tracking for those not tested in the combine. This keeps us from being able to filter based on engagement types and isolate between rush types to see where this metric shines.

## Conclusion

This writeup builds the case that the on field drills are still important for scouting talent. A player's athleticism relative to their size correlates with their ability to rush the quarterback. Other performance metrics across different position groups did not hold up. Using NGS as a launching point, WARP was created to measure athletic traits specific to edge and interior rushers alike. It can reliably rank rushers effectively and indicate their ability to generate pressures over expected. With additional data and exploration, this metric can be improved even further.

WARP is by no means a metric that can be used alone to predict a player's ability to rush the passer. Their ability to use their hands, follow assignments, and understand schemes are some traits that cannot be measured under standard physical tests. Physical ability is only part of what makes an athlete a football player. WARP was built to serve as an indication of whether a player has the physical potential to beat blocks and generate pressure. Combined with scouting and coaching, teams can make better selections in the draft and rush the passer more effectively.

Thank you to the NFL Football Operations and Next Gen Stats teams!

## References

1. Robbins, D. W. (2010). The National Football League (NFL) Combine: Does normalized data better predict performance in the NFL draft? *Journal of Strength and Conditioning Research*, 24(11), 2888–2899.
2. Barnwell, B. (2008). Speed Score: a weight-adjusted 40-yard dash for running back prospects. Football Outsiders / ESPN.com. https://www.espn.com/nfl/news/story?id=3337822
3. Platte, K. L. Relative Athletic Score (RAS). https://ras.football
4. Dawes, R. M. (1979). The robust beauty of improper linear models in decision making. *American Psychologist*, 34(7), 571–582.
