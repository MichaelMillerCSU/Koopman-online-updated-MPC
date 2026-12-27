# Errata

*Learning model predictive control of nonlinear systems with time-varying parameters using Koopman operator*

- **Lemma 1 (pp. 4–5).** Interchange the stated dimensions of $\bar x$ and $\tilde b$, delete the first $=\|\tilde A^\dagger\tilde b\|_2^2$ in (13), and replace $\|z\|_2^2$ after (16) with $\|\tilde A z-\tilde b\|_2^2$, where $z$ denotes a general least-squares solution.
- **Theorem 2 (p. 6).** In (18), $\tilde X,\tilde B,\tilde D$ have sizes $\tilde N\times\tilde L$, $\tilde L\times\tilde P$, $\tilde M\times\tilde P$, respectively.
- **Algorithm 1 (p. 8, lines 14–22).** Use $\hat x_k=\Psi^{-1}(\Psi(x_k))$ with the decoder of Section 3.2. For each complete $S$-step window within a trajectory, include (28) at its start and evaluate (30) and (31) once.
- **Algorithm 2 (p. 12).** In (43), retain $\min\gamma$, replace both strict matrix inequalities by non-strict ones and impose $Q_1\succeq\varepsilon_0 I$ and $\gamma\ge\varepsilon_0$ for fixed $\varepsilon_0>0$.

  For online closed-loop control, add a warmup phase and a fallback rule to line 6. During warmup (possibly zero steps), use $Q$ as the terminal weight in (33). Then solve the LMI problem (43) at each step. For an accepted feasible design, set $\tilde P_k=\gamma Q_1^{-1}$. If the solve fails or the design is rejected, fall back to $Q$ for that step and retry (43) at the next step. Continue online identification throughout.

  Store the sums in lines 9 and 11 as $\mathscr G(k)$ and $\mathscr A(k)$, respectively. Move line 6 after line 12.

**Theorem 3 and Section 6.** For the unregularized update (37), require full row rank of $\tilde\Theta_k$ in Assumption 4. With $\mathscr G(0)=0$, $\mathscr A(0)=0$, $P(0)=\delta I$, $\bar Q(0)=\bar\delta I$ and $\delta,\bar\delta>0$, (38) and (40) minimize the respective sums of squared errors with penalties $\delta^{-1}\|K_{\rm ext}\|_F^2$ and $\bar\delta^{-1}\|C\|_F^2$. The online estimates start at $K_{\rm ext}(0)=0$ and $C(0)=0$. With $\beta$ from (37), successive estimates in (38) satisfy

$$
\|K_{\rm ext}(k+1)-K_{\rm ext}(k)\|_F^2
=\frac{\|\Psi(y_k)-K_{\rm ext}(k)\tilde\Psi(x_k)\|^2}{\beta}
\operatorname{tr}\big(P(k)-P(k+1)\big).
$$

Since $\beta\ge1$, telescoping gives square-summable increments for bounded residuals. The same argument applies to (40).

**Assumption 3 and (33).** For fixed $x_r$ use $\tilde x_k=\Psi(x_k)-\Psi(x_r)$ and $\tilde u_k=u_k-u_r$. Full column rank of $B(k)$ ensures at most one admissible solution to $B(k)u_r=(I-A(k))\Psi(x_r)$. For a nonzero equilibrium residual, use the affine predictor in (33) in place of the equilibrium equality. In Section 4.2,

$$
\begin{aligned}
\tilde x_{k+1}&=\tilde f(\tilde x_k,\tilde u_k)
=\Psi(f(x_k,u_k,\alpha_k))-\Psi(x_r)\\
&=A(k)\tilde x_k+B(k)\tilde u_k+\xi_k,\\
\xi_k&=\Psi(x_{k+1})-K_{\rm ext}(k)\tilde\Psi(x_k)
       +(A(k)-I)\Psi(x_r)+B(k)u_r .
\end{aligned}
$$

**Lemma 2 and Assumption 6.** Start the contradiction with $\tilde x^*_{N_p|k}\notin\Omega$ and $\tilde x^*_{i|k}\in\Omega$ for some $i<N_p$. Require $\ell\ge d>0$ outside $\Omega$.

**Lemma 3.** Cite Lemma 2 in place of Lemma 1. In $\Gamma_{N_p}$, take $\tilde u=\tilde u^*_{0|k}$. Shift the optimal sequence and append an admissible input satisfying (41) at the terminal state. For the fixed nominal model this gives $J^*_{N_p}(\tilde x_{k+1})\le J^*_{N_p}(\tilde x_k)-\ell(\tilde x_k,\tilde u^*_{0|k})$.

**Theorem 4.** For the fixed nominal model set $\Omega=\Xi$ and $\beta=\gamma$. Require admissible feedback on $\Xi$ and a decrease in (42) at least equal to the positive definite stage cost. For $\lambda\ge1$,

$$
\Xi\subseteq\Upsilon_{N_p}(\lambda)
=\{\tilde x:J^*_{N_p,\lambda}(\tilde x)\le N_p d+\lambda\gamma\}
\subseteq\Upsilon_{N_p}(\lambda+\Delta\lambda),\qquad\Delta\lambda\ge0.
$$

The feedback sequence gives the first inclusion. Since $\lambda\ge1$, the terminal decrease condition also holds for $\lambda V_f$ on $\Omega$. For the second inclusion, if $\tilde x^*_{N_p|k}\notin\Omega$, Lemma 2 places all $N_p$ preceding states outside $\Omega$, giving $J^*_{N_p,\lambda}>N_p d+\lambda\gamma$, a contradiction. Thus $V_f(\tilde x^*_{N_p|k})\le\gamma$, so reusing the optimum costs at most $\Delta\lambda\,\gamma$ more.

Furthermore, we present more rigorous proofs of Theorems 5 and 6 under the conditions stated below.

**Theorem 5.** Assume (43) is initially feasible. At each $k$ for which (43) is feasible, let $(\tilde P_k,\tilde F,\gamma)$ be the selected feasible design. At all such steps, require Assumption 8 and the conditions below on model updates and constraint margins to hold uniformly along admissible trajectories.

Restrict (33) to input bounds. In (43) take $\tilde Q\succ0$, $\tilde R\succeq0$ and $\tilde S_{jj}\le b_j^2$, where $b_j=\min\{u_{j,\max}-u_{r,j},u_{r,j}-u_{j,\min}\}>0$. These bounds, the lower bounds in Algorithm 2, $Q_1\preceq\gamma\tilde Q^{-1}$ and $\tilde YQ_1^{-1}\tilde Y^T\preceq\tilde S$ make feasible sublevel sets compact, so (43) attains its minimum.

On p. 13 use $\tilde x_k\in\Xi_k=\{z:\|z\|_{\tilde P_k}^2\le\gamma\}$. For the homogeneous model, (42) makes $\Xi_k$ invariant under the admissible feedback $\tilde F$. With terminal weight $\tilde P_k$, $\tilde Q\succeq Q$ and $\tilde R\succeq R$, summing (42) along this feedback and using optimality gives

$$
\|\tilde x^*_{N_p|k}\|_{\tilde P_k}^2\le J^*_{N_p}(k,\tilde x_k)
\le\|\tilde x_k\|_{\tilde P_k}^2\le\gamma .
$$

Set $M=A+B\tilde F$ and $M_+=A_++B_+\tilde F$, with $+$ denoting $k+1$. Apply Assumption 8 uniformly along admissible trajectories, evaluating $\xi_k$ at $\tilde F\tilde x_k$. By (42) and the estimate on p. 13,

$$
\|\tilde f(\tilde x_k,\tilde F\tilde x_k)\|_{\tilde P_k}^2
\le\|M\tilde x_k\|_{\tilde P_k}^2+\tilde\mu\|\xi_k\|=:a_k\le\gamma .
$$

Assume the update satisfies

$$
M_+^T\tilde P_kM_+-M^T\tilde P_kM
\preceq\theta(\tilde P_k-M^T\tilde P_kM),\qquad 0\le\theta<1 .
$$

Then (42) gives $M_+^T\tilde P_kM_+\prec\tilde P_k$, so $M_+$ is Schur stable. For fixed $H\succeq0$ take the unique $\widehat P\succ0$ satisfying

$$
\widehat P-M_+^T\widehat P M_+=\tilde Q_++\tilde F^T\tilde R_+\tilde F+H .
$$

Choose $\kappa_k$ with $\widehat P\preceq\kappa_k\tilde P_k$. Assume $\tilde f(\tilde x_k,\cdot)$ is $L_{u,k}$-Lipschitz from $\|\cdot\|_2$ to $\|\cdot\|_{\widehat P}$ between $\tilde F\tilde x_k$ and the applied $\tilde u_k$. By the triangle inequality,

$$
\|\tilde x_{k+1}\|_{\widehat P}
\le\sqrt{\kappa_k a_k}+L_{u,k}\|\tilde u_k-\tilde F\tilde x_k\|=:r_k .
$$

In place of the quadratic comparison on p. 13, require

$$
\begin{gathered}
\widehat\gamma:=\max\{r_k^2,\varepsilon_0,\varepsilon_0\lambda_{\max}(\widehat P)\}\\
\le\min\left\{
\min_j\frac{b_{j,+}^2}{(\tilde F\widehat P^{-1}\tilde F^T)_{jj}},
\frac{x_{\max,+}^2}{\lambda_{\max}(C_+M_+\widehat P^{-1}M_+^TC_+^T)}
\right\}.
\end{gathered}
$$

Omit the output term if unused and take any ratio with zero denominator as $+\infty$. (With input constraints only, if $\rho(A_+)<1$ as in Assumption 7, setting $\tilde F^c=0$ in the Lyapunov equation above yields a feasible point of (43) for sufficiently large $\gamma^c$, whereas for $\rho(A_+)\ge1$ we use the bound above.)

By Schur complements, (43) is feasible at $k+1$ with

$$
\tilde P_{k+1}^c=\widehat P,\quad Q_1^c=\widehat\gamma\,\widehat P^{-1},\quad
\tilde Y^c=\tilde FQ_1^c,\quad \tilde S^c=\tilde FQ_1^c\tilde F^T .
$$

By (42) and the input block of (43), $\tilde u^c_{i|k+1}=\tilde F M_+^i\tilde x_{k+1}$, $0\le i<N_p$, is feasible for (33) even with affine prediction. Recursive feasibility of (33) and (43) thus follows by induction.

**Theorem 6.** Let $V(j,\tilde x)=J^*_{N_p}(j,\tilde x)$ be the nominal unconstrained value of (33) with data and accepted terminal weight fixed at $j$. In deviation coordinates remove only affine offsets, retaining the current tracking cost. Assume bounded data, fixed horizon $N_p$ and weights $Q\succeq0$, $R\succ0$, locally feasible nominal and actual unconstrained minimizers and uniform positive definite quadratic bounds on $V$.

For comparison only, reoptimize the tail of the shifted sequence (p. 14) from $\tilde x^*_{1|k}$ using the nominal cost at $k$. Assume the resulting $\tilde U(k+1)$ is admissible at both steps. Uniformly over locally attainable errors and admissible data, require

$$
D_k:=V(k,\tilde x_k)-J_{N_p}(k,\tilde x^*_{1|k},\tilde U(k+1))
\ge cV(k,\tilde x_k),\quad 0<c\le1.
$$

With terminal weight $\tilde P_k$, lifted stage weight $0\prec Q\preceq\tilde Q$ and $R\preceq\tilde R$, (42) gives $D_k\ge\|\tilde x_k\|_Q^2+\|\tilde u^*_{0|k}\|_R^2$, which suffices by the quadratic upper bound on $V$. For projected weights require $D_k\ge cV$ after projection.

Let $\bar\xi_k$ collect the prediction error at the applied input, the equilibrium residual, $A_+-A$, $B_+-B$, $C_+-C$, $\tilde P_{k+1}-\tilde P_k$ and, for output costs, $C(k)\Psi(x_r)-x_r$. At $k$ the nominal and actual costs share a uniformly positive definite Hessian. Their linear terms differ by $O(\|\bar\xi_k\|)$, so

$$
\tilde x_{k+1}-\tilde x^*_{1|k}
=\xi_k+B(k)(\tilde u_k-\tilde u^*_{0|k})=O(\|\bar\xi_k\|).
$$

Under the same $\tilde U(k+1)$, the predicted states and effective weights change by $O(\|\bar\xi_k\|)$ over the fixed horizon. Expanding the costs, including cross terms, and using optimality gives

$$
V(k+1,\tilde x_{k+1})-V(k,\tilde x_k)
\le -cV(k,\tilde x_k)+\sigma(\|\bar\xi_k\|),
$$

where $\sigma(s)=L_1s+L_2s^2$, $L_1,L_2>0$. Definition 2 with $\beta_3=c\beta_1$ gives local ISS with respect to $\bar\xi_k$ on the invariant region below.

**Supplementary note: Theoretical justification for warmup and fallback.** Assume a well-defined closed loop. Bounded inputs, models and prediction errors give bounded tracking errors on finite intervals. In either mode let $W_k$ be the value of (33) at the actual state with terminal weight $Q$.

Fix $0<r<h$. Take $k_0$ after the identification transient. Let $T$ be the first $k\ge k_0$ with an accepted design and $V(k,\tilde x_k)\le r^2$ ($T=\infty$ if none). For some integer $M\ge1$ assume

$$
\min_{1\le i\le M}W_{k+i}\le W_k-\varepsilon,\qquad
\varepsilon>0,\quad k_0\le k,\quad k+M<T .
$$

Restarting at each minimizing index forces $T<\infty$ since $W_k\ge0$.

For $k\ge T$ with an accepted design and $V(k,\tilde x_k)\le h^2$, require the hypotheses of Theorem 5 independently of the next solve. Then (43) is feasible at $k+1$. Assume the solver returns an accepted design in this case.

Eliminating the inputs in the nominal unconstrained problem gives $V(j,z)=z^TS_jz$ with $S_j\succeq0$. Assume the hypotheses of Theorem 6 and the following bound hold uniformly for these transitions.

$$
\|\tilde x^*_{1|k}\|_{S_{k+1}}
+\|\tilde x_{k+1}-\tilde x^*_{1|k}\|_{S_{k+1}}\le h .
$$

The triangle inequality gives $V(k+1,\tilde x_{k+1})\le h^2$. Since $V(T,\tilde x_T)\le r^2<h^2$, induction excludes further fallback. Theorem 6 gives local ISS with respect to $\bar\xi_k$.

The archived Python scripts `duffing.py` and `vanderpol.py` penalize the inputs and the tracking errors at all prediction steps, including the last. See the [fixed-model result](./archive/Launcher/Q_Mode_Remark.md) for zero terminal cost. The table gives the current Python defaults, with $\tilde R=R$.

| System | Warmup steps | $\tilde Q$ in (43) | Accepted terminal weight in (33) |
|---|---:|---|---|
| Duffing | 99 | $C(k)^TQC(k)+100I_8$ | $C(k)\tilde P_k C(k)^T$ |
| Van der Pol | 0 | $150I_8$ | $\tilde P_k$ |
| Cascaded tanks | 0 | $\operatorname{diag}(20I_{N_K},0)$ | Projection onto the downstream level |

- **Table 2.** Label the Duffing decoder $D_L$. For the tanks the [encoder](./archive/Launcher/Tank/Encoder_Tank.m) and [weights](./archive/Launcher/Tank/Weights/Tank_New.mat) give $N_K=10$ with layers $2,100,100,10$ and decoder layers $10,100,100,2$.
- **Section 5.1.** In (44) use $c(0)=1$. At zero input the origin is a saddle in both regimes. The locally asymptotically stable equilibria are $(\pm1,0)$ before the switch and $(\pm2,0)$ afterwards.
- **Section 5.2.** Use $\|\Psi(x_{N_p|k})-\Psi(x_r)\|_{\tilde P_k}^2$ with the lifted prediction from (33).
- **Section 5.3.** Both tank variants estimate the lifted reference from the downstream setpoint and use the second row of $C(k)$ padded with a zero for projection. The sole aim of this experiment is to assess how well the downstream level tracks its setpoint when the input penalty applies only to $\Delta u_k=u_k-u_{k-1}$. Theorems 5 and 6 concern fixed $x_r$ and the penalty on $u_k-u_r$.

**RBF KMPC (Section 5.2, Fig. 6(a) and Table 6).** For $x_0=(-2,-2)$ and $y_r=1$, we corrected errors in the [original simulation code](https://github.com/MichaelMillerCSU/Koopman-online-updated-MPC/blob/6147fd5a79dd298e53a8e4cc51df10e992c44ed5/archive/vanderpol_RBF.py).

We repeated the simulation with a reconstructed eight-dimensional thin-plate spline RBF model. We used (45) throughout, switched parameters after 100 steps and imposed $|u_k|\le6$. The absolute tracking error at $50$ s was **0.1383**, replacing the published value of **0.0566**.

**Conventional MPC (Section 5.2, Figs. 6(a) and 6(b), Tables 3 and 6).** We corrected errors in the original simulation code and repeated both simulations. The $50$ s absolute tracking error for Fig. 6(a) is corrected from **0.0934** to **0.1177**. For Fig. 6(b), it remains **0.1177**.

**Fig. 6(b).** From the archived trajectories, we obtained $50$ s absolute tracking errors of 0.006563 for Irregular-KMAE KMPC and 0.007414 for Irregular-KMAE-Adaptive KMPC (Table 3), and 0.099867 for MF-Adaptive KMPC (Table 6).

**Comparison with the proposed method.** In both the original and corrected simulations, RBF KMPC in Fig. 6(a) and conventional MPC in Figs. 6(a) and 6(b) had larger absolute tracking errors at $50$ s than the proposed KMAE-Adaptive KMPC. The same holds for the mean absolute tracking error over the 1,000 samples from $0.05$ s to $50$ s. The original conclusion for these comparisons is unchanged.

We sincerely apologize to our readers for these errors and for any confusion they may have caused.
