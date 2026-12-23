# Local Exponential Stability of MPC in Q Mode

Let $e$ be the tracking error and $v=u-u_r$ the input deviation. For a fixed nominal model with the reference at equilibrium, $e^+=Ae+Bv$. Define $q(e)=e^\top Qe$ and $\ell(e,v)=q(e)+v^\top Rv$, with $Q,R\succ0$ and $N\ge3$.

Q mode weights the predicted states $e_1,\ldots,e_N$ by $Q$. Adding the constant $q(e_0)$ to its objective gives the same optimizer and the analysis value

$$
V_N(e)=\min_{\mathbf v}\left[\sum_{j=0}^{N-1}\ell(e_j,v_j)+\phi(e_N)\right],
\qquad \phi(e_N)=q(e_N).
$$

For an MPC formulation with zero terminal weight and stage costs $\ell(e_j,v_j)$, use $\phi=0$. The QP enforces the input bounds at each prediction step and has no terminal set constraint.

The auxiliary LMI for the input-deviation formulation gives a certificate $P\succ0$, a gain $K$, and an ellipsoid level $\gamma>0$. Write $W(e)=e^\top Pe$, $F=A+BK$, and $h=\min(u_{\max}-u_r,u_r-u_{\min})>0$. Under $v=Ke$, the applied input is $u=u_r+Ke$. In the original coordinates, the certificate gives

$$
\begin{aligned}
P-F^\top PF &\succeq Q+K^\top RK
&&\text{(decay)},\\
W(e_{\mathrm{cert}})&\le\gamma
&&\text{(inclusion of the current error)},\\
\gamma K P^{-1}K^\top&\le h^2
&&\text{(input bounds throughout the ellipsoid)}.
\end{aligned}
\tag{1}
$$

The first line assumes the LMI stage cost dominates the MPC stage cost. The last line uses the scalar input bounds in the code. The certificate is used in the proof, and the QP retains its Q-mode objective.

By (1), $\mathcal E_\gamma=\{e:W(e)\le\gamma\}$ is positively invariant under $v=Ke$, and this feedback satisfies the input bounds throughout the set. The decrease $W(Fe)-W(e)\le-\ell(e,Ke)$ and the bound $\phi(e)\le W(e)$ give $V_m(e)\le W(e)$ for every horizon length $m\ge1$ and $e\in\mathcal E_\gamma$. Choose $\beta\ge1$ such that $P\preceq\beta Q$, so

$$
V_m(e)\le W(e)\le\beta q(e).
\tag{2}
$$

Consider a state with $V_N(e_k)\le\gamma/\beta$. Along its optimal prediction, write $\ell_j=\ell(e_j^\star,v_j^\star)$ and $S_j=\sum_{i=j}^{N-1}\ell_i+\phi(e_N^\star)$. For $j<N$, the bound $W(e_j^\star)\le\beta\ell_j\le\gamma$ puts each of these predicted states in $\mathcal E_\gamma$. By optimality of the remaining sequence, $S_j=V_{N-j}(e_j^\star)\le\beta\ell_j$. Hence

$$
S_{j+1}=S_j-\ell_j\le(1-1/\beta)S_j,
\qquad
S_1\le(\beta-1)\ell_0.
$$

It follows that $S_{N-1}\le(1-1/\beta)^{N-2}(\beta-1)\ell_0$.

For an exact fixed model, applying $v_0^\star$ gives $e_{k+1}=e_1^\star$. Use the LMI-certified feedback $v=Ke$ to fill positions $N-1$ and $N$ of the next candidate sequence, counting from one. With $y=e_{N-1}^\star$, this gives

$$
\mathbf v^{\mathrm{cand}}
=\bigl(v_1^\star,\ldots,v_{N-2}^\star,\ 
\underbrace{Ky}_{N-1},\ 
\underbrace{KFy}_{N}\bigr).
$$

The retained inputs are feasible from $e_1^\star$. Since $y\in\mathcal E_\gamma$, the LMI certificate guarantees that both feedback inputs satisfy the bounds. Their total cost $C_K$, including the terminal term, satisfies $C_K\le W(y)\le\beta S_{N-1}$. Thus the next optimal value is at most the cost $J_N^{\mathrm{cand}}(e_{k+1})$ of this feasible sequence. The retained stages cancel, giving

$$
\begin{aligned}
V_N(e_k)-V_N(e_{k+1})
&\ge V_N(e_k)-J_N^{\mathrm{cand}}(e_{k+1})\\
&=\ell_0+S_{N-1}-C_K\\
&\ge\ell_0+S_{N-1}-\beta S_{N-1}\\
&\ge\alpha_N\ell_0,\qquad
\alpha_N=1-(\beta-1)^2(1-1/\beta)^{N-2}.
\end{aligned}
\tag{3}
$$

If $\alpha_N>0$, the sublevel set $V_N(e)\le\gamma/\beta$ is invariant. Since $q(e_k)\le V_N(e_k)\le\beta q(e_k)\le\beta\ell_0$, the value contracts by a factor at most $1-\alpha_N/\beta$. This proves local exponential stability of the nominal MPC closed loop. A sufficient initial condition is $W(e_0)\le\gamma/\beta$.

Let $\hat e_{1|k}^\star$ be the one-step prediction from the model at time $k$, and let $e_{k+1}$ be the actual successor. Assume a common reference point and uniform constants $\gamma,\beta$ across the allowed models. If the combined change in the value due to the model update and prediction error satisfies

$$
\Delta_k:=V_N^{k+1}(e_{k+1})-V_N^k(\hat e_{1|k}^\star)
\le\eta\,\ell_0,\qquad 0\le\eta<\alpha_N,
$$

then (3) still gives a decrease of at least $(\alpha_N-\eta)\ell_0$. With uniform quadratic bounds on $V_N^k$, this yields local exponential stability of the online MPC closed loop.

Under the assumptions above, the closed loop is locally exponentially stable for any $N\ge3 $ provided the combined effect of model updates and prediction errors satisfies $\Delta_k\le\eta\ell_0$ with $0\le\eta<\alpha_N$.
