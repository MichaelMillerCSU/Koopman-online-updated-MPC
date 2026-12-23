clc
clear
close all
rng(55)
%% Plant dynamics

f_ud =  @(t,x,u)([ x(1,:) - 0.5 * sqrt(x(1,:)) + 0.4 .* u ; ...
                   x(2,:) + 0.2 * sqrt(x(1,:)) - 0.3 * sqrt(x(2,:)) ] );

n = 2;
m = 1;

%% Training data
tic
disp('Starting data collection')
Nsim = 100;
Ntraj = 100;

Ubig = 10 * rand([Nsim Ntraj]) - 5;

Xcurrent = ( 4 * rand(n,Ntraj) - 2 );
Xcurrent(find(Xcurrent < 0)) = 0;
X = []; Y = []; U = [];
Xlift = []; Ylift = [];
for i = 1:Nsim
    Xnext = f_ud(0,Xcurrent,Ubig(i,:));
    Xnext(find(Xnext< 0) ) = 0;
    X = [X Xcurrent];
    Y = [Y Xnext];
    U = [U Ubig(i,:)];
    Xcurrent = Xnext;
end
fprintf('Data collection DONE, time = %1.2f s \n', toc);

%% Lifting function

basisFunction = 'rbf';
Nrbf = 10;
cent = rand(n,Nrbf);
rbf_type = 'thinplate';
liftFun = @(xx)( [  rbf(xx,cent,rbf_type)] );
Nlift = Nrbf ;

liftFun = @(xx) Encoder_Tank(xx);
Nlift = size(liftFun(zeros(n, 1)), 1);

%% Lift the training data

for i = 1 : size(X, 2)
    Xlift = [Xlift liftFun(X(:, i))];
    Ylift = [Ylift liftFun(Y(:, i))];
end

%% Fit the predictor

disp('Starting REGRESSION')
tic
W = [Ylift ; X];
V = [Xlift; U];
VVt = V*V';
WVt = W*V';
M = WVt * pinv(VVt);  % Block fit for [A B] and C.
A = M(1:Nlift,1:Nlift);
B = M(1:Nlift,Nlift+1:end);
C = M(Nlift+1:end,1:Nlift);

fprintf('Regression done, time = %1.2f s \n', toc);

nx = size(B, 1);
nu = size(B, 2);

x0 = [0;0];
U0 = 0;
x = x0;
x_plus = f_ud(0, x0, 0.1);
y = x_plus;
U0 = 0.1;
K_A = zeros(Nlift, Nlift + 1);

Lift_xu = [liftFun(x0)];
invK_G = 0.00001 * eye(Nlift + 1);
invK_G = pinv(invK_G);
invK_G = invK_G - (invK_G * [liftFun([x]); U0] * [liftFun([x]); U0]'* invK_G) / (1 + [liftFun([x]); U0]' * invK_G * [liftFun([x]); U0]);
K_A = K_A + [liftFun([y])] * [liftFun([x]); U0]';

K_ext =K_A * invK_G;
A = K_ext(1 : Nlift, 1 : Nlift);
B = K_ext(1 : Nlift, Nlift + 1 : end);
C = (x0 * Lift_xu') ;

A = [A B; zeros(nu, Nlift) eye(nu, nu)];
B = [B; eye(nu, nu)];
C = C * [eye(Nlift, Nlift) zeros(Nlift, nu)];
Cy = [0 1];

N = 20;
Q = 10 * eye(1);
R = 0.001;
Yr = [1];
Q_bar = kron(eye(N), Q);
R_bar = kron(eye(N), R);

Lift_xu = [liftFun(x0); U0];

Shift_Matrix = kron([zeros(1, N); [eye(N - 1) zeros(N - 1, 1)]], eye(nu));
Compact_Form1 = [];
for i = 1 : N
    Compact_Form1 = [Compact_Form1; Cy * C * A^i];
end
Compact_Form2 = [];
for i = 1 : N
    vector_Temp = [];
    for j = 1 : N
        vector_Temp = [Cy * C * A^(j - 1)*B  vector_Temp];
    end
    Compact_Form2 = [vector_Temp * Shift_Matrix^(i - 1); Compact_Form2];
end
for i = 1 : N - 1
    Yr = [Yr; 1.0 ];
end

umin = -8;
umax = +8;

p = size(Yr, 1);
H = (Compact_Form2)' * Q_bar * (Compact_Form2) + R_bar;
H = (H+H')/2;
T = kron(tril(ones(N)), eye(nu));
U_previous = kron(ones(N,1), U0);

A_cons = [T; -T];
b_cons = [ umax*ones(N*nu,1) - U_previous;
          -umin*ones(N*nu,1) + U_previous];
f = 2 .* (Compact_Form1 * Lift_xu)' * Q_bar * Compact_Form2 - 2 .* Yr' * Q_bar * Compact_Form2;
[U0_Set, feval] = quadprog(2.*H, f, A_cons, b_cons, [], [], -0.5*ones(p, 1), 0.5*ones(p, 1));

X_Collection = [];
U_Collection = [];
Steps = 3000;
Ref_Plot = [];

for i = 1 : Steps
    tic
    %% Solve the MPC problem
    Yr = [];
    for t = i : i + N - 1
        Yr = [Yr; 1 ];
    end

    Ref_Plot = [Ref_Plot; Yr(1)];
    if mod(i, 1) == 0
        flag = 0;
        T = kron(tril(ones(N)), eye(nu));
        U_previous = kron(ones(N,1), U0);

        A_cons = [T; -T];
        b_cons = [ umax*ones(N*nu,1) - U_previous;
                  -umin*ones(N*nu,1) + U_previous];

        f = 2 .* (Compact_Form1 * Lift_xu)' * Q_bar * Compact_Form2 - 2 .* Yr' * Q_bar * Compact_Form2;
        [U0_Set, fval] = quadprog(2.*H, f,  A_cons, b_cons, [], [], -0.5*ones(p, 1), 0.5*ones(p, 1));
        feval = fval + (Compact_Form1 * Lift_xu)' * Q_bar * (Compact_Form1 * Lift_xu)
    end

    U0 = U0 + U0_Set(flag * nu + 1 : flag * nu + nu)
    if i > 100
        f_ud =  @(t,x,u)([ x(1,:) - 0.53 * sqrt(x(1,:)) + 0.3 .* u ; ...
                           x(2,:) + 0.1 * sqrt(x(1,:)) - 0.35 * sqrt(x(2,:)) ] );
    end

%% State measurements
    Xlift = [Xlift [liftFun([x0])]];
    X_Collection = [X_Collection x0];

    x = x0;
    X = [X x0];
    x0 = f_ud(0, x0, U0)
    x0(find(x0 < 0)) = 0;
    U = [U U0];
    Ylift = [Ylift [liftFun([x0])]];
    y = x0;
    U_Collection = [U_Collection U0];

%% Online RLS update
    if i == 1
        K_A = zeros(Nlift, Nlift + nu);
        invK_G = 1e4 * eye(Nlift + nu);
        invK_G = invK_G - (invK_G * [liftFun([x]); U0] * [liftFun([x]); U0]'* invK_G) / (1 + [liftFun([x]); U0]' * invK_G * [liftFun([x]); U0]);
        K_A = K_A + [liftFun([y])] * [liftFun([x]); U0]';
    else
        invK_G = invK_G - (invK_G * [liftFun([x]); U0] * [liftFun([x]); U0]'* invK_G) / (1 + [liftFun([x]); U0]' * invK_G * [liftFun([x]); U0]);
        K_A = K_A + [liftFun([y])] * [liftFun([x]); U0]';
    end
    Kext = K_A * invK_G;
    A = Kext(:, 1:Nlift);
    B = Kext(:, Nlift + 1:end);

    if i == 1
        bar_X = zeros(n, Nlift);
        bar_Q = 10000 * eye(Nlift);
        bar_Q = bar_Q - (bar_Q * liftFun([x]) * liftFun([x])' * bar_Q) / (1 + liftFun([x])' * bar_Q * liftFun([x]));

    else
        bar_X = bar_X + x * liftFun([x])';
        bar_Q = bar_Q - (bar_Q * liftFun([x]) * liftFun([x])' * bar_Q) / (1 + liftFun([x])' * bar_Q * liftFun([x]));
    end
    C = bar_X * bar_Q;

    A = [A B; zeros(nu, Nlift) eye(nu, nu)];
    B = [B; eye(nu, nu)];
    C = C * [eye(Nlift, Nlift) zeros(Nlift, nu)];
    Cy = [0 1];

    Shift_Matrix = kron([zeros(1, N); [eye(N - 1) zeros(N - 1, 1)]], eye(nu));
    Compact_Form1 = [];
    for k = 1 : N
        Compact_Form1 = [Compact_Form1; Cy * C * A^k];
    end
    Compact_Form2 = [];
    for k = 1 : N
        vector_Temp = [];
        for j = 1 : N
            vector_Temp = [Cy * C * A^(j - 1)*B  vector_Temp];
        end
        Compact_Form2 = [vector_Temp * Shift_Matrix^(k - 1); Compact_Form2];
    end
    p = size(Yr, 1);
    H = (Compact_Form2)' * Q_bar * (Compact_Form2) + R_bar;
    H = (H+H')/2;
    f = 2 .* (Compact_Form1 * Lift_xu)' * Q_bar * Compact_Form2 - 2 .* Yr' * Q_bar * Compact_Form2;

    Lift_xu = [liftFun(x0); U0];
end

MSE = (X_Collection(2, :) - Ref_Plot') * (X_Collection(2, :) - Ref_Plot')' / Steps

figure('Renderer', 'painters')

plot(X_Collection(2, :),'LineStyle','-','LineWidth',3.0)
hold on
plot(Ref_Plot, 'LineStyle','--', 'Color', 'r', 'LineWidth', 2.0)

figure('Renderer', 'painters')

plot(U_Collection(1, :),'LineStyle','-','LineWidth',2.0)
