clc
clear
close all
%% Plant dynamics

f_u =  @(t,x,u)([ 2*x(2,:) ; 2.0*x(2, :) - 10.0*x(1, :).^2.*x(2, :) - 0.8*x(1, :) + u] );

n = 2;
m = 1;

%% Discretization

deltaT = 0.05;
k1 = @(t,x,u) (  f_u(t,x,u) );
k2 = @(t,x,u) ( f_u(t,x + k1(t,x,u)*deltaT/2,u) );
k3 = @(t,x,u) ( f_u(t,x + k2(t,x,u)*deltaT/2,u) );
k4 = @(t,x,u) ( f_u(t,x + k1(t,x,u)*deltaT,u) );
f_ud = @(t,x,u) ( x + (deltaT/6) * ( k1(t,x,u) + 2*k2(t,x,u) + 2*k3(t,x,u) + k4(t,x,u)  )   );

%% Training data
tic
disp('Starting data collection')
Nsim = 100;
Ntraj = 100;

Ubig = 4*rand([Nsim Ntraj]) - 2;

Xcurrent = (rand(n,Ntraj)*4 - 2);

X = []; Y = []; U = [];
Xlift = []; Ylift = [];
for i = 1:Nsim
    Xnext = f_ud(0,Xcurrent,Ubig(i,:));
    X = [X Xcurrent];
    Y = [Y Xnext];
    U = [U Ubig(i,:)];
    Xcurrent = Xnext;
end
fprintf('Data collection DONE, time = %1.2f s \n', toc);

%% Lifting function

basisFunction = 'rbf';
Nrbf = 8;
[idx, cent_temp] = kmeans(X', Nrbf);
cent = cent_temp';
rbf_type = 'thinplate'; 
liftFun = @(xx)( [ rbf(xx,cent,rbf_type)] );
Nlift = Nrbf;

liftFun = @(x) [Encoder_VDP(x)] - [ Encoder_VDP(zeros(2, 1))] ;
Nlift = 8 ;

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
C = eye(Nlift);

fprintf('Regression done, time = %1.2f s \n', toc);

nx = size(B, 1);
nu = size(B, 2);
Cy = eye(Nlift);
N = 10;
Q = 100 * eye(Nlift);
R = 0.0001;
Yr = liftFun([-1; 0]);
Q_bar = kron(eye(N), Q);
R_bar = kron(eye(N), R);
x0 = [1; 1];
Lift_xu = [liftFun(x0)];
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
Yr = kron(ones(N, 1), Yr);
p = size(Yr, 1);
H = (Compact_Form2)' * Q_bar * (Compact_Form2) + R_bar;
H = (H+H')/2;
f = 2 .* (Compact_Form1 * Lift_xu)' * Q_bar * Compact_Form2 - 2 .* Yr' * Q_bar * Compact_Form2;
[U0_Set, feval] = quadprog(2.*H, f, [], [], [], [], -6*ones(p, 1), 6*ones(p, 1));
U0 = U0_Set(1 : nu)

X_Collection = [];
U_Collection = [];
Steps = 1000;
total_t = 0;

for i = 1 : Steps
    %% Solve the MPC problem
    if mod(i, 1) == 0
        flag = 0;
        f = 2 .* (Compact_Form1 * Lift_xu)' * Q_bar * Compact_Form2 - 2 .* Yr' * Q_bar * Compact_Form2;
        [U0_Set, fval] = quadprog(2.*H, f, [], [], [], [], -6*ones(N, 1), 6*ones(N, 1));
        feval = fval + (Compact_Form1 * Lift_xu)' * Q_bar * (Compact_Form1 * Lift_xu)
    end
    
    U0 = U0_Set(flag * nu + 1 : flag * nu + nu);

    if i > 100
        f_u =  @(t,x,u)([ x(2,:) ; -3*x(2,:) - 10*x(1,:).^2.*x(2,:)-3.0*x(1,:)  + u] );
        k1 = @(t,x,u) (  f_u(t,x,u) );
        k2 = @(t,x,u) ( f_u(t,x + k1(t,x,u)*deltaT/2,u) );
        k3 = @(t,x,u) ( f_u(t,x + k2(t,x,u)*deltaT/2,u) );
        k4 = @(t,x,u) ( f_u(t,x + k1(t,x,u)*deltaT,u) );
        f_ud = @(t,x,u) ( x + (deltaT/6) * ( k1(t,x,u) + 2*k2(t,x,u) + 2*k3(t,x,u) + k4(t,x,u)  )   );
    end

    X = [X x0];
    Xlift = [Xlift [liftFun([x0])]];
    x = x0;
    x0 = f_ud(0, x0, U0)
    U = [U U0];
    Ylift = [Ylift [liftFun([x0])]];
    y = x0;
    U_Collection = [U_Collection U0];
    LIFTx = liftFun([x]);
    LIFTy = liftFun([y]);

tic
% Initialize the inverse Gram matrix.
    if i == 1 
        K_A = zeros(Nlift, Nlift + nu);
        invK_G = 0.00001 * eye(Nlift + nu);
        invK_G = pinv(invK_G);
        invK_G = invK_G - (invK_G * [LIFTx; U0] * [LIFTx; U0]'* invK_G) / (1 + [LIFTx; U0]' * invK_G * [LIFTx; U0]);
        K_A = K_A + [LIFTy] * [LIFTx; U0]';
    else
        invK_G = invK_G - (invK_G * [LIFTx; U0] * [LIFTx; U0]'* invK_G) / (1 + [LIFTx; U0]' * invK_G * [LIFTx; U0]);
        K_A = K_A + [LIFTy] * [LIFTx; U0]';
    end
    Kext = K_A * invK_G;
    A = Kext(:, 1:Nlift);
    B = Kext(:, Nlift + 1:end);
    Q_Lift = Q;

t2 = toc;
    total_t = t2 + total_t;

    gamma = sdpvar(1, 1);
    X_1 = sdpvar(m, m);
    Q_1 = sdpvar(Nlift, Nlift);
    Y_1 = sdpvar(m, Nlift);
    LMI1 = [1 (liftFun(x0 - [1; 0]))';
                liftFun(x0 - [1; 0]) Q_1];

    LMI2 = [(1.0) * Q_1                       (     (   A  )  * Q_1 +  B * Y_1)'    (sqrt(Q_Lift)*Q_1)'       (sqrt(R)*Y_1)'
            (  A   )  *  Q_1 + B * Y_1          Q_1                    zeros(Nlift, Nlift)       zeros(Nlift, m);
            sqrt(Q_Lift)*Q_1              zeros(Nlift, Nlift)        (gamma) * eye(Nlift, Nlift) zeros(Nlift, m);
            sqrt(R)*Y_1               zeros(m, Nlift)        zeros(m, Nlift)       (gamma) * eye(m, m)];
    
    LMI0 = [X_1  Y_1;
            Y_1' Q_1];

    ZEROS = 0;
    Constraints = [
                            LMI1 >= 0;
                            LMI2 >= ZEROS; 
                            Q_1 >= ZEROS];

    Objective = gamma;

    sol  = solvesdp(Constraints)
    if sol.problem ~= 0
        
    end
    Y_1 = double(Y_1)
    Q_1 = double(Q_1)
    
    K = Y_1 / Q_1
        
    Gamma = double(gamma)
    P = Gamma * inv(Q_1)

    Q_bar(end - Nlift + 1 : end, end - Nlift + 1 : end) = P;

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
    Lift_xu = liftFun(x0);
    X_Collection = [X_Collection x0];
end

total_t
figure 
plot(X_Collection(1, :),'LineStyle','-','LineWidth',2.0)
figure 
plot(U_Collection(1, :),'LineStyle','-','LineWidth',2.0)
