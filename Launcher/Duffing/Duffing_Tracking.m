clc
clear
close all

% Cost: weighted squares of C*z-x_r and Delta u.
Seed = 100;

rng(Seed,'twister')

n = 2;
m = 1;
Nlift = 8;

N = 10;
TrackPositionOnly = false; % true tracks x1; false tracks both x1 and x2.
if TrackPositionOnly
    Cy = [1 0];
else
    Cy = eye(n);
end
ny = size(Cy,1);
Qy = 100*eye(ny);
Q = Cy'*Qy*Cy;
R = 0.0001;
deltaT = 0.05;
Nsim = 100;
Ntraj = 100;
Nsteps = 1000;
EnablePlantSwitch = true; % false uses the initial plant throughout.
SwitchStep = 100;

x0 = [-2;-2];
reference = [1;0];
% x0 = [-1;-1];
% reference = [0.5;0];


U0 = 0;
umin = -2;
umax = 2;

delta = 0.0001;      % RLS regularization for A and B.
TerminalMode = 'LmiOnline'; % 'Q': no LMI; 'LmiOnline': solve the online-model LMI.
TerminalWarmupSteps = 98; % Number of initial control steps using terminal Q.
UseQOnLmiRejection = true; % false keeps the last accepted P for the same fixed reference.
LmiStateWeight = 2000;
UpdateC = true;       % Keep the original online C update when true.
deltaC = 1e-2;        % RLS regularization for the output map C.

MakePlots = true;
SaveResults = true;
PrintEvery = 1;
CheckpointEvery = 0; % Set to 0 to disable intermediate checkpoints.
SdpVerbose = 0;
SdpTolerance = 1e-8;
PositiveMargin = 1e-7;
ResidualTolerance = 1e-6;


settings = struct('Seed',Seed,'N',N,'TrackPositionOnly',TrackPositionOnly, ...
    'Cy',Cy,'Qy',Qy,'Q',Q,'R',R,'deltaT',deltaT, ...
    'Nsim',Nsim,'Ntraj',Ntraj,'Nsteps',Nsteps, ...
    'EnablePlantSwitch',EnablePlantSwitch,'SwitchStep',SwitchStep, ...
    'x0',x0,'reference',reference,'U0',U0,'umin',umin,'umax',umax, ...
    'delta',delta,'deltaC',deltaC,'TerminalMode',TerminalMode, ...
    'TerminalWarmupSteps',TerminalWarmupSteps,'UseQOnLmiRejection',UseQOnLmiRejection, ...
    'LmiStateWeight',LmiStateWeight, ...
    'UpdateC',UpdateC, ...
    'MakePlots',MakePlots,'SaveResults',SaveResults,'PrintEvery',PrintEvery, ...
    'CheckpointEvery',CheckpointEvery,'SdpVerbose',SdpVerbose, ...
    'SdpTolerance',SdpTolerance,'PositiveMargin',PositiveMargin, ...
    'ResidualTolerance',ResidualTolerance,'InputCostMode','Increment','PredictionModel','Augmented');
validateTrackingSettings(settings);
UseLmi = strcmp(TerminalMode,'LmiOnline') && TerminalWarmupSteps<Nsteps;
assert(n==2 && m==1 && Nlift==8,'This Duffing experiment uses n=2, m=1 and the supplied 8-D encoder.');

root = fileparts(mfilename('fullpath'));
weightFile = findWeights(root,'duffing_weights.mat',{'Correct','Duffing','Revise_2'});
assert(isfile(weightFile),'Encoder weights not found: %s',weightFile);
if UseLmi
    assert(exist('sdpvar','file')~=0 && exist('optimize','file')~=0,'YALMIP is required.');
end
assert(exist('mosekopt','file')~=0,'MOSEK is required.');
na = Nlift+m;
weights = load(weightFile);
liftFun = @(x) localEncoder(x,weights);
plant = @(x,u,changed) plantStep(x,u,changed,deltaT);
lmiCfg = struct('LmiStateWeight',LmiStateWeight, ...
    'SdpTolerance',SdpTolerance,'PositiveMargin',PositiveMargin, ...
    'ResidualTolerance',ResidualTolerance,'SdpVerbose',SdpVerbose);

fprintf('Collecting offline data: %d steps x %d trajectories.\n',Nsim,Ntraj);
Ubig = 4*rand(Nsim,Ntraj)-2;
xCurrent = 4*rand(n,Ntraj)-2;
X = zeros(n,Nsim*Ntraj); Y = X;
U = zeros(m,Nsim*Ntraj);
for j = 1:Nsim
    xNext = plant(xCurrent,Ubig(j,:),false);
    columns = (j-1)*Ntraj+(1:Ntraj);
    X(:,columns) = xCurrent; Y(:,columns) = xNext;
    U(:,columns) = Ubig(j,:); xCurrent = xNext;
end
Xlift = liftFun(X); Ylift = liftFun(Y);
assert(size(Xlift,1)==Nlift,'This experiment requires the supplied 8-D encoder.');
V = [Xlift;U]; W = [Ylift;X];
M = (W*V')*pinv(V*V');
K = M(1:Nlift,:); Cbase = M(Nlift+1:end,1:Nlift);
[A,B,C] = augmentModel(K,Cbase);
x = x0; u = U0;
zr = liftFun(reference);

% Exactly the original online normal-equation initialization. In particular,
% offline K is used for the first control but is not an online regression prior.
K_A = zeros(Nlift,Nlift+m);
invK_G = eye(Nlift+m)/delta;
bar_X = zeros(n,Nlift); bar_Q = eye(Nlift)/deltaC;

results = struct('settings',settings,'weightFile',weightFile,'status','running', ...
    'completedSteps',0,'initialA',A,'initialB',B,'initialC',C, ...
    'sourceCode',fileread([mfilename('fullpath') '.m']), ...
    'LmiCertificateAppliesToMappedTerminalCost',false, ...
    'LmiEnabled',UseLmi,'LmiUsesCurrentOnlineAB',UseLmi, ...
    'LmiTiming','after online update when enabled', ...
    'LmiProblemMeaning','raw YALMIP diagnostics.problem; NaN if skipped or no solver return', ...
    'OnlineInitialization','original zero statistics; no offline regression prior');
results.X = nan(n,Nsteps+1); results.X(:,1) = x;
results.U = nan(m,Nsteps);
results.DeltaU = nan(m,Nsteps);
results.A = nan(na,na,Nsteps); results.B = nan(na,m,Nsteps);
results.C = nan(n,na,Nsteps);
results.ControlA = results.A; results.ControlB = results.B; results.ControlC = results.C;
results.P = nan(Nlift,Nlift,Nsteps); results.F = nan(m,Nlift,Nsteps);
results.ControlTerminalWeight = nan(n,n,Nsteps);
results.AcceptedTerminalWeight = nan(n,n,Nsteps);
results.LmiAttempted = false(1,Nsteps);
results.LmiProblem = nan(1,Nsteps);
results.LmiProblemIsZero = false(1,Nsteps);
results.LmiSolverReturned = false(1,Nsteps);
results.LmiAccepted = false(1,Nsteps);
results.LmiFallback = false(1,Nsteps);
results.ControlUsedFallback = false(1,Nsteps);
results.TerminalWeightSourceStep = nan(1,Nsteps);
results.LmiMinimumDecay = nan(1,Nsteps);
results.LmiSolveSeconds = nan(1,Nsteps);
results.LmiInfo = cell(1,Nsteps); results.QpInfo = cell(1,Nsteps);
results.QpTerminalRetry = false(1,Nsteps);
results.LiftPredictionError = nan(1,Nsteps);
results.StatePredictionError = nan(1,Nsteps);
results.UpdateNorm = nan(1,Nsteps);
results.RegressorInformationRcond = nan(1,Nsteps);
results.PlantChanged = false(1,Nsteps);
results.OnlineInverseGram = nan(Nlift+m,Nlift+m,Nsteps);
results.training = struct('X',X,'Y',Y,'U',U);
results.weights = weights;

folder = '';
if SaveResults
    parent = fullfile(root,'duffing_online_ab_lmi_augmented_runs');
    if ~isfolder(parent), mkdir(parent); end
    folder = tempname(parent); mkdir(folder);
    results.runDirectory = folder;
end

% Without warmup, LmiOnline solves an offline-model LMI for sample one.
skippedInfo = skippedLmiInfo(Nlift,TerminalMode);
if UseLmi && TerminalWarmupSteps==0
    [P,Qterminal,initialInfo] = tryTerminalLmi(K,Cy*Cbase,Qy,R, ...
        liftFun(x)-zr,zr,umin,umax,lmiCfg);
else
    P = nan(Nlift); Qterminal = Qy;
    initialInfo = skippedInfo;
end
results.initialLmi = initialInfo;
if initialInfo.accepted
    terminalSourceStep = 0;
else
    Qterminal = Qy; P = nan(Nlift);
    terminalSourceStep = -1;
end
lastAcceptedOutputTerminalWeight = Cy'*Qterminal*Cy;
lastLmiAccepted = initialInfo.accepted;
if initialInfo.attempted
    fprintf('Initial offline LMI: problem=%g, accepted=%d.\n',initialInfo.problem,initialInfo.accepted);
elseif strcmp(TerminalMode,'LmiOnline')
    fprintf('Using terminal Q for the first %d control steps.\n',min(TerminalWarmupSteps,Nsteps));
else
    fprintf('TerminalMode=Q: LMI solves disabled; online learning and MPC QP remain active.\n');
end
Yr = repmat(Cy*reference,N,1);
QbarStage = kron(eye(N),Qy);
terminalRows = ny*(N-1)+(1:ny);
Rbar = R*eye(N);

try
    for k = 1:Nsteps
        uPrevious = u;
        eta = [liftFun(x);uPrevious];
        [Fpred,Gpred] = predictionMatrices(A,B,Cy*C,N);
        Qbar = QbarStage;
        Qbar(terminalRows,terminalRows) = Qterminal;
        results.ControlA(:,:,k) = A; results.ControlB(:,:,k) = B;
        results.ControlC(:,:,k) = C;
        results.ControlTerminalWeight(:,:,k) = Cy'*Qterminal*Cy;
        results.ControlUsedFallback(k) = UseLmi && k>TerminalWarmupSteps && ~lastLmiAccepted;
        results.TerminalWeightSourceStep(k) = terminalSourceStep;
        try
            [deltaUPlan,qp] = solveTrackingQp(Fpred,Gpred,eta,Yr,Qbar,Rbar, ...
                uPrevious,umin,umax);
        catch qpException
            % A numerically difficult terminal weight must not silently end
            % the identification experiment. Retry the same MPC once with Q.
            Qbar = QbarStage;
            [deltaUPlan,qp] = solveTrackingQp(Fpred,Gpred,eta,Yr,Qbar,Rbar, ...
                uPrevious,umin,umax);
            qp.terminalRetryReason = qpException.message;
            results.QpTerminalRetry(k) = true;
            results.ControlUsedFallback(k) = true;
            results.ControlTerminalWeight(:,:,k) = Q;
            results.TerminalWeightSourceStep(k) = -1;
        end
        u = uPrevious+deltaUPlan(1);
        changed = EnablePlantSwitch && k>SwitchStep;
        xNext = plant(x,u,changed);
        assert(all(isfinite(xNext)),'DuffingOnlineLmi:Plant','Nonfinite plant state.');
        zx = liftFun(x); zy = liftFun(xNext); v = [zx;u];
        zPrediction = K*v;
        results.LiftPredictionError(k) = norm(zy-zPrediction);
        results.StatePredictionError(k) = norm(xNext-Cbase*zPrediction);

        % Original delta-initialized recursive least-squares A/B update.
        g = invK_G*v;
        invK_G = invK_G-(g*g')/(1+v'*g);
        invK_G = (invK_G+invK_G')/2;
        K_A = K_A+zy*v';
        Knew = K_A*invK_G;
        results.UpdateNorm(k) = norm(Knew-K,'fro');
        K = Knew;
        if UpdateC
            bar_X = bar_X+x*zx';
            gC = bar_Q*zx;
            bar_Q = bar_Q-(gC*gC')/(1+zx'*gC);
            bar_Q = (bar_Q+bar_Q')/2;
            Cbase = bar_X*bar_Q;
        end
        assert(all(isfinite(K(:))) && all(isfinite(Cbase(:))), ...
            'DuffingOnlineLmi:Identification','Nonfinite identified model.');
        [A,B,C] = augmentModel(K,Cbase);

        % Solve with the updated model for the next move, starting after warmup.
        if UseLmi && k>=TerminalWarmupSteps
            lmiClock = tic;
            [Pcandidate,Qcandidate,info] = tryTerminalLmi(K,Cy*Cbase,Qy,R, ...
                zy-zr,zr,umin,umax,lmiCfg);
            results.LmiSolveSeconds(k) = toc(lmiClock);
        else
            Pcandidate = nan(Nlift); Qcandidate = Qy;
            info = skippedInfo;
            results.LmiSolveSeconds(k) = 0;
        end
        if info.accepted
            P = Pcandidate; Qterminal = Qcandidate; terminalSourceStep = k;
            lastAcceptedOutputTerminalWeight = Cy'*Qterminal*Cy;
        elseif info.attempted && UseQOnLmiRejection
            Qterminal = Qy;
            terminalSourceStep = -1;
        end
        lastLmiAccepted = info.accepted;

        results.X(:,k+1) = xNext; results.U(:,k) = u;
        results.DeltaU(:,k) = deltaUPlan(1);

        results.A(:,:,k) = A; results.B(:,:,k) = B; results.C(:,:,k) = C;
        results.P(:,:,k) = Pcandidate; results.F(:,:,k) = info.F;
        results.AcceptedTerminalWeight(:,:,k) = Cy'*Qterminal*Cy;
        results.LmiAttempted(k) = info.attempted;
        results.LmiProblem(k) = info.problem;
        results.LmiProblemIsZero(k) = info.solverReturned && info.problem==0;
        results.LmiSolverReturned(k) = info.solverReturned;
        results.LmiAccepted(k) = info.accepted;
        results.LmiFallback(k) = info.attempted && ~info.accepted;
        results.LmiMinimumDecay(k) = info.minimumDecay;
        results.LmiInfo{k} = info; results.QpInfo{k} = qp;
        results.RegressorInformationRcond(k) = rcond(invK_G);
        results.OnlineInverseGram(:,:,k) = invK_G;
        results.PlantChanged(k) = changed;
        results.completedSteps = k;
        x = xNext;
        if k==1 || mod(k,PrintEvery)==0 || k==Nsteps
            if info.attempted
                fprintf('k=%4d  error=% .3e  u=% .6f  LMI problem=%g  problem==0:%d  accepted:%d\n', ...
                    k,x(1)-reference(1),u,info.problem,results.LmiProblemIsZero(k),info.accepted);
            else
                fprintf('k=%4d  error=% .3e  u=% .6f  LMI=%s\n', ...
                    k,x(1)-reference(1),u,info.message);
            end
        end
        if SaveResults && CheckpointEvery>0 && mod(k,CheckpointEvery)==0
            save(fullfile(folder,'checkpoint.mat'),'results','-v7.3');
        end
    end
    results.status = 'completed';
catch exception
    results.status = 'failed';
    results.failure = struct('identifier',exception.identifier,'message',exception.message, ...
        'A',A,'B',B,'C',C,'x',x,'input',u);
    fprintf('Stopped after %d steps: %s\n',results.completedSteps,exception.message);
end
results.finalA = A; results.finalB = B; results.finalC = C;
results.finalK_A = K_A; results.finalInvK_G = invK_G;
results.finalBarX = bar_X; results.finalBarQ = bar_Q;
results.lastAcceptedP = P;
results.lastAcceptedOutputTerminalWeight = lastAcceptedOutputTerminalWeight;
completed = results.completedSteps;
if completed>0
    kk = 1:completed;
    tail = max(1,completed-19):completed;
    changedMask = results.PlantChanged(kk);
    results.metrics = struct('CompletedSteps',completed, ...
        'LmiAttemptedCount',nnz(results.LmiAttempted(kk)), ...
        'LmiProblemZeroCount',nnz(results.LmiProblemIsZero(kk)), ...
        'LmiAcceptedCount',nnz(results.LmiAccepted(kk)), ...
        'LmiFallbackCount',nnz(results.LmiFallback(kk)), ...
        'FinalLmiProblem',results.LmiProblem(completed), ...
        'FinalLmiAccepted',results.LmiAccepted(completed), ...
        'FinalStateError',norm(x-reference), ...
        'FinalPositionError',abs(x(1)-reference(1)), ...
        'TailPositionRMSE',sqrt(mean((results.X(1,tail+1)-reference(1)).^2)), ...
        'BeforeSwitchProblemZero',nnz(results.LmiProblemIsZero(kk) & ~changedMask), ...
        'AfterSwitchProblemZero',nnz(results.LmiProblemIsZero(kk) & changedMask), ...
        'QpTerminalRetryCount',nnz(results.QpTerminalRetry(kk)));
    if UseLmi
        fprintf('\nLMI problem==0: %d/%d; accepted: %d/%d; final problem=%g.\n', ...
            results.metrics.LmiProblemZeroCount,results.metrics.LmiAttemptedCount, ...
            results.metrics.LmiAcceptedCount,results.metrics.LmiAttemptedCount,results.metrics.FinalLmiProblem);
    else
        fprintf('\n%d control/learning steps with terminal Q; LMI solve attempts=0.\n',completed);
    end
    disp(results.metrics);
end
if SaveResults
    save(fullfile(folder,'results.mat'),'results','-v7.3');
    if completed>0
        summary = table((1:completed)',((1:completed)*deltaT)', ...
            results.PlantChanged(1:completed)',results.LmiAttempted(1:completed)', ...
            results.LmiProblem(1:completed)', ...
            results.LmiProblemIsZero(1:completed)',results.LmiAccepted(1:completed)', ...
            results.LmiFallback(1:completed)',results.X(1,2:completed+1)', ...
            results.X(2,2:completed+1)',results.U(1:completed)', ...
            results.StatePredictionError(1:completed)',results.LmiMinimumDecay(1:completed)', ...
            results.LmiSolveSeconds(1:completed)', ...
            'VariableNames',{'Step','TimeSeconds','PlantChanged','LmiAttempted','LmiProblem', ...
            'LmiProblemIsZero','LmiAccepted','LmiFallback','X1','X2','U', ...
            'StatePredictionError','LmiMinimumDecay','LmiSolveSeconds'});
        writetable(summary,fullfile(folder,'lmi_status.csv'));
    end
    fprintf('Saved: %s\n',fullfile(folder,'results.mat'));
end
X_Collection = results.X(:,1:completed);
U_Collection = results.U(:,1:completed);
LmiProblem = results.LmiProblem(1:completed);
LmiAccepted = results.LmiAccepted(1:completed);
if completed>0, FinalStateError = results.metrics.FinalStateError; end
if MakePlots && completed>0, makeResultPlots(results); end

function validateTrackingSettings(cfg)
for name = {'N','Nsim','Ntraj','Nsteps','PrintEvery'}
    validateattributes(cfg.(name{1}),{'numeric'},{'scalar','integer','positive','finite'});
end
for name = {'SwitchStep','CheckpointEvery','TerminalWarmupSteps'}
    validateattributes(cfg.(name{1}),{'numeric'},{'scalar','integer','nonnegative','finite'});
end
validateattributes(cfg.Seed,{'numeric'},{'scalar','integer','nonnegative','finite'});
validateattributes(cfg.x0,{'double'},{'size',[2 1],'finite'});
validateattributes(cfg.reference,{'double'},{'size',[2 1],'finite'});
validateattributes(cfg.TrackPositionOnly,{'logical'},{'scalar'});
validateattributes(cfg.EnablePlantSwitch,{'logical'},{'scalar'});
validateattributes(cfg.UseQOnLmiRejection,{'logical'},{'scalar'});
ny = size(cfg.Cy,1);
validateattributes(cfg.Qy,{'double'},{'size',[ny ny],'finite'});
assert(norm(cfg.Qy-cfg.Qy','fro')<1e-12 && min(eig(cfg.Qy))>0, ...
    'Qy must be symmetric positive definite.');
for name = {'R','deltaT','delta','deltaC','LmiStateWeight','SdpTolerance','PositiveMargin','ResidualTolerance'}
    validateattributes(cfg.(name{1}),{'numeric'},{'scalar','positive','finite'});
end
assert(isscalar(cfg.umin) && isscalar(cfg.umax) && isfinite(cfg.umin) && isfinite(cfg.umax) ...
    && cfg.umin<cfg.umax && cfg.U0>=cfg.umin && cfg.U0<=cfg.umax,'Invalid input bounds.');

assert(any(strcmp(cfg.TerminalMode,{'Q','LmiOnline'})),'TerminalMode must be Q or LmiOnline.');
end

function z = localEncoder(x,w)
h1 = max(w.W1*x+w.b1(:),0);
h2 = max(w.W2*h1+w.b2(:),0);
h3 = max(w.W3*h2+w.b3(:),0);
z = w.W4*h3+w.b4(:);
end

function xNext = plantStep(x,u,changed,dt)
if changed
    fun = @(s) [s(2,:);-5*s(2,:)+2*s(1,:)-0.5*s(1,:).^3+u];
else
    fun = @(s) [s(2,:);-0.5*s(2,:)+s(1,:)-s(1,:).^3+u];
end
% RK4 implementation adapted from Milan Korda and Igor Mezic's KoopmanMPC:
% https://github.com/MilanKorda/KoopmanMPC
% The fourth stage uses k1, following the original implementation.
k1 = fun(x); k2 = fun(x+dt*k1/2); k3 = fun(x+dt*k2/2);
k4 = fun(x+dt*k1);
xNext = x+dt*(k1+2*k2+2*k3+k4)/6;
end

function [A,B,C] = augmentModel(K,Cbase)
nz = size(K,1);
Abase = K(:,1:nz); Bbase = K(:,nz+1:end);
m = size(Bbase,2);
A = [Abase Bbase;zeros(m,nz) eye(m)];
B = [Bbase;eye(m)];
C = [Cbase zeros(size(Cbase,1),m)];
end

function [F,G] = predictionMatrices(A,B,C,N)
n = size(C,1); m = size(B,2);
F = zeros(n*N,size(A,1)); G = zeros(n*N,m*N);
for ip = 1:N
    rows = (ip-1)*n+(1:n); F(rows,:) = C*A^ip;
    for jp = 1:ip
        columns = (jp-1)*m+(1:m); G(rows,columns) = C*A^(ip-jp)*B;
    end
end
end

function info = skippedLmiInfo(n,mode)
% A skipped solve is distinct from an infeasible or rejected LMI.
if strcmp(mode,'LmiOnline')
    message = 'Skipped (terminal warmup)';
else
    message = 'Skipped (TerminalMode=Q)';
end
info = struct('attempted',false,'problem',nan,'solverReturned',false,'accepted',false, ...
    'message',message,'exceptionIdentifier','','F',nan(1,n), ...
    'gamma',nan,'minimumDecay',nan,'relativeDecay',nan,'minimumP',nan, ...
    'uReference',nan,'inputHeadroom',nan,'worstInput',nan,'stateMargin',nan, ...
    'coordinateCondition',nan,'seedMethod','not used','conditionS',nan);
end

function [P,Qterminal,info] = tryTerminalLmi(K,Cbase,Q,R,e,zr,umin,umax,cfg)
n = size(K,1); A = K(:,1:n); B = K(:,n+1:end);
P = nan(n); Qterminal = Q;
info = struct('attempted',true,'problem',nan,'solverReturned',false,'accepted',false, ...
    'message','','exceptionIdentifier','','F',nan(1,n),'gamma',nan, ...
    'minimumDecay',nan,'relativeDecay',nan,'minimumP',nan,'uReference',nan, ...
    'inputHeadroom',nan,'worstInput',nan,'stateMargin',nan, ...
    'coordinateCondition',nan,'seedMethod','','conditionS',nan);
try
    if norm(B)<=eps, ur=0; else, ur=(B'*(zr-A*zr))/(B'*B); end
    ur = min(max(ur,umin),umax); headroom = min(umax-ur,ur-umin);
    info.uReference = ur; info.inputHeadroom = headroom;
    assert(isfinite(headroom) && headroom>=0,'DuffingOnlineLmi:Headroom','Invalid input headroom.');
    Qlmi = cfg.LmiStateWeight*eye(n); Qseed = Qlmi+1e-6*eye(n);
    Pseed = Qseed; info.seedMethod = 'positive definite Q seed';
    if exist('idare','file')~=0
        try
            [candidate,~,~,seedInfo] = idare(A,B,Qseed,R,[],[]);
            if seedInfo.Report==0 && ~isempty(candidate) && all(isfinite(candidate(:)))
                candidate = (candidate+candidate')/2;
                [~,seedFlag] = chol(candidate);
                if seedFlag==0, Pseed=candidate; info.seedMethod='idare'; end
            end
        catch
            % A nonstabilizable learned model still needs an actual SDP attempt.
            % This changes numerical coordinates only, not the LMI constraints.
        end
    end
    Kseed = -((R+B'*Pseed*B)\(B'*Pseed*A));
    costScale = max([e'*Pseed*e,cfg.PositiveMargin*norm(Pseed,2),cfg.PositiveMargin]);
    T = sqrt(costScale)*(chol(Pseed)\eye(n));
    inputScale = sqrt(costScale/R);
    As = T\(A*T); Bs = (T\B)*inputScale; es = T\e;
    Ks = Kseed*T/inputScale;
    Lq = chol(Qlmi)*T/sqrt(costScale);
    lr = sqrt(R/costScale)*inputScale;
    S = sdpvar(n,n,'symmetric'); gamma = sdpvar(1,1);
    zeroDeviation = headroom==0;
    if zeroDeviation
        Yd = zeros(1,n); Ks = zeros(1,n); Yfeedback = zeros(1,n);
        transition = As*S;
    else
        Yd = sdpvar(1,n,'full'); Yfeedback = Yd+Ks*S;
        transition = (As+Bs*Ks)*S+Bs*Yd;
    end
    decay = [S transition' (Lq*S)' (lr*Yfeedback)'; ...
        transition S zeros(n,n) zeros(n,1); ...
        Lq*S zeros(n,n) gamma*eye(n) zeros(n,1); ...
        lr*Yfeedback zeros(1,n) zeros(1,n) gamma];
    invT = T\eye(n);
    constraints = [S>=cfg.PositiveMargin*(invT*invT'), ...
        gamma>=cfg.PositiveMargin/costScale,[1 es';es S]>=0,decay>=0];
    if ~zeroDeviation
        Hinput = (inputScale/headroom)*Yfeedback;
        constraints = [constraints,[1 Hinput;Hinput' S]>=0];
    end
    ops = sdpsettings('solver','mosek','verbose',cfg.SdpVerbose,'savesolveroutput',1, ...
        'mosek.MSK_DPAR_INTPNT_CO_TOL_PFEAS',cfg.SdpTolerance, ...
        'mosek.MSK_DPAR_INTPNT_CO_TOL_DFEAS',cfg.SdpTolerance, ...
        'mosek.MSK_DPAR_INTPNT_CO_TOL_REL_GAP',cfg.SdpTolerance);
    sol = optimize(constraints,gamma,ops);
    % Preserve the solver return code even if a later numerical check fails.
    info.problem = sol.problem; info.solverReturned = true; info.message = sol.info;
    info.solverSeconds = sol.solvertime; info.yalmipSeconds = sol.yalmiptime;
    if sol.problem~=0, return; end
    Sv = value(S); Sv = (Sv+Sv')/2; gv = value(gamma);
    if zeroDeviation, Yv=zeros(1,n); else, Yv=value(Yd); end
    assert(all(isfinite(Sv(:))) && all(isfinite(Yv(:))) && isfinite(gv) && gv>0, ...
        'DuffingOnlineLmi:Values','Invalid solver values.');
    [~,flag] = chol(Sv);
    assert(flag==0 && rcond(Sv)>=1e-12,'DuffingOnlineLmi:Condition','Scaled S is ill-conditioned.');
    P = costScale*(T'\((gv*(Sv\eye(n)))/T)); P = (P+P')/2;
    if zeroDeviation, F=zeros(1,n); else, F=inputScale*((Yv/Sv+Ks)/T); end
    Acl = A+B*F;
    D = P-Acl'*P*Acl-Qlmi-R*(F'*F); D = (D+D')/2;
    minD = min(eig(D));
    decayScale = max([1,norm(P,2),norm(Acl'*P*Acl,2),norm(Qlmi,2),norm(R*(F'*F),2)]);
    stateMargin = min(eig([1 es';es Sv]));
    worstInput = sqrt(max(0,(F*T)*Sv*(F*T)'));
    info.F = F; info.gamma = costScale*gv;
    info.minimumDecay = minD; info.relativeDecay = minD/decayScale;
    info.minimumP = min(eig(P)); info.stateMargin = stateMargin;
    info.worstInput = worstInput; info.coordinateCondition = cond(T);
    info.conditionS = rcond(Sv);
    assert(info.minimumP>0 && minD>=-cfg.ResidualTolerance*decayScale ...
        && stateMargin>=-cfg.ResidualTolerance*max(1,norm(Sv,2)), ...
        'DuffingOnlineLmi:Residual','Original-coordinate decay/state residual failed.');
    assert(worstInput<=headroom+1e-6*max(1,headroom), ...
        'DuffingOnlineLmi:InputResidual','Original-coordinate input bound failed.');
    Qterminal = Cbase*P*Cbase'; Qterminal = (Qterminal+Qterminal')/2;
    assert(all(isfinite(Qterminal(:))),'DuffingOnlineLmi:MappedP','Nonfinite mapped terminal weight.');
    info.accepted = true;
catch exception
    info.exceptionIdentifier = exception.identifier;
    if isempty(info.message), info.message=exception.message;
    else, info.message=[info.message ' | ' exception.message]; end
end
end

function [deltaUPlan,info] = solveTrackingQp(F,G,eta,Yr,Qbar,Rbar,uPrevious,umin,umax)
% The cumulative sum maps the increments to the absolute inputs.
N = size(G,2);
free = F*eta-Yr;
T = tril(ones(N));
H = G'*Qbar*G+Rbar;
H = (H+H')/2;
f = 2*G'*Qbar*free;
scale = max([1,norm(H,inf),norm(f,inf)]);
[row,col,val] = find(tril(sparse(2*H/scale)));
lower = (umin-uPrevious)*ones(N,1);
upper = (umax-uPrevious)*ones(N,1);
prob = struct('qosubi',row,'qosubj',col,'qoval',val,'c',f/scale, ...
    'a',sparse(T),'blc',lower,'buc',upper);
params = struct('MSK_DPAR_INTPNT_QO_TOL_PFEAS',1e-10, ...
    'MSK_DPAR_INTPNT_QO_TOL_DFEAS',1e-10,'MSK_DPAR_INTPNT_QO_TOL_REL_GAP',1e-10);
[code,answer] = mosekopt('minimize echo(0)',prob,params);
status = 'NO_SOLUTION';
if isfield(answer,'sol') && isfield(answer.sol,'itr'), status=answer.sol.itr.solsta; end
mosekUsable = ismember(code,[0 100006]) && strcmpi(status,'OPTIMAL');
deltaUPlan = zeros(N,1);
if mosekUsable
    s = answer.sol.itr;
    mosekUsable = all(isfield(s,{'xx','slc','suc'})) && ...
        numel(s.xx)==N && numel(s.slc)==N && numel(s.suc)==N && ...
        all(isfinite([s.xx;s.slc;s.suc]));
end
if mosekUsable
    deltaUPlan = s.xx;
    [stationarity,complementarity] = incrementQpResiduals(H,f,scale,T,deltaUPlan,lower,upper,s.slc,s.suc);
    mosekUsable = all(T*deltaUPlan>=lower-1e-6 & T*deltaUPlan<=upper+1e-6) && ...
        stationarity<=1e-6 && complementarity<=1e-6 && min([s.slc;s.suc])>=-1e-8;
end
solver = 'MOSEK';
if ~mosekUsable
    initInput = min(max(uPrevious+T*deltaUPlan,umin),umax);
    initDelta = diff([uPrevious;initInput]);
    [deltaUPlan,lowerDual,upperDual] = refineIncrementQp(2*H/scale,f/scale,T,lower,upper,initDelta);
    s = struct('slc',lowerDual,'suc',upperDual);
    solver = 'quadprog';
    [stationarity,complementarity] = incrementQpResiduals(H,f,scale,T,deltaUPlan,lower,upper,s.slc,s.suc);
end
inputChange = T*deltaUPlan;
uPlan = uPrevious+inputChange;
assert(max([umin-uPlan;uPlan-umax])<=1e-6,'Tracking:QpBounds','Invalid input plan.');
assert(stationarity<=1e-6 && complementarity<=1e-6 && min([s.slc;s.suc])>=-1e-8, ...
    'Tracking:QpKkt','QP residuals: stationarity %g, complementarity %g.',stationarity,complementarity);
quadraticTerm = deltaUPlan'*H*deltaUPlan; linearTerm = f'*deltaUPlan;
outputError = free+G*deltaUPlan;
outputCost = outputError'*Qbar*outputError;
inputCost = deltaUPlan'*Rbar*deltaUPlan;
cost = outputCost+inputCost;
constant = free'*Qbar*free;
gap = abs(quadraticTerm+linearTerm+constant-cost);
backward = gap/max([1,abs(quadraticTerm),abs(linearTerm),abs(constant)]);
assert(backward<=1e-10,'Tracking:QpCost','Condensed and direct costs disagree.');
info = struct('status','OPTIMAL','solver',solver,'cost',cost,'returnCode',code, ...
    'primaryStatus',status, ...
    'inputPlan',uPlan,'deltaInputPlan',deltaUPlan,'outputCost',outputCost,'inputIncrementCost',inputCost, ...
    'stationarityResidual',stationarity,'complementarityResidual',complementarity, ...
    'costBackwardError',backward,'costForwardError',gap/max(1,abs(cost)));
end

function [stationarity,complementarity] = incrementQpResiduals(H,f,scale,T,deltaU,lower,upper,lowerDual,upperDual)
gradient = (2*H*deltaU+f)/scale;
dual = T'*(upperDual-lowerDual);
stationarity = norm(gradient+dual,inf)/max([1,norm(gradient,inf),norm(dual,inf)]);
inputChange = T*deltaU;
complementarity = norm([lowerDual.*(inputChange-lower);upperDual.*(upper-inputChange)],inf) / ...
    max(1,abs((deltaU'*H*deltaU+f'*deltaU)/scale));
end

function [deltaU,lowerDual,upperDual] = refineIncrementQp(H,f,T,lower,upper,initialDelta)
% Refine the same increment QP with the cumulative input bounds.
persistent nativeQuadprog
if isempty(nativeQuadprog)
    previousPath = path;
    restorePath = onCleanup(@()path(previousPath));
    addpath(fullfile(matlabroot,'toolbox','optim','optim'),'-begin');
    nativeQuadprog = @quadprog;
    path(previousPath); clear restorePath
end
options = optimoptions('quadprog','Algorithm','active-set','Display','off', ...
    'OptimalityTolerance',1e-10,'ConstraintTolerance',1e-10,'MaxIterations',1000);
[deltaU,~,flag,~,lambda] = nativeQuadprog(H,f,[T;-T],[upper;-lower], ...
    [],[],[],[],initialDelta,options);
assert(flag>0 && numel(deltaU)==numel(initialDelta) && all(isfinite(deltaU)), ...
    'Tracking:QpRefine','QP refinement failed, exit flag %d.',flag);
N = numel(initialDelta);
upperDual = lambda.ineqlin(1:N);
lowerDual = lambda.ineqlin(N+1:end);
end

function path = findWeights(folder,name,parts)
path = fullfile(folder,name);
if isfile(path), return; end
while true
    candidate = fullfile(folder,parts{:},name);
    if isfile(candidate), path=candidate; return; end
    parent = fileparts(folder);
    if isempty(parent) || strcmp(parent,folder), break; end
    folder = parent;
end
end

function makeResultPlots(results)
cfg = results.settings; k = 1:results.completedSteps;
time = (0:results.completedSteps)*cfg.deltaT;
figure('Name','Duffing tracking');
tiledlayout(3,1);
nexttile;
plot(time,results.X(1,1:results.completedSteps+1),'LineWidth',1.5);
yline(cfg.reference(1),'--'); ylabel('x_1'); grid on;
nexttile;
plot(time,results.X(2,1:results.completedSteps+1),'LineWidth',1.5);
yline(cfg.reference(2),'--'); ylabel('x_2'); grid on;
nexttile;
stairs(time(k),results.U(k),'LineWidth',1.2);
yline(cfg.umin,'--'); yline(cfg.umax,'--');
ylabel('u'); xlabel('Time (s)'); grid on;
end
