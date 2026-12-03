clc
clear
close all

% Edit the parameters below, then run this script directly.
Seed = 100;
rng(Seed,'twister')

n = 2;
m = 1;
Nlift = 8;              % Dimension of the supplied encoder.

N = 10;
Q = 100*eye(n);
R = 0.0001;
deltaT = 0.05;
Nsim = 100;
Ntraj = 100;
Nsteps = 1000;          % Number of online learning and LMI checks.
SwitchStep = 100;      % Plant switches at step SwitchStep+1.

x0 = [-2;-2];
reference = [1;0];
% x0 = [1;1];
% reference = [-1;0];
U0 = 0;
umin = -6;
umax = 6;

delta = 0.000001;     % RLS initialization/regularization.

TerminalMode = 'LmiOnline'; % 'Q': no LMI; 'LmiOnline': solve the online-model LMI.
LmiStateWeight = 5000;
UpdateC = true;

MakePlots = true;
SaveResults = true;
PrintEvery = 1;
CheckpointEvery = 0; % Set to 0 to disable intermediate checkpoints.
SdpVerbose = 0;
SdpTolerance = 1e-9;
PositiveMargin = 1e-8;
ResidualTolerance = 1e-6;



settings = struct('Seed',Seed,'N',N,'Q',Q,'R',R,'deltaT',deltaT, ...
    'Nsim',Nsim,'Ntraj',Ntraj,'Nsteps',Nsteps,'SwitchStep',SwitchStep, ...
    'x0',x0,'reference',reference,'U0',U0,'umin',umin,'umax',umax, ...
    'delta',delta,'TerminalMode',TerminalMode,'LmiStateWeight',LmiStateWeight, ...
    'UpdateC',UpdateC, ...
    'MakePlots',MakePlots,'SaveResults',SaveResults,'PrintEvery',PrintEvery, ...
    'CheckpointEvery',CheckpointEvery,'SdpVerbose',SdpVerbose, ...
    'SdpTolerance',SdpTolerance,'PositiveMargin',PositiveMargin, ...
    'ResidualTolerance',ResidualTolerance,'InputCostMode','InputReference');
validateTrackingSettings(settings);
UseLmi = strcmp(TerminalMode,'LmiOnline');
assert(n==2 && m==1 && Nlift==8,'This VDP experiment uses n=2, m=1 and the supplied 8-D encoder.');

root = fileparts(mfilename('fullpath'));
weightFile = findWeights(root,'Good_VDP.mat',{'Correct','VDP','Ver1'});
assert(isfile(weightFile),'Encoder weights not found: %s',weightFile);
if UseLmi
    assert(exist('sdpvar','file')~=0 && exist('optimize','file')~=0,'YALMIP is required.');
end
assert(exist('mosekopt','file')~=0,'MOSEK is required.');
na = Nlift;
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
A = K(:,1:Nlift); B = K(:,Nlift+1:end); C = Cbase;
x = x0; u = U0;
zr = liftFun(reference);

% Exactly the original online normal-equation initialization. In particular,
% offline K is used for the first control but is not an online regression prior.
K_A = zeros(Nlift,Nlift+m);
invK_G = eye(Nlift+m)/delta;
bar_X = zeros(n,Nlift); bar_Q = 1e6*eye(Nlift);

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
results.UReference = nan(1,Nsteps);
results.ReferenceResidual = nan(1,Nsteps);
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
    parent = fullfile(root,'vdp_online_ab_lmi_runs');
    if ~isfolder(parent), mkdir(parent); end
    folder = tempname(parent); mkdir(folder);
    results.runDirectory = folder;
end

% Only LmiOnline solves an initial offline-model LMI for sample one.
if UseLmi
    [P,Qterminal,initialInfo] = tryTerminalLmi(K,Cbase,Q,R, ...
        liftFun(x)-zr,zr,umin,umax,lmiCfg);
else
    P = nan(Nlift); Qterminal = Q;
    initialInfo = skippedLmiInfo(Nlift);
end
results.initialLmi = initialInfo;
if initialInfo.accepted && strcmp(TerminalMode,'LmiOnline')
    terminalSourceStep = 0;
else
    Qterminal = Q; P = nan(Nlift);
    terminalSourceStep = -1;
end
lastLmiAccepted = initialInfo.accepted;
if UseLmi
    fprintf('Initial offline LMI: problem=%g, accepted=%d.\n',initialInfo.problem,initialInfo.accepted);
else
    fprintf('TerminalMode=Q: LMI solves disabled; online learning and MPC QP remain active.\n');
end
Yr = repmat(reference,N,1);
Rbar = R*eye(N);

try
    for k = 1:Nsteps
        z = liftFun(x);
        [uReference,referenceInfo] = computeModelReference(A,B,C,zr, ...
            reference,umin,umax);
        [Fpred,Gpred] = predictionMatrices(A,B,C,N);
        Qbar = kron(eye(N),Q);
        Qbar(end-n+1:end,end-n+1:end) = Qterminal;
        results.ControlA(:,:,k) = A; results.ControlB(:,:,k) = B;
        results.ControlC(:,:,k) = C;
        results.ControlTerminalWeight(:,:,k) = Qterminal;
        results.ControlUsedFallback(k) = strcmp(TerminalMode,'LmiOnline') && ~lastLmiAccepted;
        results.TerminalWeightSourceStep(k) = terminalSourceStep;
        try
            [UPlan,qp] = solveTrackingQp(Fpred,Gpred,z,Yr,Qbar,Rbar, ...
                umin,umax,uReference);
        catch qpException
            % A numerically difficult terminal weight must not silently end
            % the identification experiment. Retry the same MPC once with Q.
            Qbar = kron(eye(N),Q);
            [UPlan,qp] = solveTrackingQp(Fpred,Gpred,z,Yr,Qbar,Rbar, ...
                umin,umax,uReference);
            qp.terminalRetryReason = qpException.message;
            results.QpTerminalRetry(k) = true;
            results.ControlUsedFallback(k) = true;
            results.ControlTerminalWeight(:,:,k) = Q;
            results.TerminalWeightSourceStep(k) = -1;
        end
        u = UPlan(1);
        changed = k>SwitchStep;
        xNext = plant(x,u,changed);
        assert(all(isfinite(xNext)),'VDPOnlineLmi:Plant','Nonfinite plant state.');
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
            'VDPOnlineLmi:Identification','Nonfinite identified model.');
        A = K(:,1:Nlift); B = K(:,Nlift+1:end); C = Cbase;

        % Crucial difference from VDP_Tracking: CURRENT learned A/B, not Aoffline/Boffline.
        if UseLmi
            lmiClock = tic;
            [Pcandidate,Qcandidate,info] = tryTerminalLmi(K,Cbase,Q,R, ...
                zy-zr,zr,umin,umax,lmiCfg);
            results.LmiSolveSeconds(k) = toc(lmiClock);
        else
            Pcandidate = nan(Nlift); Qcandidate = Q;
            info = skippedLmiInfo(Nlift);
            results.LmiSolveSeconds(k) = 0;
        end
        if info.accepted && strcmp(TerminalMode,'LmiOnline')
            P = Pcandidate; Qterminal = Qcandidate; terminalSourceStep = k;
        end
        lastLmiAccepted = info.accepted;

        results.X(:,k+1) = xNext; results.U(:,k) = u;

        results.A(:,:,k) = A; results.B(:,:,k) = B; results.C(:,:,k) = C;
        results.P(:,:,k) = Pcandidate; results.F(:,:,k) = info.F;
        results.AcceptedTerminalWeight(:,:,k) = Qterminal;
        results.LmiAttempted(k) = UseLmi;
        results.LmiProblem(k) = info.problem;
        results.LmiProblemIsZero(k) = info.solverReturned && info.problem==0;
        results.LmiSolverReturned(k) = info.solverReturned;
        results.LmiAccepted(k) = info.accepted;
        results.LmiFallback(k) = strcmp(TerminalMode,'LmiOnline') && ~info.accepted;
        results.LmiMinimumDecay(k) = info.minimumDecay;
        results.LmiInfo{k} = info; results.QpInfo{k} = qp;
        results.UReference(k) = uReference;
        results.ReferenceResidual(k) = referenceInfo.equilibriumResidual;
        results.RegressorInformationRcond(k) = rcond(invK_G);
        results.OnlineInverseGram(:,:,k) = invK_G;
        results.PlantChanged(k) = changed;
        results.completedSteps = k;
        x = xNext;
        if k==1 || mod(k,PrintEvery)==0 || k==Nsteps
            if UseLmi
                fprintf('k=%4d  error=% .3e  u=% .6f  LMI problem=%g  problem==0:%d  accepted:%d\n', ...
                    k,x(1)-reference(1),u,info.problem,results.LmiProblemIsZero(k),info.accepted);
            else
                fprintf('k=%4d  error=% .3e  u=% .6f  LMI=SKIPPED (Q)\n', ...
                    k,x(1)-reference(1),u);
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
results.lastAcceptedOutputTerminalWeight = Qterminal;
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
        fprintf('\nTerminalMode=Q: %d control/learning steps; LMI solve attempts=0.\n',completed);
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
for name = {'SwitchStep','CheckpointEvery'}
    validateattributes(cfg.(name{1}),{'numeric'},{'scalar','integer','nonnegative','finite'});
end
validateattributes(cfg.Seed,{'numeric'},{'scalar','integer','nonnegative','finite'});
validateattributes(cfg.x0,{'double'},{'size',[2 1],'finite'});
validateattributes(cfg.reference,{'double'},{'size',[2 1],'finite'});
validateattributes(cfg.Q,{'double'},{'size',[2 2],'finite'});
assert(norm(cfg.Q-cfg.Q','fro')<1e-12 && min(eig(cfg.Q))>0,'Q must be symmetric positive definite.');
for name = {'R','deltaT','delta','LmiStateWeight','SdpTolerance','PositiveMargin','ResidualTolerance'}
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
    fun = @(s) [s(2,:);-3*s(2,:)-10*s(1,:).^2.*s(2,:)-3*s(1,:)+u];
else
    fun = @(s) [2*s(2,:);2*s(2,:)-10*s(1,:).^2.*s(2,:)-0.8*s(1,:)+u];
end
% RK4 implementation adapted from Milan Korda and Igor Mezic's KoopmanMPC:
% https://github.com/MilanKorda/KoopmanMPC
% The fourth stage uses k1, following the original implementation.
k1 = fun(x); k2 = fun(x+dt*k1/2); k3 = fun(x+dt*k2/2);
k4 = fun(x+dt*k1);
xNext = x+dt*(k1+2*k2+2*k3+k4)/6;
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

function info = skippedLmiInfo(n)
% A skipped solve is distinct from an infeasible or rejected LMI.
info = struct('attempted',false,'problem',nan,'solverReturned',false,'accepted',false, ...
    'message','Skipped (TerminalMode=Q)','exceptionIdentifier','','F',nan(1,n), ...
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
    assert(isfinite(headroom) && headroom>=0,'VDPOnlineLmi:Headroom','Invalid input headroom.');
    Qlmi = cfg.LmiStateWeight*eye(n);
    Qseed = Qlmi+1e-6*eye(n);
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
        'VDPOnlineLmi:Values','Invalid solver values.');
    [~,flag] = chol(Sv);
    assert(flag==0 && rcond(Sv)>=1e-12,'VDPOnlineLmi:Condition','Scaled S is ill-conditioned.');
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
        'VDPOnlineLmi:Residual','Original-coordinate decay/state residual failed.');
    assert(worstInput<=headroom+1e-6*max(1,headroom), ...
        'VDPOnlineLmi:InputResidual','Original-coordinate input bound failed.');
    Qterminal = Cbase*P*Cbase'; Qterminal = (Qterminal+Qterminal')/2;
    assert(all(isfinite(Qterminal(:))),'VDPOnlineLmi:MappedP','Nonfinite mapped terminal weight.');
    info.accepted = true;
catch exception
    info.exceptionIdentifier = exception.identifier;
    if isempty(info.message), info.message=exception.message;
    else, info.message=[info.message ' | ' exception.message]; end
end
end

function [uPlan,info] = solveTrackingQp(F,G,z,Yr,Qbar,Rbar,umin,umax,ur)
% Optimize U directly, with absolute bounds on every prediction step.
N = size(G,2);
free = F*z-Yr;
Uref = repmat(ur,N,1);
H = G'*Qbar*G+Rbar;
H = (H+H')/2;
f = 2*(G'*Qbar*free-Rbar*Uref);
scale = max([1,norm(H,inf),norm(f,inf)]);
[row,col,val] = find(tril(sparse(2*H/scale)));
lower = umin*ones(N,1); upper = umax*ones(N,1);
prob = struct('qosubi',row,'qosubj',col,'qoval',val,'c',f/scale, ...
    'a',sparse(0,N),'blc',zeros(0,1),'buc',zeros(0,1),'blx',lower,'bux',upper);
params = struct('MSK_DPAR_INTPNT_QO_TOL_PFEAS',1e-10, ...
    'MSK_DPAR_INTPNT_QO_TOL_DFEAS',1e-10,'MSK_DPAR_INTPNT_QO_TOL_REL_GAP',1e-10);
[code,answer] = mosekopt('minimize echo(0)',prob,params);
status = 'NO_SOLUTION';
if isfield(answer,'sol') && isfield(answer.sol,'itr'), status=answer.sol.itr.solsta; end
if ~ismember(code,[0 100006]) || ~strcmpi(status,'OPTIMAL')
    error('Tracking:QpFailure','MOSEK QP code=%d, status=%s.',code,status);
end
s = answer.sol.itr;
uPlan = s.xx;
assert(numel(uPlan)==N && all(isfinite(uPlan)) && ...
    max([lower-uPlan;uPlan-upper])<=1e-6,'Tracking:QpBounds','Invalid input plan.');
gradient = (2*H*uPlan+f)/scale;
dual = s.sux-s.slx;
stationarity = norm(gradient+dual,inf)/max([1,norm(gradient,inf),norm(dual,inf)]);
quadraticTerm = uPlan'*H*uPlan; linearTerm = f'*uPlan;
complementarity = norm([s.slx.*(uPlan-lower);s.sux.*(upper-uPlan)],inf) / ...
    max(1,abs((quadraticTerm+linearTerm)/scale));
assert(stationarity<=1e-6 && complementarity<=1e-6 && min([s.slx;s.sux])>=-1e-8, ...
    'Tracking:QpKkt','QP residuals: stationarity %g, complementarity %g.',stationarity,complementarity);
outputError = free+G*uPlan;
inputError = uPlan-Uref;
outputCost = outputError'*Qbar*outputError;
inputCost = inputError'*Rbar*inputError;
cost = outputCost+inputCost;
constant = free'*Qbar*free+Uref'*Rbar*Uref;
gap = abs(quadraticTerm+linearTerm+constant-cost);
backward = gap/max([1,abs(quadraticTerm),abs(linearTerm),abs(constant)]);
assert(backward<=1e-10,'Tracking:QpCost','Condensed and direct costs disagree.');
info = struct('status',status,'solver','MOSEK','cost',cost,'returnCode',code, ...
    'inputPlan',uPlan,'inputReference',ur,'outputCost',outputCost,'inputTrackingCost',inputCost, ...
    'stationarityResidual',stationarity,'complementarityResidual',complementarity, ...
    'costBackwardError',backward,'costForwardError',gap/max(1,abs(cost)));
end

function [ur,info] = computeModelReference(A,B,C,zr,yr,umin,umax)
Ab = A; Bb = B;
if norm(Bb)<=eps, raw=0; else, raw=(Bb'*(zr-Ab*zr))/(Bb'*Bb); end
ur = min(max(raw,umin),umax);
info = struct('rawInput',raw,'equilibriumResidual',norm(Ab*zr+Bb*ur-zr), ...
    'outputResidual',norm(C*zr-yr));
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
figure('Name','VDP tracking');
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
