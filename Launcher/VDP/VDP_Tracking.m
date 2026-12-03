% Set-point tracking in the lifted coordinates z=Psi(x).
% Use the augmented state [z(k);u(k-1)] and optimize the input increments.
% Stage cost uses the lifted tracking error and the input increments.
% LmiOnline weights the terminal augmented error with an online matrix P.
% Apply the original absolute input bounds to the entire predicted sequence.
clc
clear
close all

Seed = 91;

rng(Seed,'twister')

n = 2;
m = 1;
Nlift = 8;
% Nlift = 8 + n;

N = 10;
Q = 100*eye(Nlift); % Weight on z-z_r.
R = 0.0001;
deltaT = 0.05;
Nsim = 100;
Ntraj = 100;
Nsteps = 1000;
SwitchStep = 100;

x0 = [1;1];
reference = [-1;0];
% x0 = [-2;-2];
% reference = [1;0];
U0 = 0;
umin = -6;
umax = 6;

delta = 0.000001;
deltaC = 1e-6; % RLS regularization for the output map C.
TerminalMode = 'LmiOnline'; % 'Q' uses Q for all predicted lifted states.
TerminalWarmupSteps = 140; % Number of initial control steps with terminal Q.
UseQOnLmiRejection = true; % false keeps the last accepted P and its reference.
LmiStateWeight = 2000; % [] uses Q; a scalar weights the lifted state only.
%%

MakePlots = true;
SaveResults = true;
PrintEvery = 1;
SdpVerbose = 0;
SdpTolerance = 1e-6;
PositiveMargin = 1e-6;
ResidualTolerance = 1e-6;

f_u = @(t,x,u) [2*x(2,:);2*x(2,:)-10*x(1,:).^2.*x(2,:)-0.8*x(1,:)+u];
f_u_changed = @(t,x,u) [x(2,:);-3*x(2,:)-10*x(1,:).^2.*x(2,:)-3*x(1,:)+u];

% RK4 implementation adapted from KoopmanMPC:
% https://github.com/MilanKorda/KoopmanMPC
k1 = @(t,x,u) f_u(t,x,u);
k2 = @(t,x,u) f_u(t,x+k1(t,x,u)*deltaT/2,u);
k3 = @(t,x,u) f_u(t,x+k2(t,x,u)*deltaT/2,u);
k4 = @(t,x,u) f_u(t,x+k3(t,x,u)*deltaT,u);
f_ud = @(t,x,u) x+deltaT*(k1(t,x,u)+2*k2(t,x,u)+2*k3(t,x,u)+k4(t,x,u))/6;

k1_changed = @(t,x,u) f_u_changed(t,x,u);
k2_changed = @(t,x,u) f_u_changed(t,x+k1_changed(t,x,u)*deltaT/2,u);
k3_changed = @(t,x,u) f_u_changed(t,x+k2_changed(t,x,u)*deltaT/2,u);
k4_changed = @(t,x,u) f_u_changed(t,x+k3_changed(t,x,u)*deltaT,u);
f_ud_changed = @(t,x,u) x+deltaT*(k1_changed(t,x,u)+2*k2_changed(t,x,u)+2*k3_changed(t,x,u)+k4_changed(t,x,u))/6;

root = fileparts(mfilename('fullpath'));
WeightFile = findWeights(root,'Good_VDP.mat',{'Correct','VDP','Ver1'});
assert(isfile(WeightFile),'Encoder weights not found: %s',WeightFile);
assert(exist('mosekopt','file')~=0,'MOSEK is required.');
assert(any(strcmp(TerminalMode,{'Q','LmiOnline'})),'Unknown TerminalMode.');
if strcmp(TerminalMode,'LmiOnline')
    assert(exist('sdpvar','file')~=0 && exist('optimize','file')~=0, ...
        'YALMIP is required for LmiOnline.');
end
validateattributes(TerminalWarmupSteps,{'numeric'}, ...
    {'real','finite','scalar','integer','nonnegative'});
validateattributes(UseQOnLmiRejection,{'logical'},{'scalar'});
validateattributes(N,{'numeric'},{'scalar','integer','positive'});
validateattributes(Nsteps,{'numeric'},{'scalar','integer','positive'});
validateattributes(PrintEvery,{'numeric'},{'scalar','integer','positive'});
validateattributes(Nsim,{'numeric'},{'scalar','integer','positive'});
validateattributes(Ntraj,{'numeric'},{'scalar','integer','positive'});
validateattributes(x0,{'double'},{'size',[2 1],'finite'});
validateattributes(reference,{'double'},{'size',[2 1],'finite'});
validateattributes(Q,{'double'},{'size',[Nlift Nlift],'finite'});
assert(norm(Q-Q','fro')<1e-12 && min(eig(Q))>0,'Q must be symmetric positive definite.');
Qlmi = Q;
if ~isempty(LmiStateWeight)
    validateattributes(LmiStateWeight,{'numeric'},{'real','scalar','finite','positive'});
    Qlmi = double(LmiStateWeight)*eye(Nlift);
end
assert(all(isfinite([R delta deltaC deltaT SdpTolerance PositiveMargin ResidualTolerance])) ...
    && all([R delta deltaC deltaT SdpTolerance PositiveMargin ResidualTolerance]>0), ...
    'Weights, time step, regularization and tolerances must be positive and finite.');
assert(isfinite(umin) && isfinite(umax) && umin<umax && U0>=umin && U0<=umax, ...
    'Invalid input settings.');
validateattributes(SwitchStep,{'numeric'},{'scalar','integer','nonnegative'});

LmiSettings = struct('LmiStateWeight',LmiStateWeight,'SdpVerbose',SdpVerbose, ...
    'SdpTolerance',SdpTolerance,'PositiveMargin',PositiveMargin, ...
    'ResidualTolerance',ResidualTolerance);
settings = struct('TerminalMode',TerminalMode,'TerminalWarmupSteps',TerminalWarmupSteps, ...
    'UseQOnLmiRejection',UseQOnLmiRejection,'LmiSettings',LmiSettings, ...
    'InitialState',x0,'Reference',reference,'InitialInput',U0, ...
    'Seed',Seed,'Steps',Nsteps,'Horizon',N,'StateWeight',Q,'InputWeight',R, ...
    'OnlineResetDelta',delta,'OnlineOutputResetDelta',deltaC, ...
    'InputMin',umin,'InputMax',umax,'SampleTime',deltaT,'SwitchStep',SwitchStep, ...
    'TrainingSteps',Nsim,'TrainingTrajectories',Ntraj,'WeightFile',WeightFile, ...
    'TrackingState','Psi(x)-z_r','InputCost','DeltaU', ...
    'ModelType','AugmentedLifted','OptimizationVariable','DeltaU');

tic; disp('Starting data collection');
Ubig = 4*rand(Nsim,Ntraj)-2;
Xcurrent = 4*rand(n,Ntraj)-2;
X = zeros(n,Nsim*Ntraj); Y = X; U = zeros(1,Nsim*Ntraj);
for i = 1:Nsim
    Xnext = f_ud(0,Xcurrent,Ubig(i,:));
    columns = (i-1)*Ntraj+(1:Ntraj);
    X(:,columns) = Xcurrent; Y(:,columns) = Xnext;
    U(:,columns) = Ubig(i,:); Xcurrent = Xnext;
end
fprintf('Data collection DONE, time = %.2f s\n',toc);

weights = load(WeightFile);
liftFun = @(x) [localEncoder(x,weights)];
Xlift = liftFun(X);
Ylift = liftFun(Y);
assert(size(Xlift,1)==Nlift,'This script requires the supplied 8-D encoder.');

disp('Starting REGRESSION'); tic;
V = [Xlift;U]; W = [Ylift;X];
M = (W*V')*pinv(V*V');
Abase = M(1:Nlift,1:Nlift); Bbase = M(1:Nlift,Nlift+1:end);
Cbase = M(Nlift+1:end,1:Nlift);
A = Abase;
B = Bbase;
C = Cbase;
fprintf('Regression done, time = %.2f s\n',toc);

nz = Nlift;
na = nz+m;
Qaug = blkdiag(Q,zeros(m));
QlmiAug = blkdiag(Qlmi,zeros(m));
qRoot = [chol(Q) zeros(nz,m)];
stageCostRoot = kron(eye(N-1),qRoot);
R_bar = R*eye(N);
inputAccumulator = tril(ones(N));
Lift_x = liftFun(x0);
zReference = liftFun(reference);
P = Qaug;
terminalCostRoot = qRoot;
qReference = [zReference;zeros(m,1)];
terminalReference = qReference;
terminalPSourceStep = 0;

results = struct('settings',settings,'status','running','completedSteps',0, ...
    'Q',Q,'R',R,'N',N,'deltaT',deltaT,'reference',reference, ...
    'training',struct('X',X,'Y',Y,'U',U),'weights',weights, ...
    'initialA',A,'initialB',B,'initialC',C, ...
    'sourceCode',fileread([mfilename('fullpath') '.m']), ...
    'TrackingState','Psi(x)-z_r','AugmentedState','[z(k);u(k-1)]', ...
    'LmiUsesHomogeneousErrorModel',true);
results.X = nan(n,Nsteps+1); results.X(:,1) = x0;
results.Z = nan(nz,Nsteps+1); results.Z(:,1) = Lift_x;
results.U = nan(1,Nsteps);
results.DeltaU = nan(1,Nsteps);
results.ZReference = repmat(zReference,1,Nsteps);
results.TargetOutput = nan(n,Nsteps);
results.TargetOutputResidual = nan(1,Nsteps);
results.PlannedInput = nan(N,Nsteps);
results.PlannedDeltaU = nan(N,Nsteps);
results.InputIncrementCost = nan(1,Nsteps);
results.LiftTrackingCost = nan(1,Nsteps);
results.TerminalCost = nan(1,Nsteps);
results.LiftTrackingError = nan(1,Nsteps);
results.P = nan(na,na,Nsteps);
results.TerminalReference = nan(na,Nsteps);
results.TerminalPSourceStep = nan(1,Nsteps);
results.LmiAttempted = false(1,Nsteps);
results.LmiAccepted = false(1,Nsteps);
results.LmiFallback = false(1,Nsteps);
results.LmiProblem = nan(1,Nsteps);
results.LmiInfo = cell(1,Nsteps);
results.A = nan(nz,nz,Nsteps); results.B = nan(nz,m,Nsteps);
results.C = nan(n,nz,Nsteps);
results.QpInfo = cell(1,Nsteps);
results.MpcCost = nan(1,Nsteps);
folder = '';
if SaveResults
    parent = fullfile(root,'vdp_setpoint_augmented_delta_u_runs');
    if ~isfolder(parent), mkdir(parent); end
    folder = tempname(parent); mkdir(folder); results.runDirectory = folder;
end

K_A = zeros(Nlift,Nlift+m);
invK_G = pinv(delta*eye(Nlift+m));
bar_X = zeros(n,Nlift); bar_Q = eye(Nlift)/deltaC;

try
    for i = 1:Nsteps
        % Freeze the current A/B for prediction over this horizon.
        uPrevious = U0;
        eta = [Lift_x;uPrevious];
        Aaug = [A B;zeros(m,nz) eye(m)];
        Baug = [B;eye(m)];
        if strcmp(TerminalMode,'LmiOnline') && i>TerminalWarmupSteps
            uReference = min(max(pinv(B)*(zReference-A*zReference),umin),umax);
            candidateReference = [zReference;uReference];
            [candidateP,lmi] = augmentedTerminalWeight(Aaug,Baug,QlmiAug,R, ...
                eta,candidateReference,umin,umax,LmiSettings);
            results.LmiAttempted(i) = true;
            results.LmiAccepted(i) = lmi.success;
            results.LmiFallback(i) = ~lmi.success;
            results.LmiProblem(i) = lmi.problem;
            results.LmiInfo{i} = lmi;
            if lmi.success
                P = candidateP;
                terminalCostRoot = chol(P);
                terminalReference = candidateReference;
                terminalPSourceStep = i;
            elseif UseQOnLmiRejection
                P = Qaug;
                terminalCostRoot = qRoot;
                terminalReference = qReference;
                terminalPSourceStep = 0;
            end
        end

        [Fpred,Gpred] = predictionMatrices(Aaug,Baug,N);
        free = Fpred*eta-repmat(terminalReference,N,1);
        [deltaUPlan,qp] = solveDeltaUQp(free,Gpred,stageCostRoot,terminalCostRoot,R_bar, ...
            uPrevious,umin,umax,inputAccumulator);

        U0 = uPrevious+deltaUPlan(1);
        x = x0;
        if i>SwitchStep
            x0 = f_ud_changed(0,x,U0);
        else
            x0 = f_ud(0,x,U0);
        end
        assert(all(isfinite(x0)),'SetPoint:Plant','Nonfinite plant state.');
        zx = Lift_x; zy = liftFun(x0);

        results.X(:,i+1) = x0; results.Z(:,i+1) = zy;
        results.U(i) = U0;
        results.DeltaU(i) = deltaUPlan(1);
        results.TargetOutput(:,i) = C*zReference;
        results.TargetOutputResidual(i) = norm(results.TargetOutput(:,i)-reference);
        results.A(:,:,i) = A; results.B(:,:,i) = B; results.C(:,:,i) = C;
        results.QpInfo{i} = qp;
        results.PlannedInput(:,i) = qp.inputPlan;
        results.PlannedDeltaU(:,i) = deltaUPlan;
        results.InputIncrementCost(i) = qp.inputIncrementCost;
        results.LiftTrackingCost(i) = qp.liftCost;
        results.TerminalCost(i) = qp.terminalCost;
        results.LiftTrackingError(i) = norm(zy-zReference);
        results.P(:,:,i) = P;
        results.TerminalReference(:,i) = terminalReference;
        results.TerminalPSourceStep(i) = terminalPSourceStep;
        results.MpcCost(i) = qp.cost;
        results.completedSteps = i;

        % Same online recursive least-squares initialization as the source.
        v = [zx;U0]; g = invK_G*v;
        invK_G = invK_G-(g*g')/(1+v'*g);
        K_A = K_A+zy*v';
        Kext = K_A*invK_G;
        A = Kext(:,1:Nlift); B = Kext(:,Nlift+1:end);
        bar_X = bar_X+x*zx';
        gC = bar_Q*zx;
        bar_Q = bar_Q-(gC*gC')/(1+zx'*gC);
        C = bar_X*bar_Q;
        Lift_x = zy;
        if i==1 || mod(i,PrintEvery)==0 || i==Nsteps
            fprintf('k=%5d, x1=% .6f, u=% .6f, du=% .6f, ||z-zr||=%.3e, LMI=%g/%d, QP=%s\n', ...
                i,x0(1),U0,deltaUPlan(1),results.LiftTrackingError(i), ...
                results.LmiProblem(i),results.LmiAccepted(i),qp.solver);
        end
    end
catch exception
    results.status = 'failed';
    results.failure = struct('identifier',exception.identifier,'message',exception.message, ...
        'A',A,'B',B,'C',C,'Lift_x',Lift_x);
    if SaveResults, save(fullfile(folder,'failed_run.mat'),'results','-v7.3'); end
    fprintf('Stopped before step %d: %s\n',results.completedSteps+1,exception.message);
    return
end

results.status = 'completed';
tail = max(1,Nsteps-99):Nsteps;
results.FinalStateError = abs(results.X(1,end)-reference(1));
results.Steady_Error = abs(results.X(1,end-1)-reference(1));
results.metrics = struct('CompletedSteps',Nsteps,'FinalPositionError',results.FinalStateError, ...
    'TailPositionRMSE',sqrt(mean((results.X(1,tail+1)-reference(1)).^2)), ...
    'FinalLiftTrackingError',results.LiftTrackingError(end), ...
    'FinalTargetOutputResidual',results.TargetOutputResidual(end), ...
    'MaximumAbsoluteInputIncrement',max(abs(results.DeltaU)), ...
    'LmiAccepted',nnz(results.LmiAccepted),'LmiFallbacks',nnz(results.LmiFallback));
disp(results.metrics);
if SaveResults
    save(fullfile(folder,'results.mat'),'results','-v7.3');
    fprintf('Saved: %s\n',fullfile(folder,'results.mat'));
end
X_Collection = results.X(:,1:end-1); U_Collection = results.U;
Steady_Error = results.Steady_Error; FinalStateError = results.FinalStateError;

if MakePlots
    time=(0:Nsteps)*deltaT;
    figure('Name','VDP tracking');
    tiledlayout(3,1);
    nexttile;
    plot(time,results.X(1,:),'LineWidth',2);
    yline(reference(1),':'); ylabel('x_1'); grid on
    nexttile;
    plot(time,results.X(2,:),'LineWidth',2);
    yline(reference(2),':'); ylabel('x_2'); grid on
    nexttile;
    stairs(time(1:end-1),results.U,'LineWidth',2);
    yline(umin,':'); yline(umax,':'); xlabel('Time (s)'); ylabel('u'); grid on
end


function z = localEncoder(x,w)

h1 = max(w.W1*x+w.b1(:),0);
h2 = max(w.W2*h1+w.b2(:),0);
h3 = max(w.W3*h2+w.b3(:),0);
z = w.W4*h3+w.b4(:);
end


function [F,G] = predictionMatrices(A,B,N)
% Condense the augmented dynamics for the state and terminal costs.
n = size(A,1); m = size(B,2);
F = zeros(n*N,n); G = zeros(n*N,m*N);
for ip = 1:N
    rows = (ip-1)*n+(1:n);
    F(rows,:) = A^ip;
    for jp = 1:ip
        columns = (jp-1)*m+(1:m);
        G(rows,columns) = A^(ip-jp)*B;
    end
end
end


function [deltaUPlan,info] = solveDeltaUQp(free,G,stageRoot,terminalRoot,Rbar, ...
    uPrevious,umin,umax,inputAccumulator)
% Solve in QR-scaled coordinates for the sequence of input increments.
N = size(G,2);
Lq=blkdiag(stageRoot,terminalRoot); Lr=chol(Rbar);
costMatrix=[Lq*G;Lr];
[orthogonal,controlScale]=qr(costMatrix,0);
costOffset=[Lq*free;zeros(N,1)];
f=2*(orthogonal'*costOffset);

% Bound every absolute input uPrevious + cumsum(deltaUPlan).
Acons=inputAccumulator/controlScale;
lower=(umin-uPrevious)*ones(N,1); upper=(umax-uPrevious)*ones(N,1);
rowScale=max(abs(Acons),[],2);
assert(all(rowScale>0),'SetPoint:QpScaling','A constraint row lost its scale.');
Acons=Acons./rowScale; lower=lower./rowScale; upper=upper./rowScale;
scale=max(1,norm(f,inf));
prob=struct('qosubi',(1:N)','qosubj',(1:N)','qoval',(2/scale)*ones(N,1), ...
    'c',f/scale,'a',sparse(Acons),'blc',lower,'buc',upper, ...
    'blx',-inf(N,1),'bux',inf(N,1));
params=struct('MSK_DPAR_INTPNT_QO_TOL_PFEAS',1e-10, ...
    'MSK_DPAR_INTPNT_QO_TOL_DFEAS',1e-10,'MSK_DPAR_INTPNT_QO_TOL_REL_GAP',1e-10, ...
    'MSK_DPAR_INTPNT_CO_TOL_PFEAS',1e-10, ...
    'MSK_DPAR_INTPNT_CO_TOL_DFEAS',1e-10,'MSK_DPAR_INTPNT_CO_TOL_REL_GAP',1e-10);
primaryMessage='';
try
    [code,answer]=mosekopt('minimize echo(0)',prob,params);
catch exception
    code=nan; answer=struct(); primaryMessage=exception.message;
end
status='NO_SOLUTION';
if isfield(answer,'sol') && isfield(answer.sol,'itr'), status=answer.sol.itr.solsta; end
% UNKNOWN and missing/invalid candidates must also enter the fallback branch.
mosekUsable=ismember(code,[0 100006]) && strcmpi(status,'OPTIMAL');
if mosekUsable
    candidate=answer.sol.itr;
    mosekUsable=isfield(candidate,'xx') && isfield(candidate,'slc') && isfield(candidate,'suc') ...
        && numel(candidate.xx)==N && numel(candidate.slc)==size(Acons,1) ...
        && numel(candidate.suc)==size(Acons,1);
    if mosekUsable
        mosekUsable=all(isfinite([candidate.xx;candidate.slc;candidate.suc]));
    end
end
usedFallback=false; fallbackExitFlag=nan; solver='MOSEK';
if mosekUsable
    s=answer.sol.itr; scaledPlan=s.xx;
    deltaUPlan=controlScale\scaledPlan;
    uPlan=uPrevious+inputAccumulator*deltaUPlan;
    assert(all(isfinite(uPlan)),'SetPoint:QpValues','Invalid input plan.');
    violation=max([umin-uPlan;uPlan-umax]);
    gradient=(2*scaledPlan+f)/scale;
    dualTerm=Acons'*(s.suc-s.slc);
    stationarity=norm(gradient+dualTerm,inf)/max([1,norm(gradient,inf),norm(dualTerm,inf)]);
    complementarity=max(abs([s.slc.*(Acons*scaledPlan-lower); ...
        s.suc.*(upper-Acons*scaledPlan)]))/max(1,abs((scaledPlan'*scaledPlan+f'*scaledPlan)/scale));
    dualMinimum=min([s.slc;s.suc]);
else
    % Do not turn an UNKNOWN candidate into an applied control.
    violation=inf; stationarity=inf; complementarity=inf; dualMinimum=-inf;
end
if violation>1e-6 || stationarity>1e-6 || complementarity>1e-6 || dualMinimum < -1e-8
    % Solve the identical whitened QP if the primary solver is unusable.
    usedFallback=true; solver='quadprog';
    % Use MATLAB's implementation when a solver compatibility function shadows it.
    persistent nativeQuadprog
    if isempty(nativeQuadprog)
        previousPath=path;
        restorePath=onCleanup(@()path(previousPath));
        addpath(fullfile(matlabroot,'toolbox','optim','optim'),'-begin');
        nativeQuadprog=@quadprog;
        path(previousPath); clear restorePath
    end
    options=optimoptions('quadprog','Algorithm','active-set','Display','off', ...
        'OptimalityTolerance',1e-10,'ConstraintTolerance',1e-10,'MaxIterations',1000);
    initialDelta=zeros(N,1);
    initialDelta(1)=min(max(uPrevious,umin),umax)-uPrevious;
    feasiblePlan=controlScale*initialDelta;
    [scaledPlan,~,flag,~,lambda]=nativeQuadprog(2*eye(N),f,[Acons;-Acons],[upper;-lower], ...
        [],[],[],[],feasiblePlan,options);
    fallbackExitFlag=flag;
    if flag<=0 || numel(scaledPlan)~=N || any(~isfinite(scaledPlan))
        error('SetPoint:QpFallback', ...
            'Both QP solvers failed: MOSEK %g/%s; quadprog exit flag %d.',code,status,flag);
    end
    nc=size(Acons,1);
    s=struct();
    s.suc=lambda.ineqlin(1:nc)/scale;
    s.slc=lambda.ineqlin(nc+1:end)/scale;
    deltaUPlan=controlScale\scaledPlan;
    uPlan=uPrevious+inputAccumulator*deltaUPlan;
    violation=max([umin-uPlan;uPlan-umax]);
    assert(violation<=1e-6,'SetPoint:QpResidual','Refined plan violates input constraints.');
    gradient=(2*scaledPlan+f)/scale;
    dualTerm=Acons'*(s.suc-s.slc);
    stationarity=norm(gradient+dualTerm,inf)/max([1,norm(gradient,inf),norm(dualTerm,inf)]);
    complementarity=max(abs([s.slc.*(Acons*scaledPlan-lower); ...
        s.suc.*(upper-Acons*scaledPlan)]))/max(1,abs((scaledPlan'*scaledPlan+f'*scaledPlan)/scale));
    dualMinimum=min([s.slc;s.suc]);
end
if stationarity>1e-6 || complementarity>1e-6 || dualMinimum < -1e-8
    error('SetPoint:QpKkt','QP KKT failed: stationarity %g, complementarity %g, dual %g.', ...
        stationarity,complementarity,dualMinimum);
end
weightedError=Lq*(free+G*deltaUPlan);
numStageRows=size(stageRoot,1);
liftCost=norm(weightedError(1:numStageRows))^2;
terminalCost=norm(weightedError(numStageRows+1:end))^2;
inputCost=norm(Lr*deltaUPlan)^2;
directCost=liftCost+terminalCost+inputCost;
constant=costOffset'*costOffset;
quadraticTerm=scaledPlan'*scaledPlan; linearTerm=f'*scaledPlan;
costBackwardError=abs(quadraticTerm+linearTerm+constant-directCost)/ ...
    max([1,abs(quadraticTerm),abs(linearTerm),abs(constant)]);
assert(costBackwardError<=1e-10,'SetPoint:Cost','Whitened and direct objectives disagree.');
info=struct('status','OPTIMAL','solver',solver,'usedFallback',usedFallback, ...
    'primaryStatus',status,'primaryReturnCode',code,'primaryMessage',primaryMessage, ...
    'fallbackExitFlag',fallbackExitFlag,'cost',directCost,'inputIncrementCost',inputCost, ...
    'liftCost',liftCost,'terminalCost',terminalCost, ...
    'inputPlan',uPlan,'deltaInputPlan',deltaUPlan, ...
    'costBackwardError',costBackwardError, ...
    'returnCode',code,'stationarityResidual',stationarity, ...
    'complementarityResidual',complementarity,'controlScaleCondition',rcond(controlScale));
end


function [P,info] = augmentedTerminalWeight(A,B,Q,R,eta,reference,umin,umax,cfg)
% The homogeneous error model is used for the LMI. MPC predicts eta directly,
% which retains the affine reference residual even when the target is inexact.
n = size(A,1);
P = nan(n);
e = eta-reference;
uReference = reference(end);
headroom = min(umax-uReference,uReference-umin);
inputSelector = [zeros(1,n-1) 1];
info = struct('success',false,'problem',nan,'message','','F',nan(1,n), ...
    'gamma',nan,'uReference',uReference,'inputHeadroom',headroom,'worstInput',nan, ...
    'relativeDecayResidual',nan,'equilibriumResidual',norm(A*reference-reference));

try
    Pseed = Q+1e-6*eye(n);
    if exist('idare','file')~=0
        try
            [candidate,~,~,seedInfo] = idare(A,B,Pseed,R,[],[]);
            if seedInfo.Report==0 && ~isempty(candidate) && all(isfinite(candidate(:)))
                candidate = (candidate+candidate')/2;
                [~,flag] = chol(candidate);
                if flag==0, Pseed = candidate; end
            end
        catch
            % The Riccati solution is only used for numerical scaling.
        end
    end
    feedbackSeed = -((R+B'*Pseed*B)\(B'*Pseed*A));
    costScale = max([e'*Pseed*e,cfg.PositiveMargin*norm(Pseed,2),cfg.PositiveMargin]);
    T = sqrt(costScale)*(chol(Pseed)\eye(n));
    inputScale = sqrt(costScale/R);
    As = T\(A*T);
    Bs = (T\B)*inputScale;
    es = T\e;
    Ks = feedbackSeed*T/inputScale;
    invT = T\eye(n);

    % Q penalizes only the lifted state. Its last diagonal entry is zero.
    Lq = chol(Q(1:end-1,1:end-1))*T(1:end-1,:)/sqrt(costScale);
    nq = size(Lq,1);
    lr = sqrt(R/costScale)*inputScale;
    S = sdpvar(n,n,'symmetric');
    gamma = sdpvar(1,1);
    if headroom==0
        % At a saturated target, delta u cancels the previous input error.
        Ks = -inputSelector*T/inputScale;
        Yd = zeros(1,n);
    else
        Yd = sdpvar(1,n,'full');
    end
    Y = Yd+Ks*S;
    transition = (As+Bs*Ks)*S+Bs*Yd;
    decay = [S transition' (Lq*S)' (lr*Y)'; ...
        transition S zeros(n,nq) zeros(n,1); ...
        Lq*S zeros(nq,n) gamma*eye(nq) zeros(nq,1); ...
        lr*Y zeros(1,n) zeros(1,nq) gamma];
    constraints = [S>=cfg.PositiveMargin*(invT*invT'), ...
        gamma>=cfg.PositiveMargin/costScale,[1 es';es S]>=0,decay>=0];
    if headroom>0
        % u-uReference = (inputSelector+F)*e when delta u = F*e.
        Hinput = (inputSelector*T*S+inputScale*Y)/headroom;
        constraints = [constraints,[1 Hinput;Hinput' S]>=0];
    end
    options = sdpsettings('solver','mosek','verbose',cfg.SdpVerbose, ...
        'mosek.MSK_DPAR_INTPNT_CO_TOL_PFEAS',cfg.SdpTolerance, ...
        'mosek.MSK_DPAR_INTPNT_CO_TOL_DFEAS',cfg.SdpTolerance, ...
        'mosek.MSK_DPAR_INTPNT_CO_TOL_REL_GAP',cfg.SdpTolerance);
    sol = optimize(constraints,gamma,options);
    info.problem = sol.problem;
    info.message = sol.info;
    if sol.problem~=0, return; end

    Sv = value(S); Sv = (Sv+Sv')/2;
    gv = value(gamma);
    assert(all(isfinite(Sv(:))) && isfinite(gv) && gv>0, ...
        'SetPoint:AugmentedLmiValues','Invalid solver values.');
    [~,flag] = chol(Sv);
    assert(flag==0 && rcond(Sv)>=1e-12, ...
        'SetPoint:AugmentedLmiCondition','Scaled S is ill-conditioned.');
    candidateP = costScale*(T'\((gv*(Sv\eye(n)))/T));
    candidateP = (candidateP+candidateP')/2;
    assert(all(isfinite(candidateP(:))), ...
        'SetPoint:AugmentedLmiValues','Nonfinite terminal matrix.');
    [~,flag] = chol(candidateP);
    assert(flag==0,'SetPoint:AugmentedLmiWeight','Terminal weight is not positive definite.');
    if headroom==0
        feedback = -inputSelector;
    else
        Yv = value(Yd);
        assert(all(isfinite(Yv(:))),'SetPoint:AugmentedLmiValues','Invalid feedback values.');
        feedback = inputScale*((Yv/Sv+Ks)/T);
    end

    Acl = A+B*feedback;
    nextWeight = Acl'*candidateP*Acl;
    inputWeight = R*(feedback'*feedback);
    residual = candidateP-nextWeight-Q-inputWeight;
    residual = (residual+residual')/2;
    residualScale = max([1,norm(candidateP,2),norm(nextWeight,2),norm(Q,2),norm(inputWeight,2)]);
    stateMargin = min(eig([1 es';es Sv]));
    info.relativeDecayResidual = min(eig(residual))/residualScale;
    assert(info.relativeDecayResidual>=-cfg.ResidualTolerance ...
        && stateMargin>=-cfg.ResidualTolerance*max(1,norm(Sv,2)), ...
        'SetPoint:AugmentedLmiResidual','Decay or state residual failed.');
    inputMap = (inputSelector+feedback)*T;
    info.worstInput = sqrt(max(0,inputMap*Sv*inputMap'));
    assert(info.worstInput<=headroom+1e-6*max(1,headroom), ...
        'SetPoint:AugmentedLmiInput','Absolute input bound failed.');

    P = candidateP;
    info.F = feedback;
    info.gamma = costScale*gv;
    info.success = true;
catch exception
    info.message = exception.message;
end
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
