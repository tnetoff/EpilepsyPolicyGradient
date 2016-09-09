function [C_func_val,theta,grad,stimulation,stimulation_ISIs,LFP,U] = Epileptor_NatGrad_gauss(param)
% Natural Policy Gradient algorithm finds optimal frequency to suppress
% Epileptiform activity in the Epileptor computational model. 
%
%
% Written by:
% Vivek Nagaraj
% PhD Candidate, Graduate Program in Neuroscience
% University of Minnesota, Twin-Cities

%% Sampling and integration settings
tic; 
disp('Beginning Simulation...');
fs = param.fs; ts = 1/fs;
maxNTimesteps = param.Ttotal/ts;
scale = 2*sqrt(ts); % Scaling factor for integration

%% Eileptor code
% Epileptor parameters
y0 = 1;
taux = 0.025; % x1 and x2 variable time constant
tau0 = 400;
tau1 = 0.025;
tau2 = 0.05;
Irest1 = 3.1;
Irest2 = 0.45;
Ep_gamma = 0.01;

x1 = 0.022;
y1 = 0.91;
z = 3.84;
x2 = -1.11;
y2 = 0.73;
u = zeros;
x0 = param.x0;

%% filters for data
bpl_2 = 7; bph_2 = 20; % CostFunc filter
[hb,ha]=butter(1,[bpl_2/(fs/2) bph_2/(fs/2)],'bandpass','z');
tauFilt=exp(-1/1000); % Smoothing originally set at (-1/5000)
tauNorm = 1/(1-tauFilt);

% Initializations
filtLFP=0;
smoothLFPPower = 0;

%% Stimulus timing initializtions
BlockTime = param.BlockTime;
NextBlockTime = BlockTime;
StartGradientCalc = param.StartGradientCalc*BlockTime;
StimStartTime = param.StimStart*BlockTime;
StimEnd = param.Ttotal*param.fs - BlockTime*param.SE;
NextPulseTime =StimStartTime;
NStim=ceil(maxNTimesteps/BlockTime);

%% Simulation Parameters and Initializations
% Allocating memory
LFP = zeros(maxNTimesteps,1);
Z = zeros(maxNTimesteps,1);
U = zeros(maxNTimesteps,1);
stimulation = zeros(maxNTimesteps,1);
C_func_val = zeros(NStim,1); 
stimulation_ISIs = zeros(NStim,1); 
grad = zeros(2,NStim); % store gradient values for each window
theta = zeros(2,NStim); % store parameter updates for each window

% Parameters
lr_mu = param.lr_mu;
lr_sigma = param.lr_sigma;
beta = param.beta;
CWf = param.CostWeightfreq;
CWa = param.CostWeightamp;

% Initial conditions
theta(1,1:param.StartGradientCalc+1) = param.ISI_mu;
theta(2,1:param.StartGradientCalc+1) = param.ISI_SD;
sISI = lognrnd(param.ISI_mu,param.ISI_SD); % Jitter stimulation frequency
sAmp = param.Amp_mu;
tsi=3;
sumC=0;

% Counters
StimBlockNum  = 1; 

%% Simulation

while tsi < maxNTimesteps;   % Total Simulation Time Count
    while((tsi<NextBlockTime)&&(tsi<maxNTimesteps));
        %%%%%%%%%%%%%%%%%%%% Integrate Epileptor %%%%%%%%%%%%%%%%%%%%%%%%%%
        %%%%%%%%%%% Run the simulation up to the next Stim Block %%%%%%%%%%
        
        if (x1>=0)
            output1 = (x2 - 0.6*(z-4)^2)*x1;
        else
            output1 = x1^3 - 3*x1^2;
        end
        
        if (x2 >= -0.25)
            output2 = 6*(x2+0.25);
        else
            output2 = 0;
        end
        
        % Integrate State Variables
        x1 = x1+ts*(y1 - output1 -z + Irest1)/taux;
        x2 = x2+ts*(-y2 + x2 - x2.^3 + Irest2 + 1.8*u - ...
            0.3*(z-3.5))/taux + 0.05*randn()*scale; 
        
        h = x0 + (10./(1+exp((-x1-.5)/0.1)));
        z = z+(ts/tau0)*(h-z);
        u = u-ts*Ep_gamma*(u-0.1*x1)/taux;
        
        y1 = y1+(ts/tau1)*(y0 - 5*(x1.^2) - y1);
        y2 = y2+(ts/tau2)*(-y2 + output2) + 0.05*randn()*scale; 
        
        % Store values
        LFP(tsi)=-x1+x2;
        Z(tsi) = z;
        U(tsi) = u;
        
        %%%%%%%%%%%%%%%%%%%%%%%%% STIMULATOR %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
        stimulation(tsi) = 0;
        if(tsi>NextPulseTime)&&(tsi<StimEnd);
            stimulation(tsi) = sAmp;
            z = z;% + stimulation(tsi);

            NextPulseTime = NextPulseTime+ceil(sISI*1e-3*fs);
        end
        
        %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
        %%%%%%%%%%%%%% Filter Data and Calculate CostFunc %%%%%%%%%%%%%%%%%%%
        % Cheby Bandpass filter 
        filtLFPlast=filtLFP;
        filtLFP=-ha(2)*filtLFP -ha(3)*filtLFPlast...
            +hb(1)*LFP(tsi)+hb(2)*LFP(tsi-1)+hb(3)*LFP(tsi-2);
        
        % Smoothing Filter
        smoothLFPPower= filtLFP*filtLFP/tauNorm+ tauFilt*smoothLFPPower;
               
        % Sum Cost and Squared cost values
        sumC=sumC+smoothLFPPower;    
        
        % Calculate Cost       
        stim_cost = (CWf * 1/exp(theta(1,StimBlockNum))) + (CWa * sAmp^2);
        C = sumC + stim_cost; 
     
        tsi=tsi+1; % Advance time step
    end;
       
    %%%%%%%%%%%%%%% Compute Gradient over window %%%%%%%%%%%%%%%
    if(tsi>StartGradientCalc) && (tsi<StimEnd)
        % Initialize gradient and parameter vectors
        G = zeros(2,1); 
        T = theta(:,StimBlockNum);
        
        % Calculate scaled (inv fisher) log likelihood
        M = [(log(sISI) - theta(1,StimBlockNum));...
            0.5 * (((log(sISI) - theta(1,StimBlockNum))^2/theta(2,StimBlockNum)) - theta(2,StimBlockNum))];
        
        % Adaptive learning rate         
        Count = (StimBlockNum - param.StartGradientCalc);       
        lr_mu_new = (lr_mu-0.01)*beta^Count + 0.01;
        lr_sigma_new = (lr_sigma-0.0001)*beta^Count + 0.0001;
        
        % Compute gradient over samples within the window  
%         G(1) = G(1) + lr_mu_new .* (C .* M(1)); % Mu Gradient
%         G(2) = G(2) + lr_sigma_new .* (C .* M(2)); % SD Gradient
        G(1) = (1-lr_mu_new) * grad(1,StimBlockNum) + lr_mu_new .* (C .* M(1)); % Mu Gradient
        G(2) = (1-lr_sigma_new) * grad(2,StimBlockNum) + lr_sigma_new .* (C .* M(2)); % SD Gradient       
        T(1) = T(1) - lr_mu_new .* grad(1,StimBlockNum); % Mu Parameter update
        T(2) = T(2) - lr_sigma_new .* grad(2,StimBlockNum); % SD Parameter update        
        
        %%%%%%%%%%% Code to Limit Magnitude of Parameter Change %%%%%%%%%%%
%                     DeltaMu = lr_mu_new .* grad(1,StimBlockNum);
%                     if(abs(DeltaMu/T(1))<0.05)
%                         T(1) = T(1) - DeltaMu; % Parameter update
%                     else
%                         T(1) = T(1)*(1+sign(DeltaMu)*0.05); % Parameter update
%                     end;
%                     DeltaSigma = lr_sigma_new .* grad(2,StimBlockNum);
%                     if(abs(DeltaSigma/T(2))<0.05)
%                         T(2) = T(2) - DeltaSigma; % Parameter update
%                     else
%                         T(2) = T(2)*(1+sign(DeltaSigma)*0.05); % Parameter update
%                     end
        %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
        
        % Gradient for the "window" is the final gradient over the samples
        grad(:,StimBlockNum + 1) = G;
        % Update the parameters
        theta(:,StimBlockNum + 1) = T; 

        % Jitter the ISI
        sISI = lognrnd(theta(1,StimBlockNum + 1),theta(2,StimBlockNum + 1));
       
        % Save ISI
        stimulation_ISIs(StimBlockNum + 1) = sISI;
    end
    sumC = 0;
    C_func_val(StimBlockNum) = C; % Save CostFunc value
    
    %%%%%%%%%%%%%%%%%%%%% Update Time Step %%%%%%%%%%%%%%%%%%%%%%%
    StimBlockNum = StimBlockNum + 1;
    NextBlockTime = NextBlockTime + BlockTime; %select next stim time;    

end % end timestep loop ...

toc
StimulationTime = datestr(now);
StimulationTime