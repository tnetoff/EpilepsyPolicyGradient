% Script that runs the Least Squares Natural Policy Gradient algorithm. 
%
%
% Written by:
% Vivek Nagaraj
% PhD Candidate, Graduate Program in Neuroscience
% University of Minnesota, Twin-Cities
clc; clear;

% Simulation Parameters
param.fs = 1000;  % Sampling rate
param.Ttotal = 5000; % Total simulation time in seconds
param.BlockDur = 5; % Amount of time each action will be applied (seconds)
param.BlockTime = param.BlockDur*param.fs; % Amount of time between action selections in seconds
param.StimStart = 1; % When to start choosing actions and stimulating in seconds
param.SE = param.StimStart; % Time from end of simulation to stop stimulation
param.NumBlks = 1; % Number of times to take gradient sample for each parameter combination
param.StartGradientCalc = 50;

% learning rate parameter:
param.lr_mu = (1/(0.2+1));%0.05; 
param.lr_sigma = (1/(100+1));%0.001;
% param.lr_params = 0.2;
param.beta = 0.99;

% Epileptor parameter x0<=2.91 induces seizures
param.x0 = 2.92;

% Gaussian distribution stimulation parameters
param.Amp_mu =  1e-5; % Mean Stimulation amplitude for z variable
param.ISI_mu = log(1000); % Mean Interstimulus Interval
param.ISI_SD = log(1.9); % SD ISI

NN = 2; % Number of parameters (for plots below)

% Costs
param.CostWeightfreq = 0; 
param.CostWeightamp = 0;

%% Run multiple simulations
Sims = 10;
mu = zeros(Sims,1);
sd = zeros(Sims,1);
cost_change = zeros(Sims,1);
figure(101);clf;
figure(102);clf;
val = 0;
for iter = 1:Sims
    val = val+1;
    [C_func_val,theta,~,~,~,~,~] = Epileptor_LSNatGrad_gauss(param);
    mu(iter) = theta(1,end-1);
    sd(iter) = theta(2,end-1);
    figure(101); hold all; plot(C_func_val+val); hold off;
    figure(102); hold all; plot(exp(theta(1,:))); hold off;
    cost_change(iter) = (mean(C_func_val(end-10:end)) - ...
        mean(C_func_val(param.StartGradientCalc:param.StartGradientCalc+10))) ./...
        mean(C_func_val(param.StartGradientCalc:param.StartGradientCalc+10));
end

figure(1);clf;
boxplot(exp(mu),'Notch','on','Labels',{'Mean'},'Whisker',1);
figure(2);clf;
boxplot(exp(sd),'Notch','on','Labels',{'Standard Deviation'},'Whisker',1);
figure(3);clf;
boxplot(C_func_val,'Notch','on','Labels',{'Cost Function'},'Whisker',1);
