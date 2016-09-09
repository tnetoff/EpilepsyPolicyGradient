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
param.BlockDur = 10; % Amount of time each action will be applied (seconds)
param.BlockTime = param.BlockDur*param.fs; % Amount of time between action selections in seconds
param.StimStart = 1; % When to start choosing actions and stimulating in seconds
param.SE = param.StimStart; % Time from end of simulation to stop stimulation
param.NumBlks = 1; % Number of times to take gradient sample for each parameter combination
param.StartGradientCalc = 100;

% learning rate parameter:
param.lr_mu = (1/(0.2+1));%0.05; 
param.lr_sigma = (1/(100+1));%0.001;
% param.lr_params = 0.2;
param.beta = 0.9999;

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

%% Run simulation 
  
%[C_func_val,theta,grad,stimulation,sISIy,LFP,U] = Epileptor_NatGrad_gauss(param);
[C_func_val,theta,grad,stimulation,sISI,LFP,U] = Epileptor_LSNatGrad_gauss(param);
% Time and index points when stimulation is applied
time = linspace(0,param.Ttotal,param.Ttotal*param.fs);
indxs = param.StimStart:length(C_func_val)-param.SE;


%% Plotting
% Plot Cost Function Value

figure(1);clf;
plot(C_func_val);
hold all;
line([param.StimStart param.StimStart],...
    [0 max(C_func_val(indxs))],...
    'Color','g','LineWidth',2);
line([length(C_func_val)-param.SE length(C_func_val)-param.SE],...
    [0 max(C_func_val(indxs))],...
    'Color','r','LineWidth',2);
hold off;
xlabel('Iteration Number','FontSize',16);
title('Cost Function Value','FontSize',16);
axis tight;


% Plot Gradients
figure(2);clf;
ylabels_str = cell(NN,1);
ylabels_str{1} = 'ISI (mu)';
ylabels_str{2} = 'ISI (SD)';

for i = 1:NN
    ax(i) = subplot(NN,1,i);
    plot(grad(i,:)');
    hold all;
    line([param.StimStart param.StimStart],...
        [min(grad(i,indxs)) max(grad(i,indxs))],'Color','g');
    line([length(grad(i,:))-param.SE length(grad(i,:))-param.SE],...
        [min(grad(i,indxs)) max(grad(i,indxs))],'Color','r');
    line([param.StartGradientCalc param.StartGradientCalc],...
        [min(grad(i,indxs)) max(grad(i,indxs))],'Color','y');
    hold off;
    axis tight;
    ylabel(ylabels_str{i},'FontSize',14);
    if(i==1)
        title('Gradients for each parameter','FontSize',16);
    end
    if(i==2)
        xlabel('Iteration Number','FontSize',16);
    end
end
linkaxes(ax,'x');

% Calculate Slope
% slope = [C_func_val(sISI-param.ISI_mu)];
% figure(7);clf;plot(slope)

% Plot Parameters
figure(3);clf;

for i = 1:NN+1
    if(i==1)
        ax(i) = subplot(NN+1,1,i);
        plot(sISI);
        ylabel('Stimulation ISI','FontSize',16);
    else
    ax(i) = subplot(NN+1,1,i);
    plot(exp(theta(i-1,:))');
    hold all;
    line([param.StimStart param.StimStart],...
        [min(theta(i-1,indxs)) max(theta(i-1,indxs))],'Color','g');
    line([length(theta(i-1,:))-param.SE length(theta(i-1,:))-param.SE],...
        [min(theta(i-1,indxs)) max(theta(i-1,indxs))],'Color','r');
    line([param.StartGradientCalc param.StartGradientCalc],...
        [min(theta(i-1,indxs)) max(theta(i-1,indxs))],'Color','y');
    hold off;
    ylabel(ylabels_str{i-1},'FontSize',14);
    end
    if(i==1)
        title('Value of Each Parameter','FontSize',15);
    end
    if(i==3)
        xlabel('Iteration Number','FontSize',16);
    end
end
linkaxes(ax,'x');

% Plot LFP and Stimulation times
figure(4);clf;
aX(1) = subplot(2,1,1);
plot(time,LFP);
title('LFP','FontSize',16);
ylabel('Amplitude (A.U.)','FontSize',16);
aX(2) = subplot(2,1,2);
plot(time,stimulation);
title('Stimulation','FontSize',16);
ylabel('Amplitude (A.U.)','FontSize',16);
xlabel('Time (s)','FontSize',16);
linkaxes(aX,'x');

% Plot stimulation frequencies 
% figure(5);clf;
% hold all;
% count = 1;
% nblks = 200;
% for i = 1:length(sISI)/nblks
%    plot(theta(1,count:count+nblks),log(sISI(count:count+nblks)),'*');
%    if(i==1)
%        count = count + nblks - 1;
%    else
%        count = count + nblks;
%    end
% end
% hold off;
% xlabel('Jittered Stimulus ISI (ms)','FontSize',16);
% ylabel('Mean ISI (ms)','FontSize',16);
% legend('First','Second','Third','Fourth','Fifth');

%%
% theta20 = load('mu20theta.mat');
% theta200 = load('mu200theta.mat');
% 
% %%
% Cfunc = zeros(length(LFP),1);
% isi1000 = zeros(length(LFP),1);
% isi200 = zeros(length(LFP),1);
% isi20 = zeros(length(LFP),1);
% S = 1;
% E = param.BlockTime;
% for i = 1:length(C_func_val)
%     Cfunc(S:E) = C_func_val(i); 
%     isi1000(S:E) = theta(1,i); 
%     isi200(S:E) = theta200.theta(1,i); 
%     isi20(S:E) = theta20.theta(1,i); 
%     S = E + 1;
%     E = S + param.BlockTime - 1;
% end
% 
% figure(1100);clf;
% axs(1) = subplot(3,1,1);
% plot(time,Cfunc,'k');
% ylabel('Cost','FontSize',20);
% set(gca,'XTick',[]);
% ylim([0 0.5]);
% axs(2) = subplot(3,1,2);
% plot(time,LFP,'k');
% ylabel('LFP','FontSize',20);
% set(gca,'XTick',[]);
% axs(3) = subplot(3,1,3);
% plot(time,1./(1e-3.*exp(isi1000)),time,1./(1e-3.*exp(isi200)),time,1./(1e-3.*exp(isi20)),'LineWidth',3);
% ylabel('ISI (ms)','FontSize',20);
% xlabel('Time (s)','FontSize',20);
% ylim([0 50]);
% linkaxes(axs,'x');
% 
