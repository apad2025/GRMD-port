%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% Code: Function to perform fat-water separation using a modified version
% of the graph-cut method (Hernando et al. doi: 10.1002/mrm.22177)
% Copyright Jorge Campos 2025 - MIT License
%
% This code uses tools from the ISMRM fat-water toolbox. For this code to
% work, make sure to include the toolbox in matlab's directory.
% Phantom data was acquired in a 3T Philips scanner. Data was acquired
% enabling 'Delayed Reconstruction'

% This code uses an phase unwrapping (used only to display some results
% without phase wraps). Performing phase unwrapping is optional, but if
% used, include in the code directory the function
% 'qualityGuidedUnwrapping' from ortier and Levesque, DOI 10.1002/mrm.26989, 2017, https://gitlab.com/veronique_fortier/Quality_guided_unwrapping

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%

function outParams = Function_Bipolar_GC(imDataParams, algoParams , vec_slices, VERBOSE)

%% Evaluate & pull input parameters
% Check validity of params, and set default algorithm parameters if not provided
[validParams,algoParams] = checkParamsAndSetDefaults_graphcut_Bipolar_GC(imDataParams,algoParams,vec_slices);
if validParams==0
    disp('Exiting -- data not processed');
    outParams = [];
    return
end

% if nargin < 4 || algoParams.parallel
if nargin < 4
    VERBOSE = false;
end

% The size of the input signal needs to be [3D 1 #echoes], the ones is to
% represent that the signal corresponds to a single coil (or coil combined
% image) or [3D #coils #echoes] if coil combination is performed before the
% fat-water separation
imDataParams.deltaF = [0; algoParams.gyro*(algoParams.species(2).frequency(:) - algoParams.species(1).frequency(1))*(imDataParams.FieldStrength)];

%%% Signal for the acquisition with bipolar gradients and without any correction

% If PrecessionIsClockwise=1 the data is loaded without any modification.
% If PrecessionIsClockwise=-1 data is changed to follow a consistent
% convention for the sign of the phase:
% Complex conjugat of data is used and code set imDataParams.PrecessionIsClockwise = 1
if imDataParams.PrecessionIsClockwise < 0
    imDataParams.images = conj(imDataParams.images);
    imDataParams.PrecessionIsClockwise = 1;
end

input_signal_bipolar_RO = imDataParams.images;

%%% Matrix size and number of voxels

matrix_size = size(input_signal_bipolar_RO);
nSlices = numel(vec_slices);
numvox = prod([matrix_size(1:2) nSlices]); % only the slices in vec_slices are corrected

%%% Number of echoes

numte = matrix_size(5);

%%% Echo times for the full bipolar dataset

TEs_bipolar = imDataParams.TE;

%%% Binary mask for fat water separation

mask = imDataParams.mask_fwseparation;

% Generate logical mask same size as data
if isscalar(mask) && mask==1
    mask = true(matrix_size(1:3));
    imDataParams.mask_fwseparation = mask;
end

%%% Set MAX_STALLEDITERS
MAX_STALLEDITERS_bipolar = algoParams.MAX_STALLEDITERS_bipolar;
MAX_STALLEDITERS = algoParams.MAX_STALLEDITERS;

%% Memory allocation

% Field maps and R2 star maps
Water_bipolar_odd = zeros(matrix_size(1:3));
% residual = zeros([algoParams.NUM_FMS, matrix_size(1:3)]);
if algoParams.parallel
    Water_bipolar_odd = cell(matrix_size(3),1);
    for kk = vec_slices
        Water_bipolar_odd{kk} = zeros(matrix_size(1:2));
    % residual = squeeze(mat2cell(residual, algoParams.NUM_FMS, matrix_size(1), matrix_size(2), ones([matrix_size(3),1])));
    end
end

Fat_bipolar_odd = Water_bipolar_odd;

Water_bipolar_even = Water_bipolar_odd;
Fat_bipolar_even = Water_bipolar_odd;

FieldMap_DualGC = Water_bipolar_odd;
R2_DualGC = Water_bipolar_odd;

Water_unipolar = Water_bipolar_odd;
Fat_unipolar = Water_bipolar_odd;
FieldMap_unipolar = Water_bipolar_odd;
R2_unipolar = Water_bipolar_odd;

% Iteration counts, one entry per slice. Slices outside vec_slices stay NaN so
% that a job-array save can be told apart from a slice that converged instantly.
GCsteps_bipolar = nan(matrix_size(3),1);
GCsteps = GCsteps_bipolar;
if algoParams.DO_OT
    OTiters = GCsteps_bipolar;
end

%% Parallel pool sized to the SLURM allocation
if algoParams.parallel
    % Use one fewer worker than allocated cores in SLURM script
    nWorkers = 25;

    delete(gcp('nocreate'));
    c = parcluster('local');

    % fix queue issue
    jobid = getenv('SLURM_JOB_ID');
    if ~isempty(jobid)
        storage = fullfile(tempdir, ['matlab_pool_' jobid]);
        if ~exist(storage, 'dir')
            mkdir(storage);
        end
        c.JobStorageLocation = storage;
    end
    c.NumWorkers = max(c.NumWorkers, nWorkers);
    % Must be process pool because graph-cut solver calls max_flow MEX
    % which is unsupported by threads
    parpool(c, nWorkers);
end

%% Fat-water separation for odd and even echoes
% Temporarily set MAX_STALLEDITERS
algoParams.MAX_STALLEDITERS = MAX_STALLEDITERS_bipolar;

if VERBOSE
    fprintf('\nFat-water separation for odd and even echo datasets slice ');
end

if algoParams.parallel
    % assign only the relevant indexed parameters to each tmp worker
    imDataParams_cell = Water_bipolar_odd;
    for kk = vec_slices
        imDataParams_cell{kk} = imDataParams;
        imDataParams_cell{kk}.images = imDataParams.images(:,:,kk,:,:);
        imDataParams_cell{kk}.mask = mask(:,:,kk);
        imDataParams_cell{kk}.sliceofint = kk;
    end
    GCsteps_bipolar = mat2cell(GCsteps_bipolar,ones(matrix_size(3),1));

    parfor kk = vec_slices
        outParams_bipolar = Function_i2cm1i_3pluspoint_hernando_Bipolar_GC(imDataParams_cell{kk}, algoParams, VERBOSE);
    
        Water_bipolar_odd{kk} = outParams_bipolar.species(1).amps;
        Fat_bipolar_odd{kk} = outParams_bipolar.species(2).amps;
    
        Water_bipolar_even{kk} = (outParams_bipolar.species(3).amps);
        Fat_bipolar_even{kk} = (outParams_bipolar.species(4).amps);
    
        FieldMap_DualGC{kk} = outParams_bipolar.fieldmap;
        R2_DualGC{kk} = outParams_bipolar.r2starmap;
        % residual{kk} = outParams_GC.residual;
        GCsteps_bipolar{kk} = outParams_bipolar.GCsteps;
    end

    % Extract from cell arrays
    Water_bipolar_odd_cell = Water_bipolar_odd; Water_bipolar_odd = zeros(matrix_size(1:3));
    Fat_bipolar_odd_cell = Fat_bipolar_odd; Fat_bipolar_odd = Water_bipolar_odd;
    Water_bipolar_even_cell = Water_bipolar_even; Water_bipolar_even = Water_bipolar_odd;
    Fat_bipolar_even_cell = Fat_bipolar_even; Fat_bipolar_even = Water_bipolar_odd;
    FieldMap_DualGC_cell = FieldMap_DualGC; FieldMap_DualGC = Water_bipolar_odd;
    R2_DualGC_cell = R2_DualGC; R2_DualGC = Water_bipolar_odd;
    for kk = vec_slices
        Water_bipolar_odd(:,:,kk) = Water_bipolar_odd_cell{kk};
        Fat_bipolar_odd(:,:,kk) = Fat_bipolar_odd_cell{kk};
        Water_bipolar_even(:,:,kk) = Water_bipolar_even_cell{kk};
        Fat_bipolar_even(:,:,kk) = Fat_bipolar_even_cell{kk};
        FieldMap_DualGC(:,:,kk) = FieldMap_DualGC_cell{kk};
        R2_DualGC(:,:,kk) = R2_DualGC_cell{kk};
    end
    GCsteps_bipolar = cell2mat(GCsteps_bipolar);
    clear Water_bipolar_odd_cell Fat_bipolar_odd_cell Water_bipolar_even_cell Fat_bipolar_even_cell FieldMap_DualGC_cell R2_DualGC_cell

else
    for kk = vec_slices

        if VERBOSE
            fprintf([num2str(kk) ', ']);
        end

        imDataParams.sliceofint = kk;
        outParams_bipolar = Function_i2cm1i_3pluspoint_hernando_Bipolar_GC(imDataParams, algoParams, VERBOSE);

        Water_bipolar_odd(:,:,kk) = outParams_bipolar.species(1).amps;
        Fat_bipolar_odd(:,:,kk) = outParams_bipolar.species(2).amps;

        Water_bipolar_even(:,:,kk) = (outParams_bipolar.species(3).amps);
        Fat_bipolar_even(:,:,kk) = (outParams_bipolar.species(4).amps);

        FieldMap_DualGC(:,:,kk) = outParams_bipolar.fieldmap;
        R2_DualGC(:,:,kk) = outParams_bipolar.r2starmap;
        % residual(:,:,:,kk) = outParams_GC.residual;

        GCsteps_bipolar(kk) = outParams_bipolar.GCsteps;
    end
end

% Reset MAX_STALLEDITERS
algoParams.MAX_STALLEDITERS = MAX_STALLEDITERS;

%% Fat and water fraction masks generation

slice_image = algoParams.slice_image;

[c_ff, c_wf] = Function_Fat_Quantification_Bipolar_GC(Fat_bipolar_odd, Water_bipolar_odd);

c_ff = c_ff.*mask(:,:,:);
c_ff(c_ff>=1) = 1;
c_ff(c_ff<=0) = 0;

c_wf = c_wf.*mask(:,:,:);
c_wf(c_wf>=1) = 1;
c_wf(c_wf<=0) = 0;

if algoParams.plot_debug
% Plot to show the initial estimation of the fat fraction
    
    figure(101)
   
    if algoParams.crameri_colormap 
        colormap_plot = crameri('-lajolla');
    else
        colormap_plot = colormap("hot");
    end

    fp(1) = subplot(1,2,1);
    fig_imag = c_wf(:,:,slice_image);
    imagesc(fig_imag)
    axis image
    axis off
    clim([0 1])
    colormap(fp(1),colormap_plot);
    title('Initial Water Map')

    fp(2) = subplot(1,2,2);
    fig_imag = c_ff(:,:,slice_image);
    imagesc(fig_imag)
    axis image
    axis off
    clim([0 1])
    colormap(fp(2),colormap_plot);
    title('Initial Fat Map')
end


ff = zeros(size(c_ff));
wf = ff;

% Generate simple SNR mask
mag = squeeze(sqrt(sum(abs(input_signal_bipolar_RO).^2, [4 5])));
if isfield(algoParams, 'snr_thresh')
    % Threshold supplied by the caller, so that slices corrected in separate
    % jobs all share the same volume-wide value
    snr_thresh = algoParams.snr_thresh;
else
    mask_SNR = mask & mag>0.1*max(mag(:));
    snr_thresh = prctile(mag(mask_SNR),25);
end

ff_DualGC = abs(Fat_bipolar_odd)./(abs(Water_bipolar_odd) + abs(Fat_bipolar_odd));
wf_DualGC = abs(Water_bipolar_odd)./(abs(Water_bipolar_odd) + abs(Fat_bipolar_odd));
thresh = wf_DualGC>0.15 & ff_DualGC>0.15 & mag>snr_thresh;

% Evaluate pixel against SNR & extreme fraction threshold
ff(thresh) = c_ff(thresh);
wf(thresh) = c_wf(thresh);

% Binary assignment for those outside threshold
ff(~thresh & c_ff>=algoParams.weight) = 1;
wf(~thresh & c_ff<algoParams.weight) = 1;

ff = ff.*mask;
wf = wf.*mask;

%% Soft SNR gates for the phi/eps inverse problem
% The inverse problem further down combines a water-derived and a fat-derived
% estimate of the bipolar phase error, weighted by wf and ff. Those are
% fractions summing to one, so a species keeps its share of the weight even
% once its own amplitude has fallen to the noise floor of the odd/even fit, at
% which point its phase carries no information. Each equation is therefore
% additionally gated by the SNR of the species it was derived from.
%
% The gate is a smooth function of SNR and is ~1 whenever a species sits well
% above its noise floor, so genuinely mixed voxels are left untouched and
% fat/water boundaries are not switched abruptly the way a binary weight
% selection switches them.

% Per-echo complex noise level, taken from the signal outside the tissue mask
if any(~mask(:))
    noise_vox = mag(~mask);
else
    noise_vox = mag(mag <= prctile(mag(:), 5));
end
sigma_echo = max(sqrt(mean(noise_vox.^2)/numte), eps);

% Noise of the fitted species amplitudes, in units of sigma_echo. The odd and
% even datasets are each fitted from numte/2 echoes, so their amplitudes are
% noisier than a fit to the full echo train would be, and the fat amplitude is
% noisier than the water amplitude.
R2_nominal = median(R2_DualGC(mask & R2_DualGC > 0));
if isempty(R2_nominal) || ~isfinite(R2_nominal)
    R2_nominal = 0;
end
kappa_odd  = amplitudeNoiseFactor(TEs_bipolar(1:2:numte), imDataParams.deltaF, algoParams.species(2).relAmps, R2_nominal);
kappa_even = amplitudeNoiseFactor(TEs_bipolar(2:2:numte), imDataParams.deltaF, algoParams.species(2).relAmps, R2_nominal);

% b1 is limited by the weaker of the two water amplitudes, b2 by the weaker of
% the two fat amplitudes
snr_w = min(abs(Water_bipolar_odd)./(sigma_echo*kappa_odd(1)), ...
            abs(Water_bipolar_even)./(sigma_echo*kappa_even(1)));
snr_f = min(abs(Fat_bipolar_odd)./(sigma_echo*kappa_odd(2)), ...
            abs(Fat_bipolar_even)./(sigma_echo*kappa_even(2)));

% max(.,eps) on the denominator so that snr_gate = 0 (gate disabled) does not
% turn a zero-amplitude voxel into 0/0
gate_w = snr_w.^2./max(snr_w.^2 + algoParams.snr_gate^2, eps);
gate_f = snr_f.^2./max(snr_f.^2 + algoParams.snr_gate^2, eps);

wgt_w = wf.*gate_w;
wgt_f = ff.*gate_f;

% Where both gates have closed there is no information either way, so fall back
% to the ungated weights rather than hand the solver an all-zero system
degenerate = (wgt_w + wgt_f) <= 0;
wgt_w(degenerate) = wf(degenerate);
wgt_f(degenerate) = ff(degenerate);

if VERBOSE
    fprintf('\nSNR gate (k = %g): sigma_echo = %.3g, amplitude noise = %.3g (water) / %.3g (fat)', ...
            algoParams.snr_gate, sigma_echo, sigma_echo*kappa_odd(1), sigma_echo*kappa_odd(2));
    fprintf('\n  gate_f < 0.5 in %.1f%% of masked voxels', 100*mean(gate_f(mask>0) < 0.5));
end

clear c_ff c_wf mag mask_SNR ff_DualGC wf_DualGC snr_w snr_f gate_w gate_f noise_vox degenerate

if algoParams.plot_debug
% Binary mask derived from the initial fat fraction

    figure(102)

    if algoParams.crameri_colormap 
        colormap_plot = crameri('-lajolla');
    else
        colormap_plot = colormap("hot");
    end

    fp(1) = subplot(1,2,1);
    imagesc(ff(:,:,slice_image))
    axis image
    axis off
    colormap(fp(1),colormap_plot);
    title('Fat Mask')

    fp(2) = subplot(1,2,2);
    imagesc(wf(:,:,slice_image))
    axis image
    axis off
    colormap(fp(2),colormap_plot);
    title('Water Mask')

end

%% Initial guesses
%%% Estimating the error maps using the water and fat signals (these maps are used as initial guesses to determine phase and amplitude effects through an optimization algorithm)

complex_map1_water = (Water_bipolar_odd.*conj(Water_bipolar_even))./(Water_bipolar_odd.*conj(Water_bipolar_odd));
complex_map1_fat = (Fat_bipolar_odd.*conj(Fat_bipolar_even))./(Fat_bipolar_odd.*conj(Fat_bipolar_odd));
complex_map1_combined = (complex_map1_water.^wf .* complex_map1_fat.^ff);

%%% Calculation of initial phi and eps maps

phi_map_init = -angle(complex_map1_combined)/2;
eps_map_init = log(abs(complex_map1_combined))/2;

%% Least square solution

options = optimoptions('lsqlin','Algorithm','trust-region-reflective','Display','off');

tik_reg = algoParams.tik_reg;

% Preallocate
b1 = zeros(matrix_size(1:3));
b = zeros([2 matrix_size(1:3)]);
b2 = b1;
correction_map_unwrapped = b1;
correction_map = b1;

% Calculate b matrix
b1(:,:,vec_slices) = 0.5.*(log(Water_bipolar_even(:,:,vec_slices)) - log(Water_bipolar_odd(:,:,vec_slices)));
b2(:,:,vec_slices) = 0.5.*(log(Fat_bipolar_even(:,:,vec_slices)) - log(Fat_bipolar_odd(:,:,vec_slices)));
b(:,:,:,vec_slices) = cat(1, reshape(wgt_w(:,:,vec_slices).*b1(:,:,vec_slices), [1 size(wgt_w(:,:,vec_slices))]), reshape(wgt_f(:,:,vec_slices).*b2(:,:,vec_slices), [1 size(wgt_w(:,:,vec_slices))]));

if VERBOSE
    tic
end

if algoParams.parallel
    % Cell allocation
    b_cell = cell(nSlices,1);
    mask_cell = b_cell;
    wgt_w_cell = b_cell;
    wgt_f_cell = b_cell;
    phi_map_init_cell = b_cell;
    correction_map_unwrapped_cell = b_cell;
    correction_map_cell = b_cell;
    for kk = vec_slices
        b_cell{kk} = b(:,:,:,kk);
        mask_cell{kk} = mask(:,:,kk);
        wgt_w_cell{kk} = wgt_w(:,:,kk);
        wgt_f_cell{kk} = wgt_f(:,:,kk);
        phi_map_init_cell{kk} = phi_map_init(:,:,kk);
        correction_map_unwrapped_cell{kk} = correction_map_unwrapped(:,:,kk);
        correction_map_cell{kk} = correction_map(:,:,kk);
    end

    parfor kk = vec_slices
        % Initialize/clear solution array
        solution_reg_real = zeros([2 matrix_size(1:2)]); % 2 x nx x ny preallocation
        solution_reg_imag = solution_reg_real;

        for xx = 1:matrix_size(1)
            for yy = 1:matrix_size(2)
                if mask_cell{kk}(xx,yy) == 1
    
                    A = [1i*wgt_w_cell{kk}(xx,yy),wgt_w_cell{kk}(xx,yy);1i*wgt_f_cell{kk}(xx,yy),wgt_f_cell{kk}(xx,yy)];
    
                    A_tik = ctranspose(A)*A + tik_reg*eye(2);
                    b_tik = ctranspose(A) * b_cell{kk}(:,xx,yy);
    
                    if tik_reg == 0
                        solution_reg_real(:,xx,yy) = lsqminnorm(real(A),real(b_cell{kk}(:,xx,yy)));
                        solution_reg_imag(:,xx,yy) = lsqlin(imag(A),imag(b_cell{kk}(:,xx,yy)),[],[],[],[],[-pi;-pi],[pi;pi],[phi_map_init_cell{kk}(xx,yy);0],options);
                    else
                        solution_reg_real(:,xx,yy) = lsqminnorm(real(A_tik),real(b_tik));
                        solution_reg_imag(:,xx,yy) = lsqlin(imag(A_tik),imag(b_tik),[],[],[],[],[-pi;-pi],[pi;pi],[phi_map_init_cell{kk}(xx,yy);0],options);
                    end
                end
            end
        end

        correction_map_unwrapped_cell{kk} = squeeze(1i.*solution_reg_imag(1,:,:) + solution_reg_real(2,:,:));

        % Apply artificial wrap
        solution_reg_imag2 = squeeze(solution_reg_imag(1,:,:));
        solution_reg_imag2(solution_reg_imag2>pi/2) = solution_reg_imag2(solution_reg_imag2>pi/2) - pi;
        solution_reg_imag2(solution_reg_imag2<-pi/2) = solution_reg_imag2(solution_reg_imag2<-pi/2) + pi;
        correction_map_cell{kk} = 1i.*solution_reg_imag2 + squeeze(solution_reg_real(2,:,:));
    end
       
    % Extract from cell array
    for kk = vec_slices
        correction_map_unwrapped(:,:,kk) = correction_map_unwrapped_cell{kk};
        correction_map(:,:,kk) = correction_map_cell{kk};
    end

    clear b_cell mask_cell wgt_w_cell wgt_f_cell phi_map_init_cell correction_map_unwrapped_cell correction_map_cell

else
    % Initialize progress display
    perc = 0;
    maxPerc = nSlices*matrix_size(1);
    reverseStr = '';

    for kk = vec_slices
        % Initialize/clear solution array
        solution_reg_real = zeros([2 matrix_size(1:2)]);
        solution_reg_imag = solution_reg_real;

        for xx = 1:matrix_size(1)
            if VERBOSE
                perc = perc + 1;
                reverseStr = UpdatePercent(perc/maxPerc*100, reverseStr);
            end

            for yy = 1:matrix_size(2)
                if mask(xx,yy,kk) == 1

                    A = [1i*wgt_w(xx,yy,kk),wgt_w(xx,yy,kk);1i*wgt_f(xx,yy,kk),wgt_f(xx,yy,kk)];

                    A_tik = ctranspose(A)*A + tik_reg*eye(2);
                    b_tik = ctranspose(A) * b(:,xx,yy,kk);

                    if tik_reg == 0
                        solution_reg_real(:,xx,yy) = lsqminnorm(real(A),real(b(:,xx,yy,kk)));
                        solution_reg_imag(:,xx,yy) = lsqlin(imag(A),imag(b(:,xx,yy,kk)),[],[],[],[],[-pi;-pi],[pi;pi],[phi_map_init(xx,yy,kk);0],options);
                    else
                        solution_reg_real(:,xx,yy) = lsqminnorm(real(A_tik),real(b_tik));
                        solution_reg_imag(:,xx,yy) = lsqlin(imag(A_tik),imag(b_tik),[],[],[],[],[-pi;-pi],[pi;pi],[phi_map_init(xx,yy,kk);0],options);
                    end
                end
            end
        end

        correction_map_unwrapped(:,:,kk) = squeeze(1i.*solution_reg_imag(1,:,:) + solution_reg_real(2,:,:));

        % Apply artificial wrap
        solution_reg_imag2 = squeeze(solution_reg_imag(1,:,:));
        solution_reg_imag2(solution_reg_imag2>pi/2) = solution_reg_imag2(solution_reg_imag2>pi/2) - pi;
        solution_reg_imag2(solution_reg_imag2<-pi/2) = solution_reg_imag2(solution_reg_imag2<-pi/2) + pi;
        correction_map(:,:,kk) = 1i.*solution_reg_imag2 + squeeze(solution_reg_real(2,:,:));
    end
end

if VERBOSE
    tttime = toc;
    fprintf('Done (%.2f sec)\n', tttime)
end

% Compute residual for all voxels and all field values
% Note: the residual is computed in a vectorized way, for increased speed
phi_map = imag(correction_map);
eps_map = real(correction_map);

%% Comparison of initial guess and final solution for phi and eps maps

% This plot shows water and fat specific phase error and amplitude
% modulation maps and the corresponding maps combined for fat and water
% mixtures. The final row presents the maps that are used to correct for
% bipolar induced effects

if algoParams.plot_debug

    figure(103)
    tiledlayout(2,4,"TileSpacing","compact","Padding","compact")

    if algoParams.crameri_colormap 
        colormap_paramater = crameri('-grayC');
    else
        colormap_paramater = colormap("gray");
    end

    phi_water = -squeeze(angle(complex_map1_water(:,:,:)))/2;

    phi_fat = -squeeze(angle(complex_map1_fat(:,:,:)))/2;

    eps_water = log(abs(complex_map1_water))/2;

    eps_fat = log(abs(complex_map1_fat))/2;

    nexttile
    imagesc(phi_water(:,:,slice_image).*mask(:,:,slice_image))
    axis image
    axis off
    title("Water \phi_{initial}", "Interpreter",'tex')

    nexttile
    imagesc(phi_fat(:,:,slice_image).*mask(:,:,slice_image))
    axis image
    axis off
    title("Fat \phi_{initial}", "Interpreter",'tex')

    nexttile
    imagesc(phi_map_init(:,:,slice_image).*mask(:,:,slice_image))
    axis image
    axis off
    title("Combined \phi_{initial}", "Interpreter",'tex')

    nexttile
    fig_imag = phi_map(:,:,slice_image).*mask(:,:,slice_image);
    fig_imag(mask(:,:,slice_image)==0) = NaN;
    imagesc(fig_imag)
    axis image
    axis off
    title("\phi_{final}", "Interpreter",'tex')
    hc = colorbar;
    clim([-1.5 1.5])
    ylabel(hc,'[rad]','Units', 'normalized', 'Position', [2.5, 0.5],'Rotation',90);

    nexttile
    imagesc(eps_water(:,:,slice_image).*mask(:,:,slice_image))
    axis image
    axis off
    clim([-1 1])
    title("Water \epsilon_{initial}", "Interpreter",'tex')

    nexttile
    imagesc(eps_fat(:,:,slice_image).*mask(:,:,slice_image))
    axis image
    axis off
    clim([-1 1])
    title("Fat \epsilon_{initial}", "Interpreter",'tex')

    nexttile
    imagesc(eps_map_init(:,:,slice_image).*mask(:,:,slice_image))
    axis image
    axis off
    clim([-1 1])
    title("Combined \epsilon_{initial}", "Interpreter",'tex')

    nexttile
    imagesc(eps_map(:,:,slice_image).*mask(:,:,slice_image))
    axis image
    axis off
    clim([-1 1])
    title("\epsilon_{final}", "Interpreter",'tex')
    hc = colorbar;
    clim([-1 1])
    ylabel(hc,'[rad]','Units', 'normalized', 'Position', [2.5, 0.5],'Rotation',90);
    colormap(colormap_paramater)
end

%% Plot to check results

% These plots show the magnitude and phase results for the fat-water separation

if algoParams.plot_debug

    if algoParams.crameri_colormap 
        colormap_paramater = crameri('-grayC');
    else
        colormap_paramater = colormap("gray");
    end

    FW_plot = figure(104);
    FW_tiles = tiledlayout(3,6,"TileSpacing","compact","Padding","compact");

    nexttile(FW_tiles, 1)
    imagesc(sqrt(Water_bipolar_odd(:,:,slice_image).*conj(Water_bipolar_odd(:,:,slice_image))).*mask(:,:,slice_image))
    axis image
    axis off
    title("Water Image (TE_{odd})","Interpreter","tex")
    hc = colorbar;
    % clim([0 3000000])
    ylabel(hc,'[a.u.]','Units', 'normalized', 'Position', [2.5, 0.5],'Rotation',90);

    nexttile(FW_tiles, 7)
    imagesc(sqrt(Water_bipolar_even(:,:,slice_image).*conj(Water_bipolar_even(:,:,slice_image))).*mask(:,:,slice_image))
    axis image
    axis off
    title("Water Image (TE_{even})","Interpreter","tex")
    hc = colorbar;
    % clim([0 3000000])
    ylabel(hc,'[a.u.]','Units', 'normalized', 'Position', [2.5, 0.5],'Rotation',90);

    nexttile(FW_tiles, 2)
    imagesc(sqrt(Fat_bipolar_odd(:,:,slice_image).*conj(Fat_bipolar_odd(:,:,slice_image))).*mask(:,:,slice_image))
    axis image
    axis off
    title("Fat Image (TE_{odd})","Interpreter","tex")
    hc = colorbar;
    % clim([0 3000000])
    ylabel(hc,'[a.u.]','Units', 'normalized', 'Position', [2.5, 0.5],'Rotation',90);

    nexttile(FW_tiles, 8)
    imagesc(sqrt(Fat_bipolar_even(:,:,slice_image).*conj(Fat_bipolar_even(:,:,slice_image))).*mask(:,:,slice_image))
    axis image
    axis off
    title("Fat Image (TE_{even})","Interpreter","tex")
    hc = colorbar;
    % clim([0 3000000])
    ylabel(hc,'[a.u.]','Units', 'normalized', 'Position', [2.5, 0.5],'Rotation',90);

    nexttile(FW_tiles, 3)
    imagesc(FieldMap_DualGC(:,:,slice_image));
    axis image
    axis off
    title("Field Map Dual GC")
    hc = colorbar;
    clim(algoParams.range_fm)
    ylabel(hc,'[Hz]','Units', 'normalized', 'Position', [2.5, 0.5],'Rotation',90);

    nexttile(FW_tiles, 4)
    imagesc(R2_DualGC(:,:,slice_image).*mask(:,:,slice_image));
    axis image
    axis off
    title("R_2^* Map Dual GC","Interpreter","tex")
    hc = colorbar;
    clim([0 algoParams.range_r2star(2)])
    ylabel(hc,'[s^{-1}]','Units', 'normalized', 'Position', [2.5, 0.5],'Rotation',90);

    nexttile(FW_tiles, 5)
    imagesc(phi_map(:,:,slice_image).*mask(:,:,slice_image))
    axis image
    axis off
    title("Phase Modulation (TE_2)","Interpreter","tex")
    hc = colorbar;
    %clim([0 1])
    ylabel(hc,'[rad]','Units', 'normalized', 'Position', [2.5, 0.5],'Rotation',90);

    nexttile(FW_tiles, 6)
    % fig_imag = exp(-1.*eps_map(:,:,slice_image));
    imagesc(eps_map(:,:,slice_image).*mask(:,:,slice_image))
    axis image
    axis off
    title("Amplitude Modulation (TE_2)","Interpreter","tex")
    hc = colorbar;
    %clim([0 1.5])
    ylabel(hc,'[a.u.]','Units', 'normalized', 'Position', [2.5, 0.5],'Rotation',90);
    colormap(colormap_paramater);

    FW_plot2 = figure(105);
    FW_tiles2 = tiledlayout(3,6,"TileSpacing","compact","Padding","compact");

    nexttile(FW_tiles2, 1)
    imagesc(angle(Water_bipolar_odd(:,:,slice_image)).*mask(:,:,slice_image))
    axis image
    axis off
    title("Water Phase (TE_{odd})","Interpreter","tex")
    hc = colorbar;
    %clim([0 1500])
    ylabel(hc,'[a.u.]','Units', 'normalized', 'Position', [2.5, 0.5],'Rotation',90);

    nexttile(FW_tiles2, 7)
    imagesc(angle(Water_bipolar_even(:,:,slice_image)).*mask(:,:,slice_image))
    axis image
    axis off
    title("Water Phase (TE_{even})","Interpreter","tex")
    hc = colorbar;
    %clim([0 1500])
    ylabel(hc,'[a.u.]','Units', 'normalized', 'Position', [2.5, 0.5],'Rotation',90);

    nexttile(FW_tiles2, 2)
    imagesc(angle(Fat_bipolar_odd(:,:,slice_image)).*mask(:,:,slice_image))
    axis image
    axis off
    title("Fat Phase (TE_{odd})","Interpreter","tex")
    hc = colorbar;
    %clim([0 1500])
    ylabel(hc,'[a.u.]','Units', 'normalized', 'Position', [2.5, 0.5],'Rotation',90);

    nexttile(FW_tiles2, 8)
    imagesc(angle(Fat_bipolar_even(:,:,slice_image)).*mask(:,:,slice_image))
    axis image
    axis off
    title("Fat Phase (TE_{even})","Interpreter","tex")
    hc = colorbar;
    %clim([0 1500])
    ylabel(hc,'[a.u.]','Units', 'normalized', 'Position', [2.5, 0.5],'Rotation',90);

    nexttile(FW_tiles2, 3)
    imagesc(FieldMap_DualGC(:,:,slice_image));
    axis image
    axis off
    title("Field Map Dual GC")
    hc = colorbar;
    clim(algoParams.range_fm)
    ylabel(hc,'[Hz]','Units', 'normalized', 'Position', [2.5, 0.5],'Rotation',90);

    nexttile(FW_tiles2, 4)
    imagesc(R2_DualGC(:,:,slice_image).*mask(:,:,slice_image));
    axis image
    axis off
    title("R_2^* Map Dual GC","Interpreter","tex")
    hc = colorbar;
    clim([0 algoParams.range_r2star(2)])
    ylabel(hc,'[s^{-1}]','Units', 'normalized', 'Position', [2.5, 0.5],'Rotation',90);

    nexttile(FW_tiles2, 5)
    imagesc(phi_map(:,:,slice_image).*mask(:,:,slice_image))
    axis image
    axis off
    title("Phase Modulation (TE_2)","Interpreter","tex")
    hc = colorbar;
    %clim([0 1])
    ylabel(hc,'[rad]','Units', 'normalized', 'Position', [2.5, 0.5],'Rotation',90);

    nexttile(FW_tiles2, 6)
    imagesc(eps_map(:,:,slice_image).*mask(:,:,slice_image))
    axis image
    axis off
    title("Amplitude Modulation (TE_2)","Interpreter","tex")
    hc = colorbar;
    %clim([0 1.5])
    ylabel(hc,'[a.u.]','Units', 'normalized', 'Position', [2.5, 0.5],'Rotation',90);
    colormap(colormap_paramater);
end


%% Correction of phi map and unwrapping

% Unwrapping is included in case that corrections maps present phase wraps.
% Phase wraps will not affect the fat-water separation, but unwrapping was
% included in case that user wants to display correction maps without phase
% wraps. In case of wanting to use phase unwrapping, add to the directory
% the code from Fortier and Levesque, DOI 10.1002/mrm.26989, 2017, https://gitlab.com/veronique_fortier/Quality_guided_unwrapping

unwrapping = 0;

if unwrapping

    % Allocation of memory for unwrapped map
    unwrapped_map = zeros(size(eps_map));

    % Unwrapping
    unwrapped_map(:,:,vec_slices) = qualityGuidedUnwrapping(squeeze(imag(correction_map_unwrapped(:,:,vec_slices))), squeeze(mask(:,:,vec_slices)), squeeze(abs(complex_map1_combined(:,:,vec_slices))));

    % Calculation of phi map
    phi_map(:,:,vec_slices) = unwrapped_map(:,:,vec_slices);

else % Keep phi map as least square result
    phi_map(isnan(phi_map))=0;
end

%%% Total exponential term for correction

total_correction = exp(1i*(phi_map - 1i*eps_map)); %exp(2*correction_map).^(1/2);

%% Plot to check results

if algoParams.plot_debug
    nexttile(FW_tiles, 11)
    imagesc(angle(total_correction(:,:,slice_image)).*mask(:,:,slice_image))
    axis image
    axis off
    title("Phase Modulation","Interpreter","tex")
    hc = colorbar;
    %clim([0 1])
    ylabel(hc,'[rad]','Units', 'normalized', 'Position', [2.5, 0.5],'Rotation',90);

    nexttile(FW_tiles, 12)
    imagesc(log(abs(total_correction(:,:,slice_image))).*mask(:,:,slice_image))
    axis image
    axis off
    title("Amplitude Modulation","Interpreter","tex")
    hc = colorbar;
    %clim([0 1.5])
    ylabel(hc,'[a.u.]','Units', 'normalized', 'Position', [2.5, 0.5],'Rotation',90);

    nexttile(FW_tiles2, 11)
    imagesc(angle(total_correction(:,:,slice_image)).*mask(:,:,slice_image))
    axis image
    axis off
    title("Phase Modulation","Interpreter","tex")
    hc = colorbar;
    %clim([0 1])
    ylabel(hc,'[rad]','Units', 'normalized', 'Position', [2.5, 0.5],'Rotation',90);

    nexttile(FW_tiles2, 12)
    imagesc(log(abs(total_correction(:,:,slice_image))).*mask(:,:,slice_image))
    axis image
    axis off
    title("Amplitude Modulation","Interpreter","tex")
    hc = colorbar;
    %clim([0 1.5])
    ylabel(hc,'[a.u.]','Units', 'normalized', 'Position', [2.5, 0.5],'Rotation',90);
end

%% Deconvolving the effect of the errors introduce by the readout

s0 = permute(input_signal_bipolar_RO(:,:,vec_slices,:,:), [length(matrix_size) 1:length(matrix_size)-1]);
s0 = reshape(s0,[numte numvox]);

counter_t = reshape(1:numte,[numte 1]);
counter_t = repmat(counter_t,[1 numvox]);

total_correction_reshaped = reshape(total_correction(:,:,vec_slices),[1 numvox]);

E = repmat(total_correction_reshaped,[numte 1]) .^ ((-1).^(counter_t));

corrected_signal = s0 ./ (E);

corrected_signal = permute(corrected_signal,[2 1]);

corrected_bipolar_signal = zeros([matrix_size(1:3) 1 numte], 'like', input_signal_bipolar_RO);
corrected_bipolar_signal(:,:,vec_slices,:,:) = reshape(corrected_signal,matrix_size(1),matrix_size(2),nSlices,1,numte);

outParams.bipolar_error_map_theta = phi_map - 1i*eps_map;

%% Fat-water separation for the corrected signal

imDataParams.TE = TEs_bipolar;

if VERBOSE
    tic
    fprintf('\nFat-water separation in synthetic unipolar dataset slice ');
end


if algoParams.parallel
    % Allocate updated image data
    for kk = 1:matrix_size(3)
        imDataParams_cell{kk}.images = corrected_bipolar_signal(:,:,kk,:,:);
    end
    GCsteps = mat2cell(GCsteps,ones(matrix_size(3),1));
    if algoParams.DO_OT
        OTiters = mat2cell(OTiters,ones(matrix_size(3),1));
    end

    parfor kk = vec_slices
        outParams_unipolar = fw_i2cm1i_3pluspoint_hernando_graphcut(imDataParams_cell{kk}, algoParams, VERBOSE);

        Water_unipolar{kk} = outParams_unipolar.species(1).amps;
        Fat_unipolar{kk} = outParams_unipolar.species(2).amps;
        FieldMap_unipolar{kk} = outParams_unipolar.fieldmap;
        R2_unipolar{kk} = outParams_unipolar.r2starmap;

        GCsteps{kk} = outParams_unipolar.GCsteps;
        if algoParams.DO_OT
            OTiters{kk} = outParams_unipolar.OTiters;
        end
    end

    % Extract from cell arrays
    Water_unipolar_cell = Water_unipolar; Water_unipolar = zeros(matrix_size(1:3));
    Fat_unipolar_cell = Fat_unipolar; Fat_unipolar = Water_unipolar;
    FieldMap_unipolar_cell = FieldMap_unipolar; FieldMap_unipolar = Water_unipolar;
    R2_unipolar_cell = R2_unipolar; R2_unipolar = Water_unipolar;
    for kk = vec_slices
        Water_unipolar(:,:,kk) = Water_unipolar_cell{kk};
        Fat_unipolar(:,:,kk) = Fat_unipolar_cell{kk};
        FieldMap_unipolar(:,:,kk) = FieldMap_unipolar_cell{kk};
        R2_unipolar(:,:,kk) = R2_unipolar_cell{kk};
    end
    GCsteps = cell2mat(GCsteps);
    if algoParams.DO_OT
        OTiters = cell2mat(OTiters);
    end
    clear Water_unipolar_cell Fat_unipolar_cell FieldMap_unipolar_cell R2_unipolar_cell

else
    for kk = vec_slices
        if VERBOSE
            fprintf([num2str(kk) ', ']);
        end
        imDataParams.images = corrected_bipolar_signal(:,:,kk,:,:); % Originaly size[nx,ny,nz,ncoils,nechoes] Note: This specific order is required for GC algorithm

        outParams_unipolar = fw_i2cm1i_3pluspoint_hernando_graphcut(imDataParams, algoParams, VERBOSE);

        Water_unipolar(:,:,kk) = outParams_unipolar.species(1).amps;
        Fat_unipolar(:,:,kk) = outParams_unipolar.species(2).amps;
        FieldMap_unipolar(:,:,kk) = outParams_unipolar.fieldmap;
        R2_unipolar(:,:,kk) = outParams_unipolar.r2starmap;

        GCsteps(kk) = outParams_unipolar.GCsteps;
        if algoParams.DO_OT
            OTiters(kk) = outParams_unipolar.OTiters;
        end
    end
end

if VERBOSE
    tttime = toc;
    fprintf('. Done (%.2f sec)\n', tttime)
end

%% Figure to check the results

if algoParams.plot_debug

    nexttile(FW_tiles, 13)
    imagesc(abs(Water_unipolar(:,:,slice_image)).*mask(:,:,slice_image));
    axis image
    axis off
    title("Water Image")
    hc = colorbar;
    % clim([0 3000000])
    ylabel(hc,'[a.u.]','Units', 'normalized', 'Position', [2.5, 0.5],'Rotation',90);

    nexttile(FW_tiles, 14)
    imagesc(abs(Fat_unipolar(:,:,slice_image)).*mask(:,:,slice_image));
    axis image
    axis off
    title("Fat Image")
    hc = colorbar;
    % clim([0 3000000])
    ylabel(hc,'[a.u.]','Units', 'normalized', 'Position', [2.5, 0.5],'Rotation',90);

    nexttile(FW_tiles, 15)
    imagesc(FieldMap_unipolar(:,:,slice_image));
    axis image
    axis off
    title("Field Map")
    hc = colorbar;
    clim(algoParams.range_fm)
    ylabel(hc,'[Hz]','Units', 'normalized', 'Position', [2.5, 0.5],'Rotation',90);

    nexttile(FW_tiles, 16)
    imagesc(R2_unipolar(:,:,slice_image).*mask(:,:,slice_image));
    axis image
    axis off
    title("R_2^* Map","Interpreter","tex")
    hc = colorbar;
    clim([0 algoParams.range_r2star(2)])
    ylabel(hc,'[s^{-1}]','Units', 'normalized', 'Position', [2.5, 0.5],'Rotation',90);

    nexttile(FW_tiles2, 13)
    imagesc(angle(Water_unipolar(:,:,slice_image)).*mask(:,:,slice_image));
    axis image
    axis off
    title("Water Phase")
    hc = colorbar;
    %clim([0 1500])
    ylabel(hc,'[a.u.]','Units', 'normalized', 'Position', [2.5, 0.5],'Rotation',90);

    nexttile(FW_tiles2, 14)
    imagesc(angle(Fat_unipolar(:,:,slice_image)).*mask(:,:,slice_image));
    axis image
    axis off
    title("Fat Phase")
    hc = colorbar;
    %clim([0 1500])
    ylabel(hc,'[a.u.]','Units', 'normalized', 'Position', [2.5, 0.5],'Rotation',90);

    nexttile(FW_tiles2, 15)
    imagesc(FieldMap_unipolar(:,:,slice_image));
    axis image
    axis off
    title("Field Map")
    hc = colorbar;
    % clim([-30 30])
    ylabel(hc,'[Hz]','Units', 'normalized', 'Position', [2.5, 0.5],'Rotation',90);

    nexttile(FW_tiles2, 16)
    imagesc(R2_unipolar(:,:,slice_image).*mask(:,:,slice_image));
    axis image
    axis off
    title("R_2^* Map","Interpreter","tex")
    hc = colorbar;
    %clim([0 100])
    ylabel(hc,'[s^{-1}]','Units', 'normalized', 'Position', [2.5, 0.5],'Rotation',90);
end

%% Creating the output for the function

% Water signal for fat-water separation using all echoes
outParams.species(1).amps = Water_unipolar;

% Fat signal for fat-water separation using all echoes
outParams.species(2).amps = Fat_unipolar;

% R2 star map using all echoes
outParams.r2starmap = R2_unipolar;

% Field map using all echoes
outParams.fieldmap = FieldMap_unipolar;

% Phi map (related to phase modulation due to bipolar readout)
outParams.phi_map = phi_map;

% Epsilon map (related to amplitude modulation due to bipolar readout)
outParams.eps_map = eps_map;

% Corrected signal: bipolar signal transformed into the unipolar equivalent
outParams.corrected_bipolar_signal = corrected_bipolar_signal;

% Correction to remove bipolar induced effects
outParams.total_correction = total_correction;

% Results from dualGC odd and even echoes
outParams.Water_bipolar_odd = Water_bipolar_odd;
outParams.Fat_bipolar_odd = Fat_bipolar_odd;
outParams.Water_bipolar_even = Water_bipolar_even;
outParams.Fat_bipolar_even = Fat_bipolar_even;
outParams.FieldMap_DualGC = FieldMap_DualGC;
outParams.R2_DualGC = R2_DualGC;
outParams.GCsteps_bipolar = GCsteps_bipolar;

% Other misc stats from hernandoGC
outParams.GCsteps = GCsteps;
if algoParams.DO_OT
    outParams.OTiters = OTiters;
end
% Preserve prior behavior: keep the residual of the last processed slice
% (outParams_GC no longer survives the parfor loop above).
% outParams.residual = residuals{vec_slices(end)};
end

% Noise of the fitted water and fat amplitudes for one echo set, expressed in
% units of the per-echo noise level. Returns [water fat].
%
% Given the field map and R2*, the amplitudes are the solution of a linear
% system A*[W;F] = s, so their covariance is sigma^2*inv(A'*A). Only the echo
% times, the fat spectrum and R2* enter, and the field map drops out because it
% is a common phase, so this can be evaluated once per echo set. The fat
% amplitude is the noisier of the two whenever the echo spacing sits close to
% the fat/water in-phase condition.
function kappa = amplitudeNoiseFactor(TEs, deltaF, relAmps, R2star)
    TEs = TEs(:);
    fatFreqs = reshape(deltaF(2:end), 1, []);
    relAmps  = reshape(relAmps, 1, []);
    cfat  = sum(relAmps.*exp(1i*2*pi*fatFreqs.*TEs), 2);
    decay = exp(-R2star*TEs);
    A = [decay, decay.*cfat];
    kappa = reshape(sqrt(real(diag(inv(A'*A)))), 1, []);
    kappa = max(kappa, eps);
end

% Update display percentage
function revstr = UpdatePercent(perc, revstr)
    msg = sprintf('%.2f percent. ', perc);
    fprintf([revstr, msg]);
    revstr = repmat(sprintf('\b'), 1, length(msg));
end