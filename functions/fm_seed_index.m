function index_fm_init = fm_seed_index(phUnwrap, TE1, algoParams, opts)
%FM_SEED_INDEX Convert an unwrapped first-echo phase map into algoParams.index_fm_init.
%
%   index_fm_init = fm_seed_index(phUnwrap, TE1, algoParams)
%   index_fm_init = fm_seed_index(phUnwrap, TE1, algoParams, opts)
%
%   The graph cut does not search field map values directly -- it searches
%   indices into the discrete grid
%
%       fms = linspace(algoParams.range_fm(1), algoParams.range_fm(2), algoParams.NUM_FMS)
%
%   built in Function_i2cm1i_3pluspoint_hernando_Bipolar_GC (line 201). When
%   algoParams.fm_init == 1 that function takes its starting point from
%   algoParams.index_fm_init instead of the grid centre, so the seed has to be
%   handed over already quantized onto that same grid.
%
%   Inputs
%       phUnwrap  : unwrapped phase of the FIRST echo, in radians [nx ny] or
%                   [nx ny nz]. Must come from the same complex data that is
%                   fed to the graph cut -- see the sign-convention note below.
%       TE1       : first echo time, in seconds (imDataParams.TE(1)).
%       algoParams: needs .range_fm and .NUM_FMS (and .SUBSAMPLE if subsampling).
%
%   opts fields (all optional)
%       .mask      : logical [nx ny (nz)]. Voxels outside get the grid-centre
%                    index, i.e. the same start the unseeded code uses.
%       .phWrapped : the raw wrapped first-echo phase, angle(images(:,:,:,1,1)).
%                    Laplacian unwrapping is blind to a constant offset (the
%                    Laplacian annihilates constants), so if this is supplied
%                    the DC of phUnwrap is re-anchored to the wrapped phase by
%                    the nearest multiple of 2*pi. Recommended.
%       .subsample : spatial subsampling factor. Must equal algoParams.SUBSAMPLE.
%                    Function_i2cm1i subsamples imDataParams.images BEFORE it
%                    sizes cur_ind, so the seed must be decimated on the same
%                    START:SUBSAMPLE:end grid. Defaults to algoParams.SUBSAMPLE
%                    if present, else 1.
%       .wrap      : false (default) clamps out-of-range field values to the
%                    ends of the grid; true folds them back into range modulo
%                    opts.period instead. Use wrapping only when range_fm has
%                    been narrowed to a single residual period.
%       .period    : folding period in Hz for opts.wrap. Defaults to the width
%                    of range_fm. For the odd/even (DualGC) stage the residual
%                    is exactly periodic with period 1/(2*dTE), so that is the
%                    value to pass there.
%
%   Output
%       index_fm_init : integer-valued double, same size as the (possibly
%                       subsampled) 2D/3D image, in [1, algoParams.NUM_FMS].
%
%   Sign convention. The Hernando signal model is s(t) ~ exp(+1i*2*pi*psi*t),
%   so psi = phUnwrap / (2*pi*TE1) is only correct if phUnwrap was unwrapped
%   from data with that same handedness. Function_Bipolar_GC conjugates the
%   images when imDataParams.PrecessionIsClockwise < 0, so unwrap AFTER that
%   conjugation (or negate phUnwrap yourself). If the seed makes the graph cut
%   converge more slowly than no seed at all, the sign is backwards.
%
%   Accuracy. The first-echo phase is phi0 + 2*pi*psi*TE1 plus the chemical
%   shift phase of whatever fat is in the voxel. At TE1 = 1.96 ms and 2.89 T
%   the fat main peak contributes about +1.13 rad, i.e. roughly +92 Hz of bias
%   in fat-dominated voxels. That is fine for a graph-cut starting point -- the
%   point is to land in the correct 1/(2*dTE) period branch, not to be exact.

    if nargin < 4, opts = struct(); end
    if ~isfield(opts, 'wrap'), opts.wrap = false; end
    % D.Data.Mask comes back from a v7.3 .mat as uint8 often enough that a raw
    % numeric mask must not be allowed through -- MATLAB would read it as a
    % subscript list and die on the zeros.
    if isfield(opts, 'mask'), opts.mask = logical(opts.mask); end
    if ~isfield(opts, 'subsample')
        if isfield(algoParams, 'SUBSAMPLE'), opts.subsample = algoParams.SUBSAMPLE;
        else,                                opts.subsample = 1; end
    end

    range_fm = algoParams.range_fm;
    NUM_FMS  = algoParams.NUM_FMS;

    % ---- Re-anchor the Laplacian DC against the wrapped phase ----
    % unwrapLaplacian solves a Poisson problem, so its solution is defined only
    % up to an additive constant. Snap that constant to the nearest 2*pi offset
    % that agrees with the measured wrapped phase.
    if isfield(opts, 'phWrapped')
        if isfield(opts, 'mask'), sel = opts.mask(:); else, sel = true(numel(phUnwrap),1); end
        d = opts.phWrapped(sel) - phUnwrap(sel);
        phUnwrap = phUnwrap + 2*pi*round(median(d(isfinite(d)))/(2*pi));
    end

    % ---- radians at TE1 -> Hz ----
    fm_seed = phUnwrap ./ (2*pi*TE1);
    fm_seed(~isfinite(fm_seed)) = 0;

    % ---- fold or clamp into range_fm ----
    if opts.wrap
        if isfield(opts, 'period'), P = opts.period; else, P = range_fm(2) - range_fm(1); end
        fm_seed = mod(fm_seed - range_fm(1), P) + range_fm(1);
    end

    % ---- Hz -> index on fms = linspace(range_fm(1), range_fm(2), NUM_FMS) ----
    % Same grid as Function_i2cm1i_3pluspoint_hernando_Bipolar_GC:201.
    dfm = (range_fm(2) - range_fm(1)) / (NUM_FMS - 1);
    index_fm_init = round((fm_seed - range_fm(1))/dfm) + 1;

    % ---- voxels with no usable seed start where the unseeded code starts ----
    centre_ind = ceil(NUM_FMS/2);
    if isfield(opts, 'mask')
        index_fm_init(~opts.mask) = centre_ind;
    end

    % ---- clamp, exactly as graphCutIterations does after every cut ----
    index_fm_init = min(max(index_fm_init, 1), NUM_FMS);

    % ---- decimate onto the subsampled grid the graph cut actually runs on ----
    if opts.subsample > 1
        START = round(opts.subsample/2);
        index_fm_init = index_fm_init(START:opts.subsample:end, ...
                                      START:opts.subsample:end, :);
    end

    % graphCutIterations linearly indexes residual with this and calls
    % diff(cur_ind,2,1), so it has to be integer-valued double, not int32.
    index_fm_init = double(index_fm_init);
end
