function prov = build_provenance(params, repo_dir)
% BUILD_PROVENANCE  Capture what produced an output, so a result can be traced.
%
%  prov = build_provenance(params)            % repo = pwd
%  prov = build_provenance(params, repo_dir)
%
%  Input:
%    params   - (optional) struct of pipeline parameters to record verbatim
%    repo_dir - (optional) repository root for the git query. Default pwd.
%
%  Output struct:
%    .timestamp        local time the output was produced
%    .git_sha          full commit SHA ('unknown' if git unavailable)
%    .git_branch       branch name
%    .git_dirty        true if the working tree had uncommitted changes
%    .matlab_version   version() string
%    .matlab_release   e.g. 'R2025b'
%    .toolboxes        struct of exist(...) results for optional dependencies
%    .host / .user     machine and account
%    .params           whatever was passed in
%
%  WHY toolbox availability is recorded: several code paths in this repo are
%  guarded with `if exist('imfill','file') == 2 ... else ... end`. Toolbox
%  presence therefore changes the OUTPUT, not just the speed -- two runs of
%  identical code on identical input can differ. Without this field a stamp
%  cannot distinguish those two outcomes.
%
%  NOTE: do NOT populate params from config_pipeline.m -- that file is orphaned
%  and describes a different acquisition (7T/MID53 phantom). Pass the values the
%  script actually used.

    if nargin < 1, params = struct(); end
    if nargin < 2 || isempty(repo_dir), repo_dir = pwd; end

    prov = struct();
    prov.timestamp = datestr(now);          %#ok<TNOW1,DATST> % matches collect_outputs.m
    prov.params    = params;

    % ---- git ----
    prov.git_sha    = 'unknown';
    prov.git_branch = 'unknown';
    prov.git_dirty  = NaN;
    try
        old = cd(repo_dir);
        cleanup = onCleanup(@() cd(old));
        [s1, sha] = system('git rev-parse HEAD');
        if s1 == 0, prov.git_sha = strtrim(sha); end
        [s2, br] = system('git rev-parse --abbrev-ref HEAD');
        if s2 == 0, prov.git_branch = strtrim(br); end
        [s3, st] = system('git status --porcelain');
        if s3 == 0, prov.git_dirty = ~isempty(strtrim(st)); end
        clear cleanup;
    catch
        % leave defaults; provenance must never break a pipeline run
    end

    % ---- MATLAB ----
    prov.matlab_version = version();
    try
        prov.matlab_release = version('-release');
    catch
        prov.matlab_release = 'unknown';
    end

    % ---- optional-dependency availability (changes results, see above) ----
    opt = {'imfill','imdilate','imerode','strel','bwconncomp','graythresh'};
    prov.toolboxes = struct();
    for k = 1:numel(opt)
        prov.toolboxes.(opt{k}) = (exist(opt{k}, 'file') == 2) || ...
                                  (exist(opt{k}, 'builtin') == 5);
    end

    % ---- machine ----
    try
        [~, h] = system('hostname'); prov.host = strtrim(h);
    catch
        prov.host = 'unknown';
    end
    if ispc, prov.user = getenv('USERNAME'); else, prov.user = getenv('USER'); end
    if isempty(prov.user), prov.user = 'unknown'; end

end
