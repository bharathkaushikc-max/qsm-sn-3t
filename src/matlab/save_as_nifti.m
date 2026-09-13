function save_as_nifti(volume, voxel_size, filename)
% SAVE_AS_NIFTI  Export a 3D volume as a NIfTI-1 (.nii) file
%
%  Creates a minimal NIfTI-1 file with correct header fields for use in
%  standard neuroimaging viewers (FSLeyes, ITK-SNAP, 3D Slicer, MRIcron).
%
%  If MATLAB's niftiwrite (Image Processing Toolbox, R2017b+) is available,
%  it is used directly. Otherwise, a manual NIfTI-1 writer produces a
%  compliant .nii file.
%
%  Input:
%    volume     - 3D data array [Nx, Ny, Nz]
%    voxel_size - Voxel dimensions in mm [1 x 3]
%    filename   - Output filename (should end in .nii or .nii.gz)

    volume = single(volume);  % NIfTI float32
    [Nx, Ny, Nz] = size(volume);

    % Ensure output directory exists
    [fpath, ~, ~] = fileparts(filename);
    if ~isempty(fpath) && ~exist(fpath, 'dir')
        mkdir(fpath);
    end

    % =====================================================================
    %  TRY MATLAB BUILT-IN niftiwrite FIRST
    % =====================================================================
    if exist('niftiwrite', 'file') == 2
        try
            info = niftiinfo(zeros(2,2,2,'single'));  % Template
            info.ImageSize = [Nx, Ny, Nz];
            info.PixelDimensions = voxel_size;
            info.Datatype = 'single';
            info.BitsPerPixel = 32;
            info.Description = 'QSM Iron Mapping Pipeline';

            % Remove .gz extension for niftiwrite (it adds it if needed)
            if endsWith(filename, '.gz')
                filename_base = filename(1:end-3);
                niftiwrite(volume, filename_base, info, 'Compressed', true);
            else
                niftiwrite(volume, filename, info);
            end

            fprintf('    Saved (niftiwrite): %s\n', filename);
            return;
        catch
            % Fall through to manual writer
        end
    end

    % =====================================================================
    %  MANUAL NIfTI-1 WRITER (no toolbox required)
    % =====================================================================
    % NIfTI-1 format specification: single-file .nii
    % Header: 348 bytes + 4 bytes extension = 352 bytes offset to data

    % Remove .gz if present (manual writer doesn't compress)
    if endsWith(filename, '.gz')
        filename = filename(1:end-3);
    end

    fid = fopen(filename, 'w', 'l');  % Little-endian
    if fid < 0
        error('SAVE_NIFTI:CannotOpen', 'Cannot open file: %s', filename);
    end

    try
        % === NIfTI-1 HEADER (348 bytes) ===

        fwrite(fid, 348, 'int32');              % sizeof_hdr
        fwrite(fid, zeros(1, 10), 'uint8');     % data_type (unused)
        fwrite(fid, zeros(1, 18), 'uint8');     % db_name (unused)
        fwrite(fid, 0, 'int32');                % extents (unused)
        fwrite(fid, 0, 'int16');                % session_error
        fwrite(fid, 'r', 'uint8');              % regular
        fwrite(fid, 0, 'uint8');                % dim_info

        % dim: [ndim, nx, ny, nz, nt, ...]
        dim = [3, Nx, Ny, Nz, 1, 1, 1, 1];
        fwrite(fid, dim, 'int16');              % dim[8]

        fwrite(fid, zeros(1, 3), 'float32');    % intent_p1, p2, p3
        fwrite(fid, 0, 'int16');                % intent_code
        fwrite(fid, 16, 'int16');               % datatype = FLOAT32
        fwrite(fid, 32, 'int16');               % bitpix = 32
        fwrite(fid, 0, 'int16');                % slice_start

        % pixdim: [qfac, vx, vy, vz, tr, ...]
        pixdim = [1, voxel_size(1), voxel_size(2), voxel_size(3), 0, 0, 0, 0];
        fwrite(fid, pixdim, 'float32');         % pixdim[8]

        fwrite(fid, 352, 'float32');            % vox_offset (data starts at byte 352)
        fwrite(fid, 1, 'float32');              % scl_slope
        fwrite(fid, 0, 'float32');              % scl_inter
        fwrite(fid, 0, 'int16');                % slice_end
        fwrite(fid, 0, 'uint8');                % slice_code
        fwrite(fid, 2, 'uint8');                % xyzt_units = NIFTI_UNITS_MM

        fwrite(fid, max(volume(:)), 'float32'); % cal_max
        fwrite(fid, min(volume(:)), 'float32'); % cal_min
        fwrite(fid, 0, 'float32');              % slice_duration
        fwrite(fid, 0, 'float32');              % toffset
        fwrite(fid, 0, 'int32');                % glmax (unused)
        fwrite(fid, 0, 'int32');                % glmin (unused)

        % descrip (80 chars)
        desc = 'QSM Iron Mapping Pipeline - 7T meFLASH';
        desc = [desc, repmat(char(0), 1, 80 - numel(desc))];
        fwrite(fid, desc(1:80), 'uint8');

        fwrite(fid, zeros(1, 24), 'uint8');     % aux_file

        % qform/sform codes
        fwrite(fid, 1, 'int16');                % qform_code = SCANNER_ANAT
        fwrite(fid, 1, 'int16');                % sform_code = SCANNER_ANAT

        % Quaternion parameters (identity rotation for simplicity)
        fwrite(fid, 0, 'float32');              % quatern_b
        fwrite(fid, 0, 'float32');              % quatern_c
        fwrite(fid, 0, 'float32');              % quatern_d
        fwrite(fid, 0, 'float32');              % qoffset_x
        fwrite(fid, 0, 'float32');              % qoffset_y
        fwrite(fid, 0, 'float32');              % qoffset_z

        % srow_x, srow_y, srow_z (affine matrix rows)
        srow_x = [voxel_size(1), 0, 0, 0];
        srow_y = [0, voxel_size(2), 0, 0];
        srow_z = [0, 0, voxel_size(3), 0];
        fwrite(fid, srow_x, 'float32');
        fwrite(fid, srow_y, 'float32');
        fwrite(fid, srow_z, 'float32');

        fwrite(fid, zeros(1, 16), 'uint8');     % intent_name

        % NIfTI magic string
        fwrite(fid, 'n+1', 'uint8');            % magic
        fwrite(fid, 0, 'uint8');                % null terminator

        % === EXTENSION (4 bytes: no extension) ===
        fwrite(fid, [0 0 0 0], 'uint8');

        % === IMAGE DATA ===
        fwrite(fid, volume(:), 'float32');

        fclose(fid);
        fprintf('    Saved (manual NIfTI): %s\n', filename);

    catch ME
        fclose(fid);
        rethrow(ME);
    end

end
