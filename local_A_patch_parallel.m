clc; clear; close all;
addpath(genpath('./function')); % psfweight.m, get2Drot.m, generateLaplacian2f.m, curve.m

%% ===== user parameters =====
clean_root = 'D:\real_cap_clean\dslr_denoised\clean';       % 输入清晰图像文件夹
depth_root = 'D:\real_cap_clean\dslr_denoised\depth';       % 输入深度图文件夹
outFolder = 'D:\real_cap_clean\dslr_denoised\output_patch_local';       % 输出总文件夹

if ~exist(outFolder,'dir'), mkdir(outFolder); end

% 子文件夹
clean_outFolder = fullfile(outFolder,'clean');
fog_outFolder   = fullfile(outFolder,'fog'); 
glare_outFolder = fullfile(outFolder,'glare');
A_outFolder     = fullfile(outFolder,'A'); 
if ~exist(clean_outFolder,'dir'), mkdir(clean_outFolder); end
if ~exist(fog_outFolder,'dir'), mkdir(fog_outFolder); end
if ~exist(glare_outFolder,'dir'), mkdir(glare_outFolder); end
if ~exist(A_outFolder,'dir'), mkdir(A_outFolder); end

fog_strength_list = [0.5, 1.0, 1.5, 2.0, 2.5];  % 可以调整
t_min = 0.01;
ksize_base = 201; q = 0.9;  % APSF
T_ref = 1.0;
sig = 1e-5; thr = 0.3; ff_sig = 0.04; % matting
enable_gamma = false;
gamma_val = 2.2;

patch_size = 30;   % 论文建议 15x15

%% ===== get file list =====
img_files = dir(fullfile(clean_root,'*.png')); % 可改 png
nImages = numel(img_files);
fprintf('Found %d images in %s\n', nImages, clean_root);

%% ===== APSF kernel (全局共享) =====
theta = -180:360/ksize_base:180;
APSF1D = psfweight(theta, T_ref, q);
APSF2D = get2Drot(APSF1D);
K = APSF2D / sum(APSF2D(:));
% 将卷积核上传到 GPU（如果可用）
useGPU = gpuDeviceCount > 0;
if useGPU
    try
        K_gpu = gpuArray(K);
    catch
        warning('无法在你的 MATLAB 版本上将 K 上传到 GPU。将使用 CPU 执行卷积。');
        useGPU = false;
    end
end

%% ===== parallel pool setup =====
% 建议根据机器实际核心数调整
if isempty(gcp('nocreate'))
    parpool('local');
end

%% ===== parallel processing =====
parfor idx = 1:nImages
    try
        image_name = img_files(idx).name;
        [~, baseName, ~] = fileparts(image_name);
        clean_path = fullfile(clean_root, image_name);
        depthPng   = fullfile(depth_root, [baseName '.png']);

        fprintf('Worker %d: Processing %s (%d/%d)\n', getCurrentTaskIDorZero(), image_name, idx, nImages);

        %% load image & depth (CPU)
        raw_img = imread(clean_path);
        clean_img = im2double(raw_img);
        if size(clean_img,3)==1, clean_img = repmat(clean_img,[1 1 3]); end

        Dpx = imread(depthPng);
        if size(Dpx,3)>1, Dpx = rgb2gray(Dpx); end
        Dpx = double(Dpx);
        [H,W,~] = size(clean_img);
        d_norm = 1 - Dpx/255;

        %% matting & light sources (CPU)
        mask_init = max(clean_img,[],3) > 0.8;
        light_size = sum(mask_init(:))/numel(mask_init(:))*100;
        param = 0.4196*light_size.^2 - 4.258*light_size + 11.35;
        if light_size>4 || param<1.5
            param = 1.5;
        end
        % param 的随机扰动仍在 CPU（小量开销）
        param = param + 0.05*randn(1);

        text_map_refined = generateLaplacian2f(clean_img, mask_init, sig);
        fffun = curve(thr*255, ff_sig);
        text_map_refined2 = fffun(text_map_refined*255)/255;
        light_sources = text_map_refined2 .* clean_img;

        %% APSF kernel 已经在外面生成 (K)

        %% convolution -> glare
        % 如果 GPU 可用，优先用 GPU 计算卷积，否则使用 CPU imfilter
        glare_img = zeros(H,W,3);
        if useGPU
            try
                % 上传必要数组到 GPU
                light_sources_gpu = gpuArray(light_sources);
                glare_gpu = zeros(H,W,3,'gpuArray');
                for c=1:3
                    % imfilter 支持 gpuArray（R2020b 及以后版本），使用 'symmetric' 边界
                    glare_gpu(:,:,c) = imfilter(light_sources_gpu(:,:,c), K_gpu, 'conv', 'symmetric');
                end
                glare_img = gather(glare_gpu);
            catch ME
                warning('Worker %d: GPU imfilter failed for %s, fallback to CPU. Error: %s', getCurrentTaskIDorZero(), image_name, ME.message);
                for c=1:3
                    glare_img(:,:,c) = imfilter(light_sources(:,:,c), K, 'conv', 'symmetric');
                end
            end
        else
            for c=1:3
                glare_img(:,:,c) = imfilter(light_sources(:,:,c), K, 'conv', 'symmetric');
            end
        end

        %% compute local A using patch-based max + guided filter (CPU)
        % 注意：colfilt 和 imguidedfilter 在大多数 MATLAB 版本是 CPU 实现，保持 CPU，
        % 以保证和你原来实现一致。
        A_loc = zeros(H,W,3);
        I_gray = rgb2gray(clean_img);
        for c = 1:3
            channel = clean_img(:,:,c);
            % step1: 每个 patch 找最亮的像素 (sliding window max)
            grid_max = colfilt(channel, [patch_size patch_size], 'sliding', @max);
            % step2: guided filter smooth (以灰度做 guidance)
            % NeighborhoodSize 与 DegreeOfSmoothing 可调，保持你原来设定
            A_loc(:,:,c) = imguidedfilter(grid_max, I_gray, 'NeighborhoodSize', [60 60], 'DegreeOfSmoothing', 1e-3);
            A_loc(:,:,c) = A_loc(:,:,c) / 2;
        end
        A_loc = max(A_loc, 0.05);  % 最小值 floor

        %% gamma correction（如果启用，CPU上）
        if enable_gamma
            clean_img_proc = clean_img.^(1/gamma_val);
        else
            clean_img_proc = clean_img;
        end

        %% 将需要的变量放到 GPU（如果可用），并在 GPU 上做最终合成
        if useGPU
            try
                clean_gpu = gpuArray(clean_img_proc);
                d_norm_gpu = gpuArray(d_norm);
                A_loc_gpu = gpuArray(A_loc);
                glare_gpu = gpuArray(glare_img);
                % loop over fog strengths on GPU
                for fidx = 1:numel(fog_strength_list)
                    fog_strength = fog_strength_list(fidx);

                    t_gpu = exp(-fog_strength * d_norm_gpu);
                    t_gpu = max(t_gpu, t_min); % t_min 是标量

                    % reshape t to broadcast: (H x W x 3)
                    % MATLAB 支持 implicit expansion
                    I_final_gpu = clean_gpu .* t_gpu + A_loc_gpu .* (1 - t_gpu) + glare_gpu * param;
                    % clamp
                    I_final_gpu = min(max(I_final_gpu, 0), 1);

                    outName = fullfile(fog_outFolder, sprintf('%s_fog%.2f.png', baseName, fog_strength));
                    % gather 并保存
                    imwrite(im2uint8(gather(I_final_gpu)), outName);
                end
            catch ME
                warning('Worker %d: GPU final composition failed for %s, fallback to CPU. Error: %s', getCurrentTaskIDorZero(), image_name, ME.message);
                % fallback 到 CPU 路径（和原始逻辑一致）
                for fidx = 1:numel(fog_strength_list)
                    fog_strength = fog_strength_list(fidx);
                    t = exp(-fog_strength * d_norm);
                    t = max(t, t_min);
                    I_final = clean_img_proc .* repmat(t,[1,1,3]) + A_loc .* (1 - repmat(t,[1,1,3]));
                    I_final = I_final + glare_img * param;
                    I_final = min(max(I_final,0),1);
                    if enable_gamma
                        I_final = I_final.^(1/gamma_val);
                    end
                    outName = fullfile(fog_outFolder, sprintf('%s_fog%.2f.png', baseName, fog_strength));
                    imwrite(im2uint8(I_final), outName);
                end
            end
        else
            % CPU-only 最终合成与保存
            for fidx = 1:numel(fog_strength_list)
                fog_strength = fog_strength_list(fidx);
                t = exp(-fog_strength * d_norm);
                t = max(t, t_min);
                I_final = clean_img_proc .* repmat(t,[1,1,3]) + A_loc .* (1 - repmat(t,[1,1,3]));
                I_final = I_final + glare_img * param;
                I_final = min(max(I_final,0),1);
                if enable_gamma
                    I_final = I_final.^(1/gamma_val);
                end
                outName = fullfile(fog_outFolder, sprintf('%s_fog%.2f.png', baseName, fog_strength));
                imwrite(im2uint8(I_final), outName);
            end
        end

        %% 可选保存中间结果：clean, glare, A_loc（这些是 CPU 数据）
        try
            imwrite(im2uint8(clean_img_proc), fullfile(clean_outFolder, [baseName '.png']));
            imwrite(im2uint8(glare_img * param), fullfile(glare_outFolder, [baseName '.png']));
            imwrite(im2uint8(A_loc), fullfile(A_outFolder, [baseName '.png']));
        catch
            warning('Worker %d: 保存中间文件失败: %s', getCurrentTaskIDorZero(), image_name);
        end

        fprintf('Worker %d: Finished %s\n', getCurrentTaskIDorZero(), image_name);

    catch ME
        fprintf('Worker %d: Error processing %s: %s\n', getCurrentTaskIDorZero(), img_files(idx).name, ME.message);
    end
end

fprintf('\nAll done. Outputs in %s\n', outFolder);

%% ===== helper: 获取当前 parfor worker id（在非 parfor 中返回 0） =====
function id = getCurrentTaskIDorZero()
    t = getCurrentTask();
    if isempty(t)
        id = 0;
    else
        id = t.ID;
    end
end
