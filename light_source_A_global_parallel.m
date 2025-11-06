clc; clear; close all;
addpath(genpath('./function')); % psfweight.m, get2Drot.m, generateLaplacian2f.m, curve.m

%% ===== user parameters =====
clean_root = 'D:\real_cap_clean\smartphone\clean';       
depth_root = 'D:\real_cap_clean\smartphone\depth';       
outFolder = 'D:\real_cap_clean\smartphone\output_global_A';       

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

fog_strength_list = [0.5, 1.0, 1.5, 2.0, 2.5];  
t_min = 0.01;
ksize_base = 501; q = 0.9;  
T_ref = 1.0;
sig = 1e-5; thr = 0.3; ff_sig = 0.04; 
enable_gamma = false;
gamma_val = 2.2;

%% ===== get file list =====
img_files = dir(fullfile(clean_root,'*.png')); 
nImages = numel(img_files);
fprintf('Found %d images in %s\n', nImages, clean_root);

%% ===== APSF kernel (全局共享) =====
theta = -180:360/ksize_base:180;
APSF1D = psfweight(theta, T_ref, q);
APSF2D = get2Drot(APSF1D);
K = APSF2D / sum(APSF2D(:));
K_gpu = gpuArray(K);  % GPU 上的卷积核

%% ===== parallel pool setup =====
if isempty(gcp('nocreate'))
    parpool('local'); % 默认开启本机所有核
end

%% ===== parallel processing =====
parfor idx = 1:nImages
    try
        image_name = img_files(idx).name;
        [~, baseName, ~] = fileparts(image_name);
        clean_path = fullfile(clean_root, image_name);
        depthPng   = fullfile(depth_root, [baseName '.png']);

        fprintf('Processing %s (%d/%d)\n', image_name, idx, nImages);

        %% load image & depth
        raw_img = imread(clean_path);
        clean_img = im2double(raw_img);
        if size(clean_img,3)==1, clean_img = repmat(clean_img,[1 1 3]); end

        Dpx = imread(depthPng);
        if size(Dpx,3)>1, Dpx = rgb2gray(Dpx); end
        Dpx = double(Dpx);
        [H,W,~] = size(clean_img);
        d_norm = 1 - Dpx/255;

        %% matting & light sources
        mask_init = max(clean_img,[],3) > 0.8;
        light_size = sum(mask_init(:))/numel(mask_init(:))*100;
        param = 0.4196*light_size.^2 - 4.258*light_size + 11.35;
        if light_size>4 || param<2
            param = 2;
        end
        param = param + 0.05*randn(1,'gpuArray'); % GPU 随机

        text_map_refined = generateLaplacian2f(clean_img, mask_init, sig);
        fffun = curve(thr*255, ff_sig);
        text_map_refined2 = fffun(text_map_refined*255)/255;
        light_sources = text_map_refined2 .* clean_img;

        %% move to GPU
        clean_gpu = gpuArray(clean_img);
        light_sources_gpu = gpuArray(light_sources);
        d_norm_gpu = gpuArray(d_norm);

        %% convolution -> glare
        glare_gpu = zeros(H,W,3,'gpuArray');
        for c=1:3
            glare_gpu(:,:,c) = imfilter(light_sources_gpu(:,:,c), K_gpu, 'conv', 'symmetric');
        end

        %% compute local A
        R_chan = light_sources(:,:,1);
        G_chan = light_sources(:,:,2);
        B_chan = light_sources(:,:,3);
        if nnz(mask_init) == 0
            meanR = mean(R_chan(:)); meanG = mean(G_chan(:)); meanB = mean(B_chan(:));
        else
            meanR = mean(R_chan(mask_init));
            meanG = mean(G_chan(mask_init));
            meanB = mean(B_chan(mask_init));
        end
        A = [meanR, meanG, meanB]*0.6;
        A = min(max(A,0),1);
        A_gpu = gpuArray(reshape(A,[1,1,3]));

        %% gamma correction
        if enable_gamma
            clean_gpu = clean_gpu.^(1/gamma_val);
        end

        %% save clean/glare/A (可选)
        % imwrite(im2uint8(gather(clean_gpu)), fullfile(clean_outFolder, [baseName '.png']));
        imwrite(im2uint8(gather(glare_gpu*param)), fullfile(glare_outFolder, [baseName '.png']));
        % imwrite(im2uint8(A), fullfile(A_outFolder, [baseName '.png']));

        %% loop over fog_strength
        for fidx = 1:numel(fog_strength_list)
            fog_strength = fog_strength_list(fidx);

            t_gpu = exp(-fog_strength*d_norm_gpu);
            t_gpu = max(t_gpu,t_min);

            I_final_gpu = clean_gpu .* t_gpu + A_gpu .* (1 - t_gpu) + glare_gpu*param;
            I_final_gpu = min(max(I_final_gpu,0),1);

            outName = fullfile(fog_outFolder, sprintf('%s_fog%.2f.png', baseName, fog_strength));
            imwrite(im2uint8(gather(I_final_gpu)), outName);
        end

        fprintf('Finished %s\n', image_name);
    catch ME
        fprintf('Error processing %s: %s\n', img_files(idx).name, ME.message);
    end
end

fprintf('\nAll done. Outputs in %s\n', outFolder);
