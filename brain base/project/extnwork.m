clc;
clear all;
close all; 
addpath('support');
MODEL_SMOOTH_IMAGE = 0;
cd images
[J,P]=uigetfile('.bmp','select the image');
[I, map]=imread(strcat(P,J));
cd ..
I=imresize(I,[256 256]);
subplot(1,3,1),imshow(I);title('Original image');
[Ny,Nx,Nc] = size(I); 
if Nc>1; I=rgb2gray(I); end; % Convert color image to gray-scale image
I=im2double(I);
w= fspecial('gaussian',46,16);
L2=I.^2;
L_blurred=imfilter(I,w); 
L2_blurred=imfilter(L2,w);
L_blurred_2=L_blurred.^2;
t=(I-L_blurred)./((sqrt(L2_blurred-L_blurred_2))); 
t=mat2gray(t);
 ModelSeg = MODEL_SMOOTH_IMAGE;
 mu = 1e1; 
 lambda = mu* 100; 
 VecParameters = [Ny; Nx; ModelSeg; lambda; mu; ]; % parameters for active contour function
 u=snakeseg(I,VecParameters);                     % active contour function
 %%%%% end of main file %%%%%%
 
 u=imresize(u,size(I));
 th=otsu(u);
 B=double(im2bw(u,th));
 G=zeros(256,256);
 G(36:end-36,36:end-36)=1;
 se=strel('octagon',9);
 BB=imdilate(B,se).*G;
 SP=BB.*double(t);
 SP=imresize(SP,size(I));
 SP=imadd(SP,I);
 figure,imshow(SP,[]);title('ACM Segmented Image');
 imwrite(SP,'m.jpg')
 I=imread('m.jpg');
 I=imresize(I,[224,224]);
rand('state',0);
N=rand(size(I));
sigma=0.1/255;
I=im2double(I);
nimg=I+sigma*N;
figure,subplot(221),imshow(uint8(I.*255));title('ACM Segmentation Input to CNN');
subplot(222);imshow(uint8(nimg.*255));title('Noisy Image');
%=====
%%%% apply nlms filter for noise mitigation \
tmp = sort(nimg(1:2:end)-nimg(2:2:end));
n = floor(numel(I)*0.03);
EstSigma = std2(tmp(1:end-n));
[den]=NLM_SVB(nimg,5,10,EstSigma,0.1);
subplot(223);imshow(den);title('denoised Image');
[psnr_val mse]= calc_psnr(I,den)
%=== 
load net_new2;
C2=semanticseg(uint8(den.*255),net_new2); % categorial output of semantic 
tbl=(double(C2));
dxx=find(tbl==3);
x1=zeros(size(C2));
%R=skmath2((den.*255));
x1(dxx)=1;
SE = strel('octagon',12);
XF=imclose(x1,SE);

XF=im2bw(XF, 0.7);
subplot(224),imshow(XF);title('Final Detected Region ACM+CNN')
B2=labeloverlay(den,C2,'Transparency',0.4);
figure,imshow(B2);title('FInal Detected Image Proposed ACM +CNN')

cd manual
str=strcat(J(1),'-m.jpg');
K=imread(str);
cd ..
K=imresize(K,size(den));
K=double(im2bw(K));
[AC,SE,SPE]=per_metric(XF,K)
