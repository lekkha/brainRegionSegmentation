function [psnr_val mse]= calc_psnr(in_im_data,out_im_data)

psnr_val = 0; 
mx=max(max(in_im_data));
for ii=1:size(in_im_data,3)        
    mse = sum(sum((in_im_data(:,:,ii)-out_im_data(:,:,ii)).^2))/size(in_im_data,1)/size(in_im_data,2);
    psnr_val = psnr_val + 10*log10(255/sqrt(mse));
end
psnr_val = psnr_val/size(in_im_data,3);
