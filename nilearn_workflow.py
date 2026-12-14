import argparse
from models.utils import create_model
import torch
from nilearn import image, plotting
import nibabel as nib
import os
import glob
import matplotlib.pyplot as plt
from utils.utils import _load_mri, _load_dti
class GradCAMWrapper:
    def __init__(self, model, target_module):
        self.model = model
        self.target_module = target_module
        self.gradients = None
        self.activations = None

        # 注册 Hook 捕获特征图和梯度
        self.target_module.register_forward_hook(self._save_activation)
        self.target_module.register_full_backward_hook(self._save_gradient)

    def _save_activation(self, module, input, output):
        self.activations = output

    def _save_gradient(self, module, grad_input, grad_output):
        self.gradients = grad_output[0]

    def get_mask_multi_input(self, fa_tensor, gm_tensor, target_class):
        emb, logit = self.model(fa_tensor, gm_tensor)

        one_hot = torch.zeros_like(logit)
        one_hot[0][target_class] = 1

        self.model.zero_grad()
        logit.backward(gradient=one_hot, retain_graph=True)

        weights = torch.mean(self.gradients, dim=(2, 3, 4), keepdim=True)
        cam = torch.sum(weights * self.activations, dim=1, keepdim=True)
        cam = torch.relu(cam)

        cam_norm = (cam - cam.min()) / (cam.max() - cam.min() + 1e-7)
        return cam_norm.detach().cpu().squeeze().numpy()


def main():
    parser = argparse.ArgumentParser(description='Training script for models.')
    parser.add_argument('--work_type', type=str, default="NewContrastive",
                        choices=['Contrastive', 'Graph', 'SingleModal', 'DoubleModal', 'NewContrastive'])
    parser.add_argument('--model_name', type=str, default='FinalDesign', help='Name of the model to use.')
    parser.add_argument('--task', type=str, default='NCvsProdromalvsPD',
                        help='PPMI: NC Prodromal PD; ADNI: CN MCI(EMCI, LMCI) AD(very few)')
    parser.add_argument('--transform', type=int, choices=[0, 1], default=0, help='Set 1 for 96,112,96.')
    parser.add_argument('--dataset', type=str, default='PPMI',
                        choices=['PPMI', 'ADNI'])
    parser.add_argument('--subject', type=str, default='003114')
    parser.add_argument('--fold', type=str, default='1')
    parser.add_argument('--event', type=str, default='0m')
    args = parser.parse_args()
    os.makedirs(f"./nilearn/{args.subject}", exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = create_model(args).to(device)
    model = torch.nn.DataParallel(model)
    model_state_path = f"./saved_models/{args.task}/{args.model_name}_fold_{args.fold}*pth"
    model_pth = glob.glob(model_state_path)[0]
    model.load_state_dict(torch.load(model_pth, map_location=device))
    model.eval()

    fa = _load_dti(args.event, args.subject, 'FA')
    gm = _load_mri(args.event, args.subject, 'GM')
    fa_tensor = torch.from_numpy(fa).float().unsqueeze(0).to(device)
    gm_tensor = torch.from_numpy(gm).float().unsqueeze(0).to(device)


    # target_layer = model.module.gm_enc.l4  # 观察灰质分支
    target_layer = model.module.fa_enc.l4   # 观察白质分支
    # target_layer = model.module.gm_mamba    # 灰质heatmap
    # target_layer = model.module.fa_mamba    # 白质heatmap
    wrapped_model = GradCAMWrapper(model, target_layer)

    class_names = ['NC', 'Prodromal', 'PD']

    temp_nii=nib.load(glob.glob(os.path.join(
        "../data/ppmi_npz/", "*", "DTI_Results_GOOD", args.subject, "T1_seg", "*.nii.gz"))[0])
    for i, label_name in enumerate(class_names):
        print(f"Generating Grad-CAM for class: {label_name}")
        heatmap_3d = wrapped_model.get_mask_multi_input(fa_tensor, gm_tensor, target_class=i)
        heatmap_tensor = torch.from_numpy(heatmap_3d).unsqueeze(0).unsqueeze(0)

        import torch.nn.functional as F
        upsampled_heatmap = F.interpolate(
            heatmap_tensor,
            size=gm_tensor.shape[2:],  # 这里的尺寸必须是 (91, 109, 91)
            mode='trilinear',
            align_corners=False
        ).squeeze().cpu().numpy()
        cam_img = image.new_img_like(temp_nii, upsampled_heatmap)
        resampled_cam = image.resample_to_img(cam_img, temp_nii,
                                              copy_header=True, force_resample=True,interpolation='continuous')
        save_path = f"./nilearn/{args.subject}/gradcam_{args.subject}_{label_name}.nii.gz"
        # 高斯平滑
        resampled_cam = image.smooth_img(resampled_cam, fwhm=5)

        resampled_cam.to_filename(save_path)
        # --- Nilearn 高级可视化部分 ---

        # A. 经典的正交切片视图 (plot_stat_map)
        plotting.plot_stat_map(
            resampled_cam,
            # bg_img=temp_nii,
            # title=f"Stat Map: {label_name}",
            threshold=0.25,
            display_mode='ortho',
            cmap='jet',
            colorbar=True,
            output_file=f"./nilearn/{args.subject}/stat_map_{args.subject}_{label_name}.png"
        )

        plotting.plot_stat_map(
            resampled_cam,
            bg_img=temp_nii,
            display_mode='z',  # 沿 Z 轴展示
            cut_coords=5,  # 自动选代表性切片
            threshold=0.25,
            # title=f"Axial Montage: {label_name}",
            cmap='hot',
            colorbar=True,
            output_file=f"./nilearn/{args.subject}/montage_{args.subject}_{label_name}.png"
        )

        # B. 玻璃脑视图 (plot_glass_brain) - 3D 投影视角，非常适合看深层核团
        import numpy as np
        # glass_brain_resampled_cam = 这个我需要再处理一下，因为玻璃脑图太散了可不行，最好能是区域型的
        glass_brain_resampled_cam = image.smooth_img(resampled_cam, fwhm=10)
        vmax = np.max(glass_brain_resampled_cam.get_fdata())
        glass_threshold = vmax * 0.6  # 甚至可以设为 0.6，只看最核心的部分
        plotting.plot_glass_brain(
            glass_brain_resampled_cam,
            # title=f"Glass Brain: {label_name}",
            display_mode='lyrz',  # 显示侧面、正面和顶部
            colorbar=True,
            # cmap='jet',
            cmap=plt.cm.plasma,
            threshold=glass_threshold,  # 玻璃脑建议阈值稍高，突出重点
            output_file=f"./nilearn/{args.subject}/glass_brain_{args.subject}_{label_name}.png"
        )

        # C. 交互 html 切片
        view = plotting.view_img(
            resampled_cam,
            # bg_img=temp_nii,
            threshold=0.25,
            # title=f"3D Interactive: {label_name}",
            cmap='hot'
        )
        view.save_as_html(f"./nilearn/{args.subject}/interactive_{args.subject}_{label_name}.html")

        # D. html 大脑皮层
        # break
    print("All visualizations completed.")


if __name__ == '__main__':
    main()
    # 修改高斯核大小和thr 增加 nilearn还可以出的图