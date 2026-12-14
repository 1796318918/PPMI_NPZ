import torch
from models.compare.InceptionV4 import InceptionV4
from models.compare.I3D import InceptionI3d

from models.compare.C3D import C3D
from models.compare.vgg import VGG
from models.compare.slowfast import resnet50
from models.compare.resnet import generate_model as generate_resnet
from models.compare.Hybird_MultiScale_Attention import HybridAttentionTransformerNet
from models.compare.M3T import MultiSliceResNetClassifier
from models.compare.ViTWrapper import ViTLogitsOnly as ViT
from models.compare.SwinUNETRWrapper import SwinUNETRWrapper as SwinUNETR
from models.compare.HAMMF import YourModel as HAMMF
from models.compare.MSAS import MultiScaleAttentionSubnetwork as MSAS
from monai.networks.nets import DenseNet121
from models.compare.UAF import UniAdaFocus3D as UAF
from models.compare.WMCL_HN import MultiModal3DModel as WMCL_HN

from models.new_contrastive import MyModel
from models.FinalDesign import PDModel
from models.FinalDesign_Single_Branch import PDModel as PDModelAblation
def create_model(args):
    if args.task in ["NCvsProdromalvsPD", "CNvsEMCIvsLMCI"]:
        num_classes = 3
    else:
        num_classes = 2

    if args.model_name == '3D_ResNet18':
        model = generate_resnet(18, n_input_channels=2, n_classes=num_classes)
    elif args.model_name == '3D_ResNet10':
        model = generate_resnet(10, n_input_channels=2, n_classes=num_classes)
    elif args.model_name == '3D_ResNet34':
        model = generate_resnet(34, n_input_channels=2, n_classes=num_classes)
    elif args.model_name == '3D_ResNet50':
        model = generate_resnet(50, n_input_channels=2, n_classes=num_classes)
    # 对比方法，多模态在通道维度拼接
    elif args.model_name == 'VGG':
        model = VGG(n_classes=num_classes)
    elif args.model_name == 'C3D':
        model = C3D(num_classes=num_classes)
    elif args.model_name == 'I3D':
        model = InceptionI3d(num_classes=num_classes, spatial_squeeze=True,
                         final_endpoint='Logits', name='inception_i3d', in_channels=2, dropout_keep_prob=0.5)
    elif args.model_name == 'slowfast':
        model = resnet50(class_num=num_classes)
    elif args.model_name == 'DenseNet121':
        model = DenseNet121(
            spatial_dims=3,
            in_channels=2,
            out_channels=num_classes
        )
    elif args.model_name == 'ViT':
        model = ViT(in_channels=2, img_size=(96,112,96), patch_size=(8,8,8), proj_type='conv', pos_embed_type='sincos',
                    classification=True, num_classes=num_classes,
                    hidden_size=768,mlp_dim= 3072,num_layers=1,num_heads=12,dropout_rate=0.0)
    elif args.model_name == 'SwinUNETR':
        model =  SwinUNETR(in_channels=2, num_classes=num_classes)
    elif args.model_name == 'IV4':
        model = InceptionV4(nums_classes=num_classes)
    elif args.model_name == 'M3T':
        model = MultiSliceResNetClassifier(num_classes=num_classes)
    elif args.model_name == 'HMA':
        model = HybridAttentionTransformerNet(num_classes=num_classes)
    elif args.model_name == 'HAMMF':
        model = HAMMF()
    elif  args.model_name == 'MSAS':
        model = MSAS(num_classes=num_classes)
    elif  args.model_name == 'UAF':
        model = UAF(num_classes=num_classes)
    elif  args.model_name == 'WMCL_HN':
        model = WMCL_HN(num_classes=num_classes)
    elif args.model_name == "NewContrastive":
        model = MyModel(num_classes=num_classes)
    elif args.model_name == "FinalDesign":
        model = PDModel(num_classes=num_classes)
    elif args.model_name == "FinalDesign_Ablation":
        model = PDModelAblation(num_classes=num_classes)
    return model

if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description='Test models.')
    args = parser.parse_args()
    args.model_name = 'WMCL_HN'
    args.task = "NCvsProdromalvsPD"
    model = create_model(args)
    input = torch.randn(2,2,96,112,96)
    output = model(input)
    print(output)
