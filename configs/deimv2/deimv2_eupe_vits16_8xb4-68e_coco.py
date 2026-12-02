_base_ = './deimv2_dinov3_l_8xb4-68e_coco.py'

# https://huggingface.co/facebook/EUPE-ViT-S/resolve/main/EUPE-ViT-S.pt
pretrained = 'EUPE-ViT-S.pt'

model = dict(backbone=dict(name='eupe_' + _base_.model.backbone.name, weights_path=pretrained))
