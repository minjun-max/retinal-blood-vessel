import torch
import matplotlib.pyplot as plt
from data import RetinaDataset
from glob import glob
from model import Unet
import torch

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model = Unet(3, 1).to(device)
# 加载权重
model.load_state_dict(torch.load('best_model.pth', map_location=device))  # 路径根据你保存的模型文件来
model.to(device)
model.eval()


test_augmented_path_images = sorted(glob('data/augmented/test/images/*'))
test_augmented_path_1st_manual = sorted(glob('data/augmented/test/1st_manual/*'))


test_dataset = RetinaDataset(test_augmented_path_images, test_augmented_path_1st_manual)
test_loader = torch.utils.data.DataLoader(test_dataset, batch_size=8, shuffle=False)

images, masks = next(iter(test_loader))
with torch.no_grad():
    pred = model(images.to(device))
    pred = pred > 0.5

def display_batch(images, masks, pred):
    fig, axes = plt.subplots(len(images), 3, figsize=(20, 6 * len(images)))
    fig.tight_layout()

    for i in range(len(images)):
        axes[i, 0].imshow(images[i].permute(1,2,0))
        axes[i, 0].set_title(f'Image {i+1}')
        axes[i, 0].axis('off')

        axes[i, 1].imshow(masks[i].squeeze().cpu().numpy(), cmap='gray')
        axes[i, 1].set_title(f'Mask {i+1}')
        axes[i, 1].axis('off')

        axes[i, 2].imshow(pred[i].squeeze().cpu().numpy(), cmap='gray')
        axes[i, 2].set_title(f'Prediction {i+1}')
        axes[i, 2].axis('off')

    plt.savefig('prediction.png')
    plt.show()

display_batch(images, masks, pred)
